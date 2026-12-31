//! Vision-Guided Mathematical Sculpting Helpers (`karv`).
//! Turns a flat 2D reference image into measurable 3D data WITHOUT guessing or neural bloat:
//! 1) World-space calibrated ruler (`ref_point` / `ref_calibrate`): maps pixel `(nx, ny)` -> exact 3D `(x, y)` meters!
//! 2) Shape-from-Shading (`ref_analyze`): estimates pseudo-normals (angles!), relief depth map, and key-light relight preview!
//! 3) Exact Color-Masked Measurement (`ref_region_box`): exact `[wx0,wy0,wx1,wy1]` & curved profile slices for ANY color part (eyes, smile, brows, skin, hat star, hair)!
//! 4) Smooth Concave-Safe Contour Tracing (`ref_trace_slices` / Marching-style scanline boundary)!

use crate::io::encode_png_bytes;
use crate::math::{Vec3, parse_color};
use crate::render::Framebuffer;
use crate::scene::CachedImage;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug)]
pub struct RefCalibration {
    pub x_min_world: f32,
    pub x_max_world: f32,
    pub y_bot_world: f32,
    pub y_top_world: f32,
    pub fg_px: [u32; 4], // [x0, y0, x1, y1]
}

impl RefCalibration {
    /// Auto-calibrate foreground bbox `[x0, y0, x1, y1]` to Y in `[0.0 .. target_height]`, centered at X = 0.0!
    #[allow(dead_code)]
    pub fn auto(img: &CachedImage, target_height: f32) -> Self {
        Self::with_options(img, target_height, None, None)
    }

    pub fn from_scene(img: &CachedImage, scene: &crate::scene::SceneData) -> Self {
        Self::with_options(img, scene.ref_world_height, scene.ref_calib_crop, scene.ref_center_x)
    }

    /// Calibrate using an optional subject `crop` (to exclude floating props like side hats!)
    /// and an optional explicit `center_x` (norm [0..1] or px) to pin `X = 0.00` right on the spine/nose!
    pub fn with_options(
        img: &CachedImage,
        target_height: f32,
        crop: Option<[f32; 4]>,
        center_x: Option<f32>,
    ) -> Self {
        let [x0, y0, x1, y1] = fg_bbox_in_crop(img, crop);
        let pw = (x1.saturating_sub(x0)).max(1) as f32;
        let ph = (y1.saturating_sub(y0)).max(1) as f32;
        let scale = target_height.max(0.001) / ph;
        let cx_px = match center_x {
            Some(c) if c >= 0.0 && c <= 1.0001 => c * img.width.saturating_sub(1) as f32,
            Some(c) => c,
            None => (x0 + x1) as f32 * 0.5,
        };
        let x_min_world = (x0 as f32 - cx_px) * scale;
        let x_max_world = (x1 as f32 - cx_px) * scale;
        let _ = pw;
        Self {
            x_min_world,
            x_max_world,
            y_bot_world: 0.0,
            y_top_world: target_height,
            fg_px: [x0, y0, x1, y1],
        }
    }

    pub fn scale_m_per_px(&self) -> f32 {
        (self.y_top_world - self.y_bot_world) / (self.fg_px[3].saturating_sub(self.fg_px[1])).max(1) as f32
    }

    pub fn px_to_world(&self, px: f32, py: f32) -> (f32, f32) {
        let u = (px - self.fg_px[0] as f32) / (self.fg_px[2] - self.fg_px[0]).max(1) as f32;
        let v = 1.0 - (py - self.fg_px[1] as f32) / (self.fg_px[3] - self.fg_px[1]).max(1) as f32;
        (
            self.x_min_world + u * (self.x_max_world - self.x_min_world),
            self.y_bot_world + v * (self.y_top_world - self.y_bot_world),
        )
    }

    pub fn norm_to_world(&self, img: &CachedImage, nx: f32, ny: f32) -> (f32, f32) {
        let px = if nx <= 1.0001 { nx * (img.width.saturating_sub(1)) as f32 } else { nx };
        let py = if ny <= 1.0001 { ny * (img.height.saturating_sub(1)) as f32 } else { ny };
        self.px_to_world(px, py)
    }

    pub fn world_to_px(&self, wx: f32, wy: f32) -> (f32, f32) {
        let u = (wx - self.x_min_world) / (self.x_max_world - self.x_min_world).max(1e-5);
        let v = (wy - self.y_bot_world) / (self.y_top_world - self.y_bot_world).max(1e-5);
        let px = self.fg_px[0] as f32 + u * (self.fg_px[2] - self.fg_px[0]).max(1) as f32;
        let py = self.fg_px[1] as f32 + (1.0 - v) * (self.fg_px[3] - self.fg_px[1]).max(1) as f32;
        (px, py)
    }
}

#[inline]
fn sample_px(img: &CachedImage, x: u32, y: u32) -> [u8; 3] {
    let cx = x.min(img.width.saturating_sub(1));
    let cy = y.min(img.height.saturating_sub(1));
    let p = ((cy * img.width + cx) * 4) as usize;
    [img.rgba[p], img.rgba[p + 1], img.rgba[p + 2]]
}

#[inline]
fn luma(c: [u8; 3]) -> f32 {
    (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.0
}

#[inline]
fn sat(c: [u8; 3]) -> f32 {
    let mx = c[0].max(c[1]).max(c[2]) as f32;
    let mn = c[0].min(c[1]).min(c[2]) as f32;
    if mx > 1.0 { (mx - mn) / mx } else { 0.0 }
}

fn row_bg(img: &CachedImage, y: u32) -> [f32; 3] {
    let l = sample_px(img, 3, y);
    let r = sample_px(img, img.width.saturating_sub(4), y);
    [(l[0] as f32 + r[0] as f32) * 0.5, (l[1] as f32 + r[1] as f32) * 0.5, (l[2] as f32 + r[2] as f32) * 0.5]
}

pub fn is_fg_px(img: &CachedImage, x: u32, y: u32) -> bool {
    let cx = x.min(img.width.saturating_sub(1));
    let cy = y.min(img.height.saturating_sub(1));
    let p = ((cy * img.width + cx) * 4) as usize;
    if img.rgba[p + 3] < 128 {
        return false;
    }
    let lx = 3u32.min(img.width.saturating_sub(1));
    let rx = img.width.saturating_sub(4).min(img.width.saturating_sub(1));
    let la = img.rgba[((cy * img.width + lx) * 4 + 3) as usize];
    let ra = img.rgba[((cy * img.width + rx) * 4 + 3) as usize];
    if la < 128 && ra < 128 {
        return true;
    }
    let c = [img.rgba[p], img.rgba[p + 1], img.rgba[p + 2]];
    let bg = row_bg(img, y);
    let dr = c[0] as f32 - bg[0];
    let dg = c[1] as f32 - bg[1];
    let db = c[2] as f32 - bg[2];
    let d = (dr * dr + dg * dg + db * db).sqrt();
    d > 42.0 || (d > 24.0 && sat(c) > 0.14)
}

pub fn is_color_match(c: [u8; 3], target: [u8; 3], tol: f32) -> bool {
    let dr = c[0] as f32 - target[0] as f32;
    let dg = c[1] as f32 - target[1] as f32;
    let db = c[2] as f32 - target[2] as f32;
    (dr * dr + dg * dg + db * db).sqrt() <= tol
}

/// Cached canonical foreground mask across the entire image (computed lazily once per CachedImage!).
pub fn cached_fg_mask_full(img: &CachedImage, shadow_reject: bool) -> &[bool] {
    let slot = if shadow_reject { &img.fg_mask_sr } else { &img.fg_mask_nosr };
    slot.get_or_init(|| compute_fg_mask_full_uncached(img, shadow_reject)).as_slice()
}

/// Unified canonical foreground mask across the entire image.
/// Handles custom mask PNGs, transparent PNG cutouts, and border flood-fill with soft ground-shadow rejection.
pub fn compute_fg_mask_full(img: &CachedImage, custom_mask: Option<&CachedImage>, shadow_reject: bool) -> Vec<bool> {
    let w = img.width as usize;
    let h = img.height as usize;
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }
    if let Some(m) = custom_mask {
        let mut out = vec![false; n];
        for y in 0..h {
            let my = ((y as f32 / h as f32) * m.height as f32).min((m.height.saturating_sub(1)) as f32) as usize;
            for x in 0..w {
                let mx = ((x as f32 / w as f32) * m.width as f32).min((m.width.saturating_sub(1)) as f32) as usize;
                let p = (my * m.width as usize + mx) * 4;
                let a = m.rgba[p + 3];
                let lum = (m.rgba[p] as u32 + m.rgba[p + 1] as u32 + m.rgba[p + 2] as u32) / 3;
                out[y * w + x] = a >= 128 && lum >= 128;
            }
        }
        return out;
    }
    cached_fg_mask_full(img, shadow_reject).to_vec()
}

fn compute_fg_mask_full_uncached(img: &CachedImage, shadow_reject: bool) -> Vec<bool> {
    let w = img.width as usize;
    let h = img.height as usize;
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }

    // Check if border has transparency (alpha cutout PNG)
    let mut trans_edges = 0usize;
    let mut edge_samples = 0usize;
    let step_e = (w.max(h) / 64).max(1);
    for y in (0..h).step_by(step_e) {
        for &x in &[0usize, w.saturating_sub(1)] {
            if img.rgba[(y * w + x) * 4 + 3] < 128 { trans_edges += 1; }
            edge_samples += 1;
        }
    }
    if edge_samples > 0 && trans_edges * 2 >= edge_samples {
        let mut out = vec![false; n];
        for i in 0..n {
            out[i] = img.rgba[i * 4 + 3] >= 128;
        }
        return out;
    }

    // Row-anchored border background color + optional soft drop-shadow rejection + 4-border BFS flood-fill
    // PLUS tight-tolerance enclosed background-pocket detection (preserves leg/arm gaps enclosed by a pedestal
    // without punching out bright eyes, teeth, collars, or goggle glass!)
    let mut cand_bg = vec![false; n];
    let mut strict_bg = vec![false; n];
    let mut row_bg_dist = vec![255.0f32; n];
    let lx0 = 1usize.min(w.saturating_sub(1));
    let lx1 = 4usize.min(w.saturating_sub(1));
    let rx0 = w.saturating_sub(5);
    let rx1 = w.saturating_sub(2).max(rx0);

    for y in 0..h {
        let mut br = 0.0f32;
        let mut bg = 0.0f32;
        let mut bb = 0.0f32;
        let mut bc = 0.0f32;
        for x in lx0..=lx1 {
            let p = (y * w + x) * 4;
            br += img.rgba[p] as f32; bg += img.rgba[p + 1] as f32; bb += img.rgba[p + 2] as f32; bc += 1.0;
        }
        for x in rx0..=rx1 {
            let p = (y * w + x) * 4;
            br += img.rgba[p] as f32; bg += img.rgba[p + 1] as f32; bb += img.rgba[p + 2] as f32; bc += 1.0;
        }
        let inv = 1.0 / bc.max(1.0);
        let rbg = [br * inv, bg * inv, bb * inv];
        let bg_u8 = [rbg[0] as u8, rbg[1] as u8, rbg[2] as u8];
        let bg_sat = sat(bg_u8);
        let bg_lum = 0.299 * rbg[0] + 0.587 * rbg[1] + 0.114 * rbg[2];

        let row_off = y * w;
        for x in 0..w {
            let p = (row_off + x) * 4;
            if img.rgba[p + 3] < 128 {
                cand_bg[row_off + x] = true;
                strict_bg[row_off + x] = true;
                row_bg_dist[row_off + x] = 0.0;
                continue;
            }
            let c = [img.rgba[p], img.rgba[p + 1], img.rgba[p + 2]];
            let dr = c[0] as f32 - rbg[0];
            let dg = c[1] as f32 - rbg[1];
            let db = c[2] as f32 - rbg[2];
            let d = (dr * dr + dg * dg + db * db).sqrt();
            let cs = sat(c);
            row_bg_dist[row_off + x] = d;
            // Studio backdrop vignette is often slightly brighter & LESS saturated than the border edges,
            // while staying cool/neutral like the backdrop (never cyan-saturated like goggle lenses or warm like sclera/collar!)
            let bg_cool = rbg[2] - rbg[0];
            let px_cool = c[2] as f32 - c[0] as f32;
            let hue_matches_bg = if bg_cool >= 8.0 { px_cool >= 3.0 } else { (px_cool - bg_cool).abs() <= 12.0 };
            let mut is_strict = d <= 44.0 && cs <= bg_sat + 0.01 && hue_matches_bg;
            let mut is_bg = d <= 32.0 && (cs - bg_sat).abs() <= 0.11;
            if (!is_bg || !is_strict) && shadow_reject && bg_lum >= 80.0 && d <= 78.0 {
                // Soft studio drop-shadow is a near-achromatic darkening of the backdrop (c ≈ k * bg)
                let kr = c[0] as f32 / rbg[0].max(1.0);
                let kg = c[1] as f32 / rbg[1].max(1.0);
                let kb = c[2] as f32 / rbg[2].max(1.0);
                let km = (kr + kg + kb) * (1.0 / 3.0);
                let spread = (kr - km).abs().max((kg - km).abs()).max((kb - km).abs());
                if km >= 0.62 && km <= 1.04 && spread <= 0.055 && cs <= (bg_sat + 0.075).max(0.18) {
                    is_bg = true;
                }
                if d <= 54.0 && km >= 0.76 && km <= 1.03 && spread <= 0.038 && cs <= bg_sat + 0.01 && hue_matches_bg {
                    is_strict = true;
                }
            }
            strict_bg[row_off + x] = is_strict;
            cand_bg[row_off + x] = is_bg;
        }
    }

    let mut fg = compute_fg_mask_flood(&cand_bg, w, h);

    // Re-open enclosed true-backdrop pockets (e.g. gap between legs above a grass base, or between arm & torso)
    // while strictly rejecting cyan goggle glass (smaller & more saturated), warm eye sclera (r > b), and cream collars!
    let min_pocket_px = (n / 1000).max(24);
    let mut visited = vec![false; n];
    let mut q = Vec::new();
    for start in 0..n {
        if !fg[start] || !strict_bg[start] || visited[start] { continue; }
        q.clear();
        visited[start] = true;
        q.push(start);
        let mut head = 0usize;
        let mut dist_sum = 0.0f32;
        while head < q.len() {
            let cur = q[head]; head += 1;
            dist_sum += row_bg_dist[cur];
            let cx = cur % w;
            let cy = cur / w;
            let nbrs = [
                if cx > 0 { Some(cur - 1) } else { None },
                if cx + 1 < w { Some(cur + 1) } else { None },
                if cy > 0 { Some(cur - w) } else { None },
                if cy + 1 < h { Some(cur + w) } else { None },
            ];
            for nb in nbrs.into_iter().flatten() {
                if fg[nb] && strict_bg[nb] && !visited[nb] {
                    visited[nb] = true;
                    q.push(nb);
                }
            }
        }
        if q.len() >= min_pocket_px && (dist_sum / q.len() as f32) <= 34.0 {
            for &idx in &q {
                fg[idx] = false;
            }
        }
    }
    fg
}

#[allow(dead_code)]
pub fn fg_bbox_px(img: &CachedImage) -> [u32; 4] {
    fg_bbox_in_crop(img, None)
}

pub fn fg_bbox_in_crop(img: &CachedImage, crop: Option<[f32; 4]>) -> [u32; 4] {
    if crop.is_none() {
        return *img.fg_bbox_full.get_or_init(|| {
            let bx1 = img.width.saturating_sub(1);
            let by1 = img.height.saturating_sub(1);
            let mask = cached_fg_mask_full(img, true);
            let w = img.width as usize;
            let (mut x0, mut y0, mut x1, mut y1) = (bx1, by1, 0u32, 0u32);
            let mut found = false;
            for y in 0..=by1 {
                let row = y as usize * w;
                for x in 0..=bx1 {
                    if mask[row + x as usize] {
                        x0 = x0.min(x); y0 = y0.min(y); x1 = x1.max(x); y1 = y1.max(y);
                        found = true;
                    }
                }
            }
            if !found || x1 < x0 || y1 < y0 { [0, 0, bx1, by1] } else { [x0, y0, x1, y1] }
        });
    }
    let c = crop.unwrap();
    let a = norm_or_px(c[0], img.width);
    let b = norm_or_px(c[1], img.height);
    let d = norm_or_px(c[2], img.width);
    let e = norm_or_px(c[3], img.height);
    let (bx0, by0, bx1, by1) = (a.min(d), b.min(e), a.max(d), b.max(e));
    let mask = cached_fg_mask_full(img, true);
    let w = img.width as usize;
    let (mut x0, mut y0, mut x1, mut y1) = (bx1, by1, bx0, by0);
    let mut found = false;
    for y in by0..=by1 {
        let row = y as usize * w;
        for x in bx0..=bx1 {
            if mask[row + x as usize] {
                x0 = x0.min(x); y0 = y0.min(y); x1 = x1.max(x); y1 = y1.max(y);
                found = true;
            }
        }
    }
    if !found || x1 < x0 || y1 < y0 { [bx0, by0, bx1, by1] }
    else { [x0, y0, x1, y1] }
}

/// Border flood-fill background segmentation anchored to the **FULL image's** edge background color
/// (never the crop borders, which may hit hair/shoulders!). Sky-colored internal regions
/// (goggle glass reflections, white sclera, pale collars) are NEVER punched out as holes!
fn compute_fg_mask_flood(cand_bg: &[bool], rw: usize, rh: usize) -> Vec<bool> {
    let n = rw * rh;
    let mut is_bg = vec![false; n];
    let mut q = Vec::with_capacity(n / 2);
    let try_push = |x: usize, y: usize, is_bg: &mut [bool], q: &mut Vec<usize>| {
        let i = y * rw + x;
        if !is_bg[i] && cand_bg[i] {
            is_bg[i] = true;
            q.push(i);
        }
    };
    for x in 0..rw {
        try_push(x, 0, &mut is_bg, &mut q);
        try_push(x, rh - 1, &mut is_bg, &mut q);
    }
    for y in 0..rh {
        try_push(0, y, &mut is_bg, &mut q);
        try_push(rw - 1, y, &mut is_bg, &mut q);
    }
    let mut head = 0usize;
    while head < q.len() {
        let i = q[head]; head += 1;
        let x = i % rw; let y = i / rw;
        if x > 0 { try_push(x - 1, y, &mut is_bg, &mut q); }
        if x + 1 < rw { try_push(x + 1, y, &mut is_bg, &mut q); }
        if y > 0 { try_push(x, y - 1, &mut is_bg, &mut q); }
        if y + 1 < rh { try_push(x, y + 1, &mut is_bg, &mut q); }
    }
    is_bg.into_iter().map(|b| !b).collect()
}

fn norm_or_px(v: f32, dim: u32) -> u32 {
    if v >= 0.0 && v <= 1.0001 { (v * dim.saturating_sub(1) as f32).round() as u32 }
    else { (v.round().max(0.0) as u32).min(dim.saturating_sub(1)) }
}

/// Measure ANY color-isolated feature inside a crop (`eye`, `smile`, `brow`, `skin`, `hair`, `star`, `goggle_rim`)
/// and return exact 3D WORLD coordinates `[x, y, rx, ry]` + clean horizontal slice table!
/// Zero eyeballing, zero math mistakes!
pub fn ref_measure_feature(
    img: &CachedImage,
    cal: &RefCalibration,
    crop: [f32; 4],
    color_hex: Option<&str>,
    tol: f32,
    slices: usize,
) -> Value {
    let x0 = norm_or_px(crop[0], img.width);
    let y0 = norm_or_px(crop[1], img.height);
    let x1 = norm_or_px(crop[2], img.width);
    let y1 = norm_or_px(crop[3], img.height);
    let (cx0, cy0, cx1, cy1) = (x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1));
    let target = color_hex.map(|s| {
        let f = parse_color(s);
        [(f[0] * 255.0) as u8, (f[1] * 255.0) as u8, (f[2] * 255.0) as u8]
    });

    let matches = |x: u32, y: u32| -> bool {
        if let Some(t) = target {
            is_color_match(sample_px(img, x, y), t, tol)
        } else {
            is_fg_px(img, x, y)
        }
    };

    let (mut mx0, mut my0, mut mx1, mut my1) = (cx1, cy1, cx0, cy0);
    let mut cnt = 0u64;
    for y in cy0..=cy1 {
        for x in cx0..=cx1 {
            if matches(x, y) {
                mx0 = mx0.min(x); my0 = my0.min(y); mx1 = mx1.max(x); my1 = my1.max(y);
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        return json!({ "ok": false, "error": "no matching pixels inside crop (increase tol or widen crop)" });
    }
    let (wx0, wy1) = cal.px_to_world(mx0 as f32, my0 as f32);
    let (wx1, wy0) = cal.px_to_world(mx1 as f32, my1 as f32);
    let w_cx = (wx0 + wx1) * 0.5;
    let w_cy = (wy0 + wy1) * 0.5;
    let w_rx = ((wx1 - wx0) * 0.5).abs();
    let w_ry = ((wy1 - wy0) * 0.5).abs();

    // Exact scanline profile slices ready to feed directly into `loft`!
    let n = slices.clamp(2, 24);
    let mut loft_rings = Vec::with_capacity(n);
    for i in 0..n {
        let t = if n == 1 { 0.5 } else { i as f32 / (n - 1) as f32 };
        let py = (my1 as f32 - t * (my1 - my0) as f32).round() as u32; // bottom -> top!
        let mut sx0 = mx1;
        let mut sx1 = mx0;
        let mut found = false;
        for x in mx0..=mx1 {
            if matches(x, py) {
                sx0 = sx0.min(x); sx1 = sx1.max(x); found = true;
            }
        }
        if found {
            let (lwx, wy) = cal.px_to_world(sx0 as f32, py as f32);
            let (rwx, _) = cal.px_to_world(sx1 as f32, py as f32);
            let rx = ((rwx - lwx) * 0.5).abs().max(0.004);
            let cx = (lwx + rwx) * 0.5;
            // Estimate rz ~ rx * 0.88 as initial round volume hint
            loft_rings.push(json!([r3(wy), r3(rx), r3(rx * 0.88), r3(cx), 0.0]));
        }
    }

    let total_h = (cal.y_top_world - cal.y_bot_world).max(1e-4);
    json!({
        "ok": true,
        "cmd": "ref_measure_feature",
        "pixels": cnt,
        "bbox_world": { "x_min": r3(wx0), "x_max": r3(wx1), "y_min": r3(wy0), "y_max": r3(wy1) },
        "center_world": [r3(w_cx), r3(w_cy)],
        "radii_world": [r3(w_rx), r3(w_ry)],
        "full_size_world": [r3(w_rx * 2.0), r3(w_ry * 2.0)],
        "pct_of_height": [r3((w_rx * 2.0 / total_h) * 100.0), r3((w_ry * 2.0 / total_h) * 100.0)],
        "aspect_w_over_h": r3(w_rx / w_ry.max(1e-4)),
        "suggested_loft_rings": loft_rings,
    })
}

/// Convert reference image luminance & silhouette into **pseudo-normals (angles!), relief depth map,
/// and Sobel edge map** — PLUS a crisp 3D-meter ruler grid overlay!
/// Gives the AI literal "X-ray 3D angle & depth vision" into a flat 2D reference image!
pub fn ref_analyze_render(
    img: &CachedImage,
    cal: &RefCalibration,
    crop: Option<[f32; 4]>,
    panel_w: u32,
    panel_h: u32,
) -> Result<(Vec<u8>, Value), String> {
    let [x0, y0, x1, y1] = if let Some(c) = crop {
        let a = norm_or_px(c[0], img.width);
        let b = norm_or_px(c[1], img.height);
        let d = norm_or_px(c[2], img.width);
        let e = norm_or_px(c[3], img.height);
        [a.min(d), b.min(e), a.max(d).max(a.min(d) + 8), b.max(e).max(b.min(e) + 8)]
    } else {
        [0, 0, img.width.saturating_sub(1), img.height.saturating_sub(1)]
    };

    let sw = (x1 - x0 + 1) as f32;
    let sh = (y1 - y0 + 1) as f32;
    let sc = (panel_w as f32 / sw).min(panel_h as f32 / sh);
    let rw = (sw * sc).round().max(64.0) as u32;
    let rh = (sh * sc).round().max(64.0) as u32;

    // Sample RGB + luminance, then segment with FULL-image-anchored border flood-fill!
    let n = (rw * rh) as usize;
    let mut rgb = vec![[0u8; 3]; n];
    let mut lum = vec![0.0f32; n];
    let mut cand_bg = vec![false; n];
    for y in 0..rh {
        let sy = (y0 + ((y as f32 / rh as f32) * sh) as u32).min(img.height - 1);
        for x in 0..rw {
            let sx = (x0 + ((x as f32 / rw as f32) * sw) as u32).min(img.width - 1);
            let c = sample_px(img, sx, sy);
            let idx = (y * rw + x) as usize;
            rgb[idx] = c;
            lum[idx] = luma(c);
            cand_bg[idx] = !is_fg_px(img, sx, sy);
        }
    }
    let fg = compute_fg_mask_flood(&cand_bg, rw as usize, rh as usize);
    // Lightly smooth luminance for gentler relief depth (prevents pupil/sclera cratering!)
    let mut lum_s = lum.clone();
    for y in 1..rh as usize - 1 {
        for x in 1..rw as usize - 1 {
            let i = y * rw as usize + x;
            lum_s[i] = (lum[i] * 2.0 + lum[i - 1] + lum[i + 1] + lum[i - rw as usize] + lum[i + rw as usize]) / 6.0;
        }
    }

    // Distance-to-edge inflation field (approximate 3D dome depth from silhouette!)
    let mut dist = vec![0.0f32; n];
    for y in 0..rh as usize {
        for x in 0..rw as usize {
            let i = y * rw as usize + x;
            dist[i] = if fg[i] { 1000.0 } else { 0.0 };
        }
    }
    for y in 1..rh as usize - 1 {
        for x in 1..rw as usize - 1 {
            let i = y * rw as usize + x;
            if fg[i] {
                let d = dist[i - 1].min(dist[i - rw as usize]).min(dist[i - rw as usize - 1] + 0.414);
                dist[i] = dist[i].min(d + 1.0);
            }
        }
    }
    for y in (1..rh as usize - 1).rev() {
        for x in (1..rw as usize - 1).rev() {
            let i = y * rw as usize + x;
            if fg[i] {
                let d = dist[i + 1].min(dist[i + rw as usize]).min(dist[i + rw as usize + 1] + 0.414);
                dist[i] = dist[i].min(d + 1.0);
            }
        }
    }
    let max_d = dist.iter().copied().fold(1.0f32, f32::max);

    // Combine smooth dome depth + smoothed luminance micro-relief (Shape-from-Shading approximation!)
    let mut depth = vec![0.0f32; n];
    for i in 0..n {
        if fg[i] {
            let dn = (dist[i] / max_d).clamp(0.0, 1.0).sqrt();
            depth[i] = (dn * 0.78 + lum_s[i] * 0.22).clamp(0.0, 1.0);
        }
    }

    // Build 4 panels: [World-Meter Ruler | Edge/Plane Creases | Pseudo-Normal Map (angles!) | Estimated Relief Depth]
    let hh = 26u32;
    let mut out = Framebuffer::new(rw * 4, rh + hh, [22, 26, 34]);
    let mut p_ruler = Framebuffer::new(rw, rh, [220, 232, 244]);
    let mut p_edges = Framebuffer::new(rw, rh, [20, 24, 30]);
    let mut p_nrm = Framebuffer::new(rw, rh, [28, 32, 42]);
    let mut p_dep = Framebuffer::new(rw, rh, [18, 22, 28]);

    for y in 0..rh as usize {
        for x in 0..rw as usize {
            let i = y * rw as usize + x;
            p_ruler.set_px(x as i32, y as i32, rgb[i]);
            if x > 0 && y > 0 && x + 1 < rw as usize && y + 1 < rh as usize {
                // Sobel luminance gradient -> crisp facet/crease plane edges!
                let gx = lum[i + 1] - lum[i - 1];
                let gy = lum[i + rw as usize] - lum[i - rw as usize];
                let grad = (gx * gx + gy * gy).sqrt();
                let ev = ((grad * 7.5).clamp(0.0, 1.0) * 255.0) as u8;
                p_edges.set_px(x as i32, y as i32, if fg[i] { [ev, ev.saturating_add(15), ev] } else { [20, 24, 30] });

                if fg[i] {
                    // Combine depth gradient + shading gradient -> pseudo-normal map!
                    let dx = (depth[i + 1] - depth[i - 1]) * 18.0;
                    let dy = (depth[i + rw as usize] - depth[i - rw as usize]) * 18.0;
                    let nvec = Vec3::new(-dx, dy, 1.0).norm();
                    p_nrm.set_px(x as i32, y as i32, [
                        ((nvec.x * 0.5 + 0.5) * 255.0) as u8,
                        ((nvec.y * 0.5 + 0.5) * 255.0) as u8,
                        ((nvec.z * 0.5 + 0.5) * 255.0) as u8,
                    ]);
                    let dv = (depth[i] * 255.0) as u8;
                    p_dep.set_px(x as i32, y as i32, [dv, (dv as f32 * 0.92) as u8, (dv as f32 * 0.78) as u8]);
                }
            }
        }
    }

    // Draw exact 3D-WORLD-METER ruler lines + half-step sub-ticks directly onto Panel 1 (`p_ruler`)!
    // Uses nice-step scaling + bounded f64 loops so arbitrary calibrated heights (1mm..10,000km) NEVER stall!
    let (wx0, wy_top) = cal.px_to_world(x0 as f32, y0 as f32);
    let (wx1, wy_bot) = cal.px_to_world(x1 as f32, y1 as f32);
    let span = ((wy_top - wy_bot).abs().max((wx1 - wx0).abs())).max(1e-4) as f64;
    let raw_step = (span / 6.0).max(1e-6);
    let mag = 10.0f64.powf(raw_step.log10().floor());
    let norm_s = raw_step / mag;
    let step64 = if norm_s < 1.5 { mag } else if norm_s < 3.5 { 2.0 * mag } else if norm_s < 7.5 { 5.0 * mag } else { 10.0 * mag };
    let step = step64 as f32;
    let sub64 = step64 * 0.5;

    let sx_start = ((wx0 as f64) / sub64).ceil() * sub64;
    let sx_cnt = ((((wx1 as f64) - sx_start) / sub64).floor().max(-1.0) + 1.0).min(80.0) as i32;
    for i in 0..sx_cnt {
        let sx_w = (sx_start + i as f64 * sub64) as f32;
        if sx_w > wx1 { break; }
        let (px, _) = cal.world_to_px(sx_w, wy_bot);
        let lx = ((px - x0 as f32) * sc).round() as i32;
        if lx > 2 && lx < rw as i32 - 2 {
            p_ruler.draw_line(lx, 0, lx, rh as i32 - 1, [40, 56, 78], 0.14);
        }
    }
    let sy_start = ((wy_bot as f64) / sub64).ceil() * sub64;
    let sy_cnt = ((((wy_top as f64) - sy_start) / sub64).floor().max(-1.0) + 1.0).min(80.0) as i32;
    for i in 0..sy_cnt {
        let sy_w = (sy_start + i as f64 * sub64) as f32;
        if sy_w > wy_top { break; }
        let (_, py) = cal.world_to_px(wx0, sy_w);
        let ly = ((py - y0 as f32) * sc).round() as i32;
        if ly > 2 && ly < rh as i32 - 2 {
            p_ruler.draw_line(0, ly, rw as i32 - 1, ly, [40, 56, 78], 0.14);
        }
    }
    let gx_start = ((wx0 as f64) / step64).ceil() * step64;
    let gx_cnt = ((((wx1 as f64) - gx_start) / step64).floor().max(-1.0) + 1.0).min(48.0) as i32;
    for i in 0..gx_cnt {
        let gx_w = (gx_start + i as f64 * step64) as f32;
        if gx_w > wx1 { break; }
        let (px, _) = cal.world_to_px(gx_w, wy_bot);
        let lx = ((px - x0 as f32) * sc).round() as i32;
        if lx > 18 && lx < rw as i32 - 22 {
            let is_zero = gx_w.abs() < (step * 0.005).max(1e-5);
            let col = if is_zero { [255, 64, 64] } else { [20, 32, 48] };
            p_ruler.draw_line(lx, 0, lx, rh as i32 - 1, col, if is_zero { 0.85 } else { 0.42 });
            p_ruler.draw_pill_label(lx - 12, rh as i32 - 18, &format!("{gx_w:.2}"), [255, 255, 255], if is_zero { [180, 32, 32] } else { [20, 26, 36] }, 1);
        }
    }
    let gy_start = ((wy_bot as f64) / step64).ceil() * step64;
    let gy_cnt = ((((wy_top as f64) - gy_start) / step64).floor().max(-1.0) + 1.0).min(48.0) as i32;
    for i in 0..gy_cnt {
        let gy_w = (gy_start + i as f64 * step64) as f32;
        if gy_w > wy_top { break; }
        let (_, py) = cal.world_to_px(wx0, gy_w);
        let ly = ((py - y0 as f32) * sc).round() as i32;
        if ly > 16 && ly < rh as i32 - 20 {
            p_ruler.draw_line(0, ly, rw as i32 - 1, ly, [20, 32, 48], 0.40);
            p_ruler.draw_pill_label(4, ly - 5, &format!("{gy_w:.2}"), [255, 238, 130], [20, 26, 36], 1);
        }
    }

    out.blit(&p_ruler, 0, hh);
    out.blit(&p_edges, rw, hh);
    out.blit(&p_nrm, rw * 2, hh);
    out.blit(&p_dep, rw * 3, hh);
    out.draw_pill_label(8, 6, &format!("WORLD RULER (step={step:.1}m)"), [255, 240, 140], [32, 42, 56], 1);
    out.draw_pill_label(rw as i32 + 8, 6, "FACET / PLANE EDGES", [160, 255, 190], [32, 42, 56], 1);
    out.draw_pill_label((rw * 2) as i32 + 8, 6, "EST. NORMALS (ANGLES)", [130, 215, 255], [32, 42, 56], 1);
    out.draw_pill_label((rw * 3) as i32 + 8, 6, "EST. RELIEF DEPTH", [255, 210, 140], [32, 42, 56], 1);

    let png = encode_png_bytes(out.w, out.h, &out.rgba)?;
    let meta = json!({
        "ok": true,
        "cmd": "ref_analyze",
        "world_crop": { "x_min": r3(wx0), "x_max": r3(wx1), "y_min": r3(wy_bot), "y_max": r3(wy_top) },
        "calibration_height": r3(cal.y_top_world),
        "width": out.w,
        "height": out.h,
    });
    Ok((png, meta))
}

/// Build any analysis visualization buffer (`"photo"`, `"edges"`, `"normals"`, `"depth"`) for a crop `[x0,y0,x1,y1]`.
/// Shared by `ref_analyze`, `ref_trace_*`, and `ref_ruler` so anchor dots & calipers can be
/// cross-verified directly against low-poly facet edges, estimated surface angles, and relief depth!
fn build_analysis_panel(
    img: &CachedImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    rw: u32,
    rh: u32,
    bg_mode: &str,
) -> Framebuffer {
    let sw = (x1 - x0 + 1) as f32;
    let sh = (y1 - y0 + 1) as f32;
    let n = (rw * rh) as usize;
    let mut rgb = vec![[0u8; 3]; n];
    if bg_mode == "photo" || bg_mode.is_empty() {
        let mut fb = Framebuffer::new(rw, rh, [220, 232, 244]);
        for y in 0..rh {
            let sy = (y0 + ((y as f32 / rh as f32) * sh) as u32).min(img.height - 1);
            for x in 0..rw {
                let sx = (x0 + ((x as f32 / rw as f32) * sw) as u32).min(img.width - 1);
                fb.set_px(x as i32, y as i32, sample_px(img, sx, sy));
            }
        }
        return fb;
    }
    let mut lum = vec![0.0f32; n];
    let mut cand_bg = vec![false; n];
    for y in 0..rh {
        let sy = (y0 + ((y as f32 / rh as f32) * sh) as u32).min(img.height - 1);
        for x in 0..rw {
            let sx = (x0 + ((x as f32 / rw as f32) * sw) as u32).min(img.width - 1);
            let c = sample_px(img, sx, sy);
            let idx = (y * rw + x) as usize;
            rgb[idx] = c;
            lum[idx] = luma(c);
            cand_bg[idx] = !is_fg_px(img, sx, sy);
        }
    }
    let fg = compute_fg_mask_flood(&cand_bg, rw as usize, rh as usize);
    if bg_mode == "edges" {
        let mut fb = Framebuffer::new(rw, rh, [18, 22, 28]);
        for y in 1..rh as usize - 1 {
            for x in 1..rw as usize - 1 {
                let i = y * rw as usize + x;
                let gx = lum[i + 1] - lum[i - 1];
                let gy = lum[i + rw as usize] - lum[i - rw as usize];
                let grad = (gx * gx + gy * gy).sqrt();
                let ev = ((grad * 7.5).clamp(0.0, 1.0) * 255.0) as u8;
                if fg[i] { fb.set_px(x as i32, y as i32, [ev, ev.saturating_add(16), ev]); }
            }
        }
        return fb;
    }
    let mut lum_s = lum.clone();
    for y in 1..rh as usize - 1 {
        for x in 1..rw as usize - 1 {
            let i = y * rw as usize + x;
            lum_s[i] = (lum[i] * 2.0 + lum[i - 1] + lum[i + 1] + lum[i - rw as usize] + lum[i + rw as usize]) / 6.0;
        }
    }
    let mut dist = vec![0.0f32; n];
    for i in 0..n { dist[i] = if fg[i] { 1000.0 } else { 0.0 }; }
    for y in 1..rh as usize - 1 {
        for x in 1..rw as usize - 1 {
            let i = y * rw as usize + x;
            if fg[i] {
                let d = dist[i - 1].min(dist[i - rw as usize]).min(dist[i - rw as usize - 1] + 0.414);
                dist[i] = dist[i].min(d + 1.0);
            }
        }
    }
    for y in (1..rh as usize - 1).rev() {
        for x in (1..rw as usize - 1).rev() {
            let i = y * rw as usize + x;
            if fg[i] {
                let d = dist[i + 1].min(dist[i + rw as usize]).min(dist[i + rw as usize + 1] + 0.414);
                dist[i] = dist[i].min(d + 1.0);
            }
        }
    }
    let max_d = dist.iter().copied().fold(1.0f32, f32::max);
    let mut depth = vec![0.0f32; n];
    for i in 0..n {
        if fg[i] {
            let dn = (dist[i] / max_d).clamp(0.0, 1.0).sqrt();
            depth[i] = (dn * 0.78 + lum_s[i] * 0.22).clamp(0.0, 1.0);
        }
    }
    let mut fb = Framebuffer::new(rw, rh, if bg_mode == "normals" { [28, 32, 42] } else { [18, 22, 28] });
    for y in 1..rh as usize - 1 {
        for x in 1..rw as usize - 1 {
            let i = y * rw as usize + x;
            if !fg[i] { continue; }
            if bg_mode == "normals" {
                let dx = (depth[i + 1] - depth[i - 1]) * 18.0;
                let dy = (depth[i + rw as usize] - depth[i - rw as usize]) * 18.0;
                let nvec = Vec3::new(-dx, dy, 1.0).norm();
                fb.set_px(x as i32, y as i32, [
                    ((nvec.x * 0.5 + 0.5) * 255.0) as u8,
                    ((nvec.y * 0.5 + 0.5) * 255.0) as u8,
                    ((nvec.z * 0.5 + 0.5) * 255.0) as u8,
                ]);
            } else {
                let dv = (depth[i] * 255.0) as u8;
                fb.set_px(x as i32, y as i32, [dv, (dv as f32 * 0.92) as u8, (dv as f32 * 0.78) as u8]);
            }
        }
    }
    fb
}

/// Human-sculptor caliper & ruler blueprint tool (`ref_ruler`).
/// Measures exact world-meter distances, horizontal/vertical deltas, percentages of total height,
/// angles in degrees, and proportions relative to `unit_height` (e.g. "1 head = unit"!).
/// Optionally renders the annotated blueprint PNG over `photo`, `edges`, `normals`, `depth`, OR `quad`!
pub fn ref_ruler_render(
    img: &CachedImage,
    cal: &RefCalibration,
    unit_height: f32,
    spans: &[([f32; 2], [f32; 2], String)],
    crop: Option<[f32; 4]>,
    panel_w: u32,
    panel_h: u32,
    draw_image: bool,
    bg_mode: &str,
) -> Result<(Option<Vec<u8>>, Value), String> {
    let total_h = (cal.y_top_world - cal.y_bot_world).max(1e-4);
    let mut results = Vec::with_capacity(spans.len());
    for (p0, p1, label) in spans {
        let (wx0, wy0) = cal.norm_to_world(img, p0[0], p0[1]);
        let (wx1, wy1) = cal.norm_to_world(img, p1[0], p1[1]);
        let dx = wx1 - wx0;
        let dy = wy1 - wy0;
        let dist = (dx * dx + dy * dy).sqrt();
        let angle_deg = dy.atan2(dx).to_degrees();
        let pct = (dist / total_h) * 100.0;
        let mut entry = json!({
            "label": label,
            "p0_world": [r3(wx0), r3(wy0)],
            "p1_world": [r3(wx1), r3(wy1)],
            "dx_m": r3(dx),
            "dy_m": r3(dy),
            "dist_m": r3(dist),
            "pct_of_height": r3(pct),
            "angle_deg": (angle_deg * 10.0).round() / 10.0,
        });
        if unit_height > 0.01 {
            entry["in_units"] = json!(r3(dist / unit_height));
        }
        results.push(entry);
    }

    let png = if draw_image {
        let [x0, y0, x1, y1] = if let Some(c) = crop {
            let a = norm_or_px(c[0], img.width);
            let b = norm_or_px(c[1], img.height);
            let d = norm_or_px(c[2], img.width);
            let e = norm_or_px(c[3], img.height);
            [a.min(d), b.min(e), a.max(d).max(a.min(d) + 8), b.max(e).max(b.min(e) + 8)]
        } else {
            [0, 0, img.width.saturating_sub(1), img.height.saturating_sub(1)]
        };
        let sw = (x1 - x0 + 1) as f32;
        let sh = (y1 - y0 + 1) as f32;
        let sc = (panel_w as f32 / sw).min(panel_h as f32 / sh);
        let rw = (sw * sc).round().max(120.0) as u32;
        let rh = (sh * sc).round().max(120.0) as u32;
        let hh = 24u32;
        let bg_key = if bg_mode.is_empty() { "photo" } else { bg_mode };
        let modes: Vec<&str> = match bg_key {
            "quad" | "all" => vec!["photo", "edges", "normals", "depth"],
            "split" => vec!["photo", "edges"],
            m => vec![m],
        };
        let render_one = |m: &str| -> Framebuffer {
            let base = build_analysis_panel(img, x0, y0, x1, y1, rw, rh, m);
            let mut fb = Framebuffer::new(rw, rh + hh, [22, 26, 34]);
            fb.blit(&base, 0, hh);
            // Subtle red centerline X=0.00
            let (cx_px, _) = cal.world_to_px(0.0, cal.y_bot_world);
            let clx = ((cx_px - x0 as f32) * sc).round() as i32;
            if clx >= 0 && clx < rw as i32 {
                fb.draw_line(clx, hh as i32, clx, (rh + hh) as i32 - 1, [255, 64, 64], 0.55);
            }
            let palette = [
                [255, 220, 60], [60, 240, 255], [255, 110, 175], [120, 255, 130], [255, 160, 65], [185, 145, 255],
            ];
            let mut placed_pills: Vec<[i32; 4]> = Vec::new();
            for (idx, (p0, p1, label)) in spans.iter().enumerate() {
                let col = palette[idx % palette.len()];
                let (wx0, wy0) = cal.norm_to_world(img, p0[0], p0[1]);
                let (wx1, wy1) = cal.norm_to_world(img, p1[0], p1[1]);
                let (px0, py0) = cal.world_to_px(wx0, wy0);
                let (px1, py1) = cal.world_to_px(wx1, wy1);
                let sx0 = ((px0 - x0 as f32) * sc).round() as i32;
                let sy0 = ((py0 - y0 as f32) * sc).round() as i32 + hh as i32;
                let sx1 = ((px1 - x0 as f32) * sc).round() as i32;
                let sy1 = ((py1 - y0 as f32) * sc).round() as i32 + hh as i32;
                let dx = (sx1 - sx0) as f32;
                let dy = (sy1 - sy0) as f32;
                let len = (dx * dx + dy * dy).sqrt().max(1.0);
                let nx = -dy / len * 6.0;
                let ny = dx / len * 6.0;
                fb.draw_line(sx0, sy0, sx1, sy1, [10, 14, 20], 0.85);
                fb.draw_line(sx0 + 1, sy0, sx1 + 1, sy1, col, 0.95);
                fb.draw_line(sx0, sy0, sx1, sy1, col, 0.95);
                fb.draw_line((sx0 as f32 - nx) as i32, (sy0 as f32 - ny) as i32, (sx0 as f32 + nx) as i32, (sy0 as f32 + ny) as i32, col, 0.95);
                fb.draw_line((sx1 as f32 - nx) as i32, (sy1 as f32 - ny) as i32, (sx1 as f32 + nx) as i32, (sy1 as f32 + ny) as i32, col, 0.95);
                let dist = ((wx1 - wx0).powi(2) + (wy1 - wy0).powi(2)).sqrt();
                let pct = (dist / total_h) * 100.0;
                let ang = (wy1 - wy0).atan2(wx1 - wx0).to_degrees();
                let txt = if unit_height > 0.01 {
                    if label.is_empty() { format!("{dist:.2}m ({:.2}u {:.0}%)", dist / unit_height, pct) }
                    else { format!("{label}:{dist:.2}m/{:.2}u", dist / unit_height) }
                } else if label.is_empty() {
                    format!("{dist:.2}m ({pct:.0}% {ang:.0}d)")
                } else {
                    format!("{label}:{dist:.2}m ({pct:.0}%)")
                };
                let pw_pill = (txt.len() as i32 * 6 + 8).max(40);
                let ph_pill = 14i32;
                let mx = ((sx0 + sx1) / 2 - pw_pill / 2).clamp(4, (rw as i32 - pw_pill - 4).max(4));
                let is_horiz = (sy1 - sy0).abs() <= 10 && (sx1 - sx0).abs() > 24;
                // Nudge horizontal-span labels slightly below their line so crossing vertical-span pills sit cleanly apart!
                let base_my = ((sy0 + sy1) / 2 + if is_horiz { 8 } else { -ph_pill / 2 })
                    .clamp(hh as i32 + 4, (rh + hh) as i32 - ph_pill - 4);
                let mut my = base_my;
                for step in 0..20i32 {
                    let offset = if step == 0 { 0 } else if step % 2 == 1 { ((step + 1) / 2) * 18 } else { -((step + 1) / 2) * 18 };
                    let cand_y = (base_my + offset).clamp(hh as i32 + 4, (rh + hh) as i32 - ph_pill - 4);
                    let hit = placed_pills.iter().any(|r| mx < r[2] + 4 && mx + pw_pill > r[0] - 4 && cand_y < r[3] + 4 && cand_y + ph_pill > r[1] - 4);
                    if !hit { my = cand_y; break; }
                }
                placed_pills.push([mx, my, mx + pw_pill, my + ph_pill]);
                if (my - base_my).abs() > 10 {
                    let midx = (sx0 + sx1) / 2;
                    let midy = (sy0 + sy1) / 2;
                    fb.draw_line(midx, midy, midx, my + ph_pill / 2, col, 0.45);
                }
                fb.draw_pill_label(mx, my, &txt, col, [16, 20, 28], 1);
            }
            let tag = m.to_uppercase();
            let hdr = if unit_height > 0.01 {
                format!("CALIPER [{tag}] | H={total_h:.2}m | 1u={unit_height:.3}m")
            } else {
                format!("CALIPER [{tag}] | H={total_h:.2}m | {} spans", spans.len())
            };
            fb.draw_pill_label(8, 6, &hdr, [255, 240, 140], [32, 42, 56], 1);
            fb
        };
        if modes.len() == 1 {
            let fb = render_one(modes[0]);
            Some(encode_png_bytes(fb.w, fb.h, &fb.rgba)?)
        } else if modes.len() == 2 {
            let a = render_one(modes[0]);
            let b = render_one(modes[1]);
            let mut out = Framebuffer::new(a.w * 2, a.h, [22, 26, 34]);
            out.blit(&a, 0, 0);
            out.blit(&b, a.w, 0);
            Some(encode_png_bytes(out.w, out.h, &out.rgba)?)
        } else {
            let p0 = render_one(modes[0]);
            let p1 = render_one(modes[1]);
            let p2 = render_one(modes[2]);
            let p3 = render_one(modes[3]);
            let mut out = Framebuffer::new(p0.w * 2, p0.h * 2, [22, 26, 34]);
            out.blit(&p0, 0, 0);
            out.blit(&p1, p0.w, 0);
            out.blit(&p2, 0, p0.h);
            out.blit(&p3, p0.w, p0.h);
            Some(encode_png_bytes(out.w, out.h, &out.rgba)?)
        }
    } else {
        None
    };

    Ok((png, json!({
        "ok": true,
        "cmd": "ref_ruler",
        "world_height": r3(total_h),
        "unit_height": if unit_height > 0.01 { json!(r3(unit_height)) } else { Value::Null },
        "count": results.len(),
        "spans": results,
    })))
}

/// Seed an ordered, non-self-intersecting draft outer contour trace from a crop + optional color mask (`verified = false`!).
/// Uses largest-component Moore-Neighbor perimeter tracing + uniform arc-length resampling so even non-convex
/// full-body characters produce a clean clockwise boundary polygon (never radial zig-zags across torso/limbs!).
pub fn ref_trace_seed_points(
    img: &CachedImage,
    crop: [f32; 4],
    color_hex: Option<&str>,
    tol: f32,
    samples: usize,
) -> Result<Vec<[f32; 2]>, String> {
    let x0 = norm_or_px(crop[0], img.width);
    let y0 = norm_or_px(crop[1], img.height);
    let x1 = norm_or_px(crop[2], img.width);
    let y1 = norm_or_px(crop[3], img.height);
    let (cx0, cy0, cx1, cy1) = (x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1));
    let span_w = (cx1.saturating_sub(cx0) + 1).max(1);
    let span_h = (cy1.saturating_sub(cy0) + 1).max(1);
    let target = color_hex.map(|s| {
        let f = parse_color(s);
        [(f[0] * 255.0) as u8, (f[1] * 255.0) as u8, (f[2] * 255.0) as u8]
    });
    let matches = |x: u32, y: u32| -> bool {
        if let Some(t) = target { is_color_match(sample_px(img, x, y), t, tol) }
        else { is_fg_px(img, x, y) }
    };

    // Build padded binary grid (max 220px side -> < 2ms!) so Moore-Neighbor always stays in bounds
    let max_dim = 220.0f32;
    let sc = (max_dim / (span_w.max(span_h) as f32)).min(1.0);
    let gw = ((span_w as f32 * sc).round() as usize).clamp(8, 220);
    let gh = ((span_h as f32 * sc).round() as usize).clamp(8, 220);
    let pw = gw + 2;
    let ph = gh + 2;
    let mut grid = vec![false; pw * ph];
    let mut fg_cnt = 0usize;
    for gy in 0..gh {
        let sy = cy0 + ((gy as f32 + 0.5) / gh as f32 * (span_h as f32)).min((span_h - 1) as f32) as u32;
        for gx in 0..gw {
            let sx = cx0 + ((gx as f32 + 0.5) / gw as f32 * (span_w as f32)).min((span_w - 1) as f32) as u32;
            if matches(sx, sy) {
                grid[(gy + 1) * pw + (gx + 1)] = true;
                fg_cnt += 1;
            }
        }
    }
    if fg_cnt < 4 {
        return Err("no matching pixels in crop for seed trace (widen crop or increase tolerance)".into());
    }

    // Isolate the largest 4-connected foreground component (ignores tiny background speckles or floating props!)
    let mut comp_id = vec![0u32; pw * ph];
    let mut cur_id = 0u32;
    let mut best_id = 0u32;
    let mut best_size = 0usize;
    let mut queue: Vec<usize> = Vec::with_capacity(fg_cnt.min(4096));
    for y in 1..=gh {
        for x in 1..=gw {
            let idx = y * pw + x;
            if grid[idx] && comp_id[idx] == 0 {
                cur_id += 1;
                comp_id[idx] = cur_id;
                queue.clear();
                queue.push(idx);
                let mut qi = 0;
                while qi < queue.len() {
                    let u = queue[qi];
                    qi += 1;
                    let ux = u % pw;
                    let uy = u / pw;
                    for (nx, ny) in [(ux - 1, uy), (ux + 1, uy), (ux, uy - 1), (ux, uy + 1)] {
                        let ni = ny * pw + nx;
                        if grid[ni] && comp_id[ni] == 0 {
                            comp_id[ni] = cur_id;
                            queue.push(ni);
                        }
                    }
                }
                if queue.len() > best_size {
                    best_size = queue.len();
                    best_id = cur_id;
                }
            }
        }
    }
    for i in 0..grid.len() {
        grid[i] = comp_id[i] == best_id;
    }

    // Find topmost-leftmost pixel of main component
    let mut start = (0usize, 0usize);
    'find_start: for y in 1..=gh {
        for x in 1..=gw {
            if grid[y * pw + x] {
                start = (x, y);
                break 'find_start;
            }
        }
    }

    // Clockwise 8-connected Moore-Neighbor outer boundary trace
    const DIRS: [(isize, isize); 8] = [
        (0, -1), (1, -1), (1, 0), (1, 1),
        (0, 1), (-1, 1), (-1, 0), (-1, -1),
    ];
    let mut contour: Vec<(f32, f32)> = Vec::with_capacity((gw + gh) * 2);
    let mut cur = start;
    // Start entered from West (dir=6 -> left neighbor (x-1, y) is guaranteed empty!)
    let mut back_dir = 6usize;
    let max_steps = (gw + gh) * 8 + 64;
    for step in 0..max_steps {
        contour.push((cur.0 as f32 - 0.5, cur.1 as f32 - 0.5));
        let mut found = None;
        for k in 1..=8 {
            let d = (back_dir + k) % 8;
            let nx = (cur.0 as isize + DIRS[d].0) as usize;
            let ny = (cur.1 as isize + DIRS[d].1) as usize;
            if grid[ny * pw + nx] {
                found = Some(((nx, ny), (d + 4) % 8));
                break;
            }
        }
        let Some((next, next_back)) = found else { break; };
        if next == start && step > 2 {
            break;
        }
        cur = next;
        back_dir = next_back;
    }

    // Resample `samples` evenly spaced points along the closed perimeter arc length
    let n = samples.clamp(4, 36);
    let iw = img.width.saturating_sub(1).max(1) as f32;
    let ih = img.height.saturating_sub(1).max(1) as f32;
    if contour.len() < 3 {
        return Err("foreground contour too small to trace".into());
    }
    let m = contour.len();
    let mut cum = Vec::with_capacity(m + 1);
    cum.push(0.0f32);
    let mut total_len = 0.0f32;
    for i in 0..m {
        let a = contour[i];
        let b = contour[(i + 1) % m];
        total_len += (b.0 - a.0).hypot(b.1 - a.1);
        cum.push(total_len);
    }
    if total_len < 1e-3 {
        return Err("degenerate zero-length contour in crop".into());
    }
    let mut pts = Vec::with_capacity(n);
    let mut seg = 0usize;
    for i in 0..n {
        let target_d = (i as f32 / n as f32) * total_len;
        while seg + 1 < m && cum[seg + 1] < target_d {
            seg += 1;
        }
        let seg_len = (cum[seg + 1] - cum[seg]).max(1e-5);
        let frac = ((target_d - cum[seg]) / seg_len).clamp(0.0, 1.0);
        let a = contour[seg];
        let b = contour[(seg + 1) % m];
        let gx = a.0 + (b.0 - a.0) * frac;
        let gy = a.1 + (b.1 - a.1) * frac;
        let px = cx0 as f32 + (gx / gw as f32) * (span_w as f32);
        let py = cy0 as f32 + (gy / gh as f32) * (span_h as f32);
        pts.push([r3((px / iw).clamp(0.0, 1.0)), r3((py / ih).clamp(0.0, 1.0))]);
    }
    Ok(pts)
}

/// Render one or ALL persistent vector traces (`RefTrace`) right over `photo`, `edges`, `normals`, `depth`,
/// `split` (`photo | edges`), OR **`quad` (`photo | edges | normals | depth` ALL WITH THE SAME NUMBERED DOTS!)**
/// WITH a fine normalized coordinate grid (0.02/0.05/0.10) + numbered anchor dots `0..N`!
pub fn ref_trace_render(
    img: &CachedImage,
    cal: &RefCalibration,
    traces: &[&crate::scene::RefTrace],
    active_name: Option<&str>,
    crop: Option<[f32; 4]>,
    panel_w: u32,
    panel_h: u32,
    bg_mode: &str,
) -> Result<(Vec<u8>, Value), String> {
    let [x0, y0, x1, y1] = if let Some(c) = crop {
        let a = norm_or_px(c[0], img.width);
        let b = norm_or_px(c[1], img.height);
        let d = norm_or_px(c[2], img.width);
        let e = norm_or_px(c[3], img.height);
        [a.min(d), b.min(e), a.max(d).max(a.min(d) + 8), b.max(e).max(b.min(e) + 8)]
    } else {
        [0, 0, img.width.saturating_sub(1), img.height.saturating_sub(1)]
    };
    let sw = (x1 - x0 + 1) as f32;
    let sh = (y1 - y0 + 1) as f32;
    let sc = (panel_w as f32 / sw).min(panel_h as f32 / sh);
    let rw = (sw * sc).round().max(120.0) as u32;
    let rh = (sh * sc).round().max(120.0) as u32;
    let hh = 26u32;
    let iw = img.width.saturating_sub(1).max(1) as f32;
    let ih = img.height.saturating_sub(1).max(1) as f32;
    let nx0 = x0 as f32 / iw; let nx1 = x1 as f32 / iw;
    let ny0 = y0 as f32 / ih; let ny1 = y1 as f32 / ih;
    let nspan = (nx1 - nx0).max(ny1 - ny0);
    let gstep = if nspan < 0.28 { 0.02 } else if nspan < 0.55 { 0.05 } else { 0.10 };
    let bg_key = if bg_mode.is_empty() { "photo" } else { bg_mode };
    let modes: Vec<&str> = match bg_key {
        "quad" | "all" => vec!["photo", "edges", "normals", "depth"],
        "split" => vec!["photo", "edges"],
        m => vec![m],
    };

    let render_panel = |m: &str| -> Framebuffer {
        let base = build_analysis_panel(img, x0, y0, x1, y1, rw, rh, m);
        let mut fb = Framebuffer::new(rw, rh + hh, [22, 26, 34]);
        fb.blit(&base, 0, hh);
        let grid_col = if m == "photo" { [20, 32, 48] } else { [180, 210, 240] };
        let grid_a = if m == "photo" { 0.22 } else { 0.16 };
        let mut gx = (nx0 / gstep).ceil() * gstep;
        while gx <= nx1 {
            let sx = ((gx * iw - x0 as f32) * sc).round() as i32;
            if sx > 2 && sx < rw as i32 - 2 {
                fb.draw_line(sx, hh as i32, sx, (rh + hh) as i32 - 1, grid_col, grid_a);
                if sx > 16 && sx < rw as i32 - 24 {
                    fb.draw_pill_label(sx - 13, (rh + hh) as i32 - 15, &format!("{gx:.2}"), [225, 238, 255], [20, 26, 36], 1);
                }
            }
            gx += gstep;
        }
        let mut gy = (ny0 / gstep).ceil() * gstep;
        while gy <= ny1 {
            let sy = ((gy * ih - y0 as f32) * sc).round() as i32 + hh as i32;
            if sy > hh as i32 + 2 && sy < (rh + hh) as i32 - 2 {
                fb.draw_line(0, sy, rw as i32 - 1, sy, grid_col, grid_a);
                if sy > hh as i32 + 12 && sy < (rh + hh) as i32 - 18 {
                    fb.draw_pill_label(3, sy - 5, &format!("{gy:.2}"), [255, 238, 140], [20, 26, 36], 1);
                }
            }
            gy += gstep;
        }
        let (cx_px, _) = cal.world_to_px(0.0, cal.y_bot_world);
        let clx = ((cx_px - x0 as f32) * sc).round() as i32;
        if clx >= 0 && clx < rw as i32 {
            fb.draw_line(clx, hh as i32, clx, (rh + hh) as i32 - 1, [255, 64, 64], 0.60);
        }
        for tr in traces {
            let is_act = active_name.map(|a| a == tr.name).unwrap_or(traces.len() == 1);
            let cf = parse_color(&tr.color);
            let col = [(cf[0] * 255.0) as u8, (cf[1] * 255.0) as u8, (cf[2] * 255.0) as u8];
            let alpha = if is_act { 0.95 } else { 0.62 };
            let screen_pts: Vec<(i32, i32)> = tr.points.iter().map(|p| {
                let px = if p[0] <= 1.0001 { p[0] * iw } else { p[0] };
                let py = if p[1] <= 1.0001 { p[1] * ih } else { p[1] };
                (((px - x0 as f32) * sc).round() as i32, ((py - y0 as f32) * sc).round() as i32 + hh as i32)
            }).collect();
            let k = screen_pts.len();
            if k >= 2 {
                let segs = if tr.closed { k } else { k - 1 };
                for i in 0..segs {
                    let a = screen_pts[i];
                    let b = screen_pts[(i + 1) % k];
                    fb.draw_line(a.0, a.1, b.0, b.1, [10, 14, 22], alpha * 0.85);
                    fb.draw_line(a.0 + 1, a.1, b.0 + 1, b.1, col, alpha);
                    fb.draw_line(a.0, a.1, b.0, b.1, col, alpha);
                }
            }
            for (i, &(sx, sy)) in screen_pts.iter().enumerate() {
                let r = if is_act { 4i32 } else { 2i32 };
                for dy in -r..=r {
                    for dx in -r..=r {
                        if dx * dx + dy * dy <= r * r {
                            let c = if dx * dx + dy * dy <= (r - 1).max(0) * (r - 1).max(0) {
                                if tr.verified { [120, 255, 140] } else { [255, 235, 80] }
                            } else { [15, 18, 26] };
                            fb.set_px(sx + dx, sy + dy, c);
                        }
                    }
                }
                if is_act {
                    fb.draw_pill_label(sx + 5, sy - 6, &format!("{i}"), [255, 255, 255], [22, 26, 38], 1);
                }
            }
        }
        let tag = m.to_uppercase();
        let hdr = if let Some(an) = active_name {
            if let Some(tr) = traces.iter().find(|t| t.name == an) {
                let st = if tr.verified { "VERIFIED" } else { "DRAFT" };
                format!("[{tag}] '{an}' ({} pts) {st} | g={gstep:.2}", tr.points.len())
            } else { format!("[{tag}] TRACES ({}) | g={gstep:.2}", traces.len()) }
        } else {
            format!("[{tag}] BLUEPRINT ({}) | g={gstep:.2}", traces.len())
        };
        fb.draw_pill_label(8, 6, &hdr, [130, 240, 255], [32, 42, 56], 1);
        fb
    };

    let out_fb = if modes.len() == 1 {
        render_panel(modes[0])
    } else if modes.len() == 2 {
        let a = render_panel(modes[0]);
        let b = render_panel(modes[1]);
        let mut o = Framebuffer::new(a.w * 2, a.h, [22, 26, 34]);
        o.blit(&a, 0, 0);
        o.blit(&b, a.w, 0);
        o
    } else {
        let p0 = render_panel(modes[0]);
        let p1 = render_panel(modes[1]);
        let p2 = render_panel(modes[2]);
        let p3 = render_panel(modes[3]);
        let mut o = Framebuffer::new(p0.w * 2, p0.h * 2, [22, 26, 34]);
        o.blit(&p0, 0, 0);
        o.blit(&p1, p0.w, 0);
        o.blit(&p2, 0, p0.h);
        o.blit(&p3, p0.w, p0.h);
        o
    };

    let summary: Vec<Value> = traces.iter().map(|tr| {
        let pts_world: Vec<Value> = tr.points.iter().map(|p| {
            let (wx, wy) = cal.norm_to_world(img, p[0], p[1]);
            json!([r3(wx), r3(wy)])
        }).collect();
        json!({
            "name": tr.name,
            "count": tr.points.len(),
            "closed": tr.closed,
            "verified": tr.verified,
            "points_norm": tr.points.iter().map(|p| [r3(p[0]), r3(p[1])]).collect::<Vec<_>>(),
            "points_world": pts_world,
        })
    }).collect();
    let png = encode_png_bytes(out_fb.w, out_fb.h, &out_fb.rgba)?;
    Ok((png, json!({
        "ok": true,
        "cmd": "ref_trace",
        "bg": bg_key,
        "grid_step_norm": gstep,
        "traces": summary,
        "width": out_fb.w,
        "height": out_fb.h,
    })))
}

/// Convert a verified `RefTrace` directly into exact calibrated 3D data (`extrude`, `strand`, or `loft_sym`)!
pub fn ref_trace_to_3d_data(
    trace: &crate::scene::RefTrace,
    img: &CachedImage,
    cal: &RefCalibration,
    kind: &str,
    z_ratio: f32,
    z_pos: f32,
    rings_count: usize,
    center_on_trace: bool,
) -> Result<Value, String> {
    if trace.points.len() < 2 {
        return Err("trace needs at least 2 points".into());
    }
    let pts_w: Vec<[f32; 2]> = trace.points.iter().map(|p| {
        let (wx, wy) = cal.norm_to_world(img, p[0], p[1]);
        [wx, wy]
    }).collect();
    let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for &[x, y] in &pts_w {
        x0 = x0.min(x); x1 = x1.max(x); y0 = y0.min(y); y1 = y1.max(y);
    }
    let cx = if center_on_trace { (x0 + x1) * 0.5 } else { 0.0 };
    let cy = (y0 + y1) * 0.5;
    match kind {
        "extrude" | "polygon" => {
            let poly: Vec<[f32; 2]> = pts_w.iter().map(|&[x, y]| [r3(x - cx), r3(y - cy)]).collect();
            Ok(json!({
                "ok": true,
                "kind": "extrude",
                "verified": trace.verified,
                "center_world": [r3(cx), r3(cy), r3(z_pos)],
                "size_world": [r3(x1 - x0), r3(y1 - y0)],
                "polygon": poly,
            }))
        }
        "strand" | "curve" => {
            let pts: Vec<[f32; 4]> = pts_w.iter().map(|&[x, y]| [r3(x), r3(y), r3(z_pos), 0.015]).collect();
            Ok(json!({
                "ok": true,
                "kind": "strand",
                "verified": trace.verified,
                "points": pts,
            }))
        }
        _ => {
            // `loft_sym`: compute true [min_x, max_x] span at each horizontal slice (prevents off-center barrel inflation!).
            let n = rings_count.clamp(3, 24);
            let h = (y1 - y0).max(1e-4);
            let m = pts_w.len();
            let segs = if trace.closed { m } else { m - 1 };
            let mut rings = Vec::with_capacity(n);
            for i in 0..n {
                let t = i as f32 / (n - 1) as f32;
                let yy = y0 + t * h;
                let mut lx = f32::MAX;
                let mut rx_max = f32::MIN;
                let mut found = false;
                for s in 0..segs {
                    let a = pts_w[s];
                    let b = pts_w[(s + 1) % m];
                    let (lo, hi) = if a[1] <= b[1] { (a[1], b[1]) } else { (b[1], a[1]) };
                    if yy >= lo - 1e-5 && yy <= hi + 1e-5 {
                        if (b[1] - a[1]).abs() > 1e-6 {
                            let u = ((yy - a[1]) / (b[1] - a[1])).clamp(0.0, 1.0);
                            let ix = a[0] + u * (b[0] - a[0]);
                            lx = lx.min(ix);
                            rx_max = rx_max.max(ix);
                            found = true;
                        } else {
                            lx = lx.min(a[0].min(b[0]));
                            rx_max = rx_max.max(a[0].max(b[0]));
                            found = true;
                        }
                    }
                }
                if found {
                    let span = rx_max - lx;
                    let (rcx, rad_x) = if !trace.closed && span < 1e-4 {
                        (cx, (rx_max - cx).abs().max(0.006))
                    } else if center_on_trace {
                        ((lx + rx_max) * 0.5, (span * 0.5).max(0.006))
                    } else {
                        (cx, (rx_max - cx).abs().max((lx - cx).abs()).max(0.006))
                    };
                    rings.push(json!([r3(yy), r3(rad_x), r3(rad_x * z_ratio), r3(rcx), r3(z_pos)]));
                }
            }
            if rings.len() < 2 {
                return Err("trace produced fewer than 2 valid loft rings".into());
            }
            Ok(json!({
                "ok": true,
                "kind": "loft_sym",
                "verified": trace.verified,
                "center_x": r3(cx),
                "y_range": [r3(y0), r3(y1)],
                "suggested_loft_rings": rings,
            }))
        }
    }
}

#[inline]
fn r3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

/// Deterministic mathematical silhouette auto-fitter (`fit_to_ref`).
/// Measures exact `(left_x, right_x)` at every horizontal scanline of the reference crop
/// (optionally filtered by `color_hex` so skin ignores overlapping hair/collar!) and smoothly
/// rescales each vertex's X (and proportional Z roundness!) to LOCK the 3D part silhouette onto the photo!
pub fn fit_part_to_ref(
    mesh: &mut crate::mesh::Mesh,
    img: &CachedImage,
    crop: [f32; 4],
    color_hex: Option<&str>,
    tol: f32,
    strength: f32,
    sym_x: bool,
    scale_z: bool,
) -> Result<Value, String> {
    if mesh.positions.is_empty() {
        return Err("cannot fit empty mesh".into());
    }
    let bb = mesh.bbox();
    let sz = bb.size();
    let y_min = bb.min.y;
    let y_span = sz.y.max(1e-4);
    let cx = bb.center().x;
    let cz = bb.center().z;

    let x0 = norm_or_px(crop[0], img.width);
    let y0 = norm_or_px(crop[1], img.height);
    let x1 = norm_or_px(crop[2], img.width);
    let y1 = norm_or_px(crop[3], img.height);
    let (cx0, cy0, cx1, cy1) = (x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1));
    let target = color_hex.map(|s| {
        let f = parse_color(s);
        [(f[0] * 255.0) as u8, (f[1] * 255.0) as u8, (f[2] * 255.0) as u8]
    });
    let fg_mask_opt = if target.is_none() {
        Some(cached_fg_mask_full(img, true))
    } else {
        None
    };
    let img_w = img.width as usize;
    let matches = |x: u32, y: u32| -> bool {
        if let Some(t) = target {
            is_color_match(sample_px(img, x, y), t, tol)
        } else if let Some(fm) = fg_mask_opt {
            fm[y as usize * img_w + x as usize]
        } else {
            is_fg_px(img, x, y)
        }
    };

    // Find tight vertical extent of matching pixels in crop
    let (mut my0, mut my1, mut mx0, mut mx1) = (cy1, cy0, cx1, cx0);
    let mut found_any = false;
    for y in cy0..=cy1 {
        for x in cx0..=cx1 {
            if matches(x, y) {
                my0 = my0.min(y); my1 = my1.max(y);
                mx0 = mx0.min(x); mx1 = mx1.max(x);
                found_any = true;
            }
        }
    }
    if !found_any || my1 <= my0 || mx1 <= mx0 {
        return Err("no matching pixels in ref_crop (adjust crop or color tolerance)".into());
    }

    // Build 32 smoothed scanline half-widths mapped to normalized height v in [0..1] (0=bottom, 1=top)
    const BINS: usize = 32;
    let mut target_half = vec![0.0f32; BINS];
    let mut target_off = vec![0.0f32; BINS];
    let mut target_hit = vec![false; BINS];
    let ref_h = (my1 - my0) as f32;
    let ref_cx = (mx0 + mx1) as f32 * 0.5;
    // Scale px -> world meters preserving vertical aspect (world y_span / ref_h)!
    let px_to_w = y_span / ref_h.max(1.0);

    for b in 0..BINS {
        let v = b as f32 / (BINS - 1) as f32;
        let py = (my1 as f32 - v * ref_h).round() as u32;
        let mut lx = mx1;
        let mut rx = mx0;
        let mut hit = false;
        for x in mx0..=mx1 {
            if matches(x, py) {
                lx = lx.min(x); rx = rx.max(x); hit = true;
            }
        }
        if hit {
            let hw = ((rx - lx) as f32 * 0.5) * px_to_w;
            let off = (((lx + rx) as f32 * 0.5) - ref_cx) * px_to_w;
            target_half[b] = hw.max(0.005);
            target_off[b] = off;
            target_hit[b] = true;
        }
    }
    // Fill any unhit scanlines from nearest populated scanline (both forward and backward)
    for b in 1..BINS {
        if !target_hit[b] && target_hit[b - 1] {
            target_half[b] = target_half[b - 1];
            target_off[b] = target_off[b - 1];
            target_hit[b] = true;
        }
    }
    for b in (0..BINS - 1).rev() {
        if !target_hit[b] && target_hit[b + 1] {
            target_half[b] = target_half[b + 1];
            target_off[b] = target_off[b + 1];
            target_hit[b] = true;
        }
    }
    // Gentle 1-pass interior smoothing to suppress 1px silhouette jaggies without shrinking ends
    {
        let th = target_half.clone();
        let to = target_off.clone();
        for b in 1..BINS - 1 {
            target_half[b] = th[b - 1] * 0.15 + th[b] * 0.70 + th[b + 1] * 0.15;
            target_off[b] = to[b - 1] * 0.15 + to[b] * 0.70 + to[b + 1] * 0.15;
        }
    }

    // Exact current mesh half-width at EVERY height slice via triangle-edge horizontal plane intersections
    // (eliminates empty intermediate bins on low-ring cylinders/icospheres that previously shrunk cur_half!)
    let mut cur_half = vec![0.0f32; BINS];
    let mut cur_hit = vec![false; BINS];
    for b in 0..BINS {
        let v = b as f32 / (BINS - 1) as f32;
        let yb = y_min + v * y_span;
        let mut max_dx = 0.0f32;
        let mut hit = false;
        for &[ia, ib, ic] in &mesh.indices {
            let pts = [
                mesh.positions[ia as usize],
                mesh.positions[ib as usize],
                mesh.positions[ic as usize],
            ];
            for e in 0..3 {
                let p0 = pts[e];
                let p1 = pts[(e + 1) % 3];
                let d0 = p0.y - yb;
                let d1 = p1.y - yb;
                if (d0 <= 1e-5 && d1 >= -1e-5) || (d1 <= 1e-5 && d0 >= -1e-5) {
                    let dy = p1.y - p0.y;
                    if dy.abs() < 1e-6 {
                        max_dx = max_dx.max((p0.x - cx).abs()).max((p1.x - cx).abs());
                    } else {
                        let t = ((yb - p0.y) / dy).clamp(0.0, 1.0);
                        let ix = p0.x + (p1.x - p0.x) * t;
                        max_dx = max_dx.max((ix - cx).abs());
                    }
                    hit = true;
                }
            }
        }
        if hit {
            cur_half[b] = max_dx;
            cur_hit[b] = true;
        }
    }
    // Fallback for point clouds / edge cases: include direct vertex bins & fill any remaining gaps
    for &p in &mesh.positions {
        let v = ((p.y - y_min) / y_span).clamp(0.0, 1.0);
        let b = (v * (BINS - 1) as f32).round() as usize;
        cur_half[b] = cur_half[b].max((p.x - cx).abs());
        cur_hit[b] = true;
    }
    for b in 1..BINS {
        if !cur_hit[b] && cur_hit[b - 1] {
            cur_half[b] = cur_half[b - 1];
            cur_hit[b] = true;
        }
    }
    for b in (0..BINS - 1).rev() {
        if !cur_hit[b] && cur_hit[b + 1] {
            cur_half[b] = cur_half[b + 1];
            cur_hit[b] = true;
        }
    }

    // Guard polar caps so tiny end-cap rings never blow up into pancake UFOs!
    let max_cur = cur_half.iter().copied().fold(0.015f32, f32::max);
    let s = strength.clamp(0.0, 1.0);
    let mut avg_ratio = 0.0f32;
    let mut changed = 0usize;
    for p in &mut mesh.positions {
        let v = ((p.y - y_min) / y_span).clamp(0.0, 1.0);
        let bf = v * (BINS - 1) as f32;
        let b0 = (bf.floor() as usize).min(BINS - 1);
        let b1 = (b0 + 1).min(BINS - 1);
        let frac = bf - b0 as f32;
        let tw = target_half[b0] * (1.0 - frac) + target_half[b1] * frac;
        let cw = (cur_half[b0] * (1.0 - frac) + cur_half[b1] * frac).max((p.x - cx).abs());
        if cw < max_cur * 0.08 {
            continue;
        }
        let ratio = (tw / cw).clamp(0.25, 2.5);
        let blended = 1.0 + (ratio - 1.0) * s;
        let off = if sym_x { 0.0 } else { (target_off[b0] * (1.0 - frac) + target_off[b1] * frac) * s };
        p.x = cx + (p.x - cx) * blended + off;
        if scale_z {
            let z_blend = 1.0 + (blended - 1.0) * 0.65;
            p.z = cz + (p.z - cz) * z_blend;
        }
        avg_ratio += blended;
        changed += 1;
    }
    mesh.compute_normals();
    let new_bb = mesh.bbox();
    let new_sz = new_bb.size();
    Ok(json!({
        "ok": true,
        "cmd": "fit_to_ref",
        "changed_verts": changed,
        "avg_width_scale": r3(avg_ratio / changed.max(1) as f32),
        "ref_aspect_w_over_h": r3((mx1 - mx0) as f32 / ref_h.max(1.0)),
        "new_aspect_w_over_h": r3(new_sz.x / new_sz.y.max(1e-4)),
        "color_masked": target.is_some(),
        "sym_x": sym_x,
    }))
}

/// Project a 3D world point through a `RefCamera` to normalized image coordinates `[u, v]` in `[0..1]`.
pub fn project_ref_camera(cam: &crate::scene::RefCamera, p: Vec3) -> Option<[f32; 2]> {
    let yr = cam.yaw_deg.to_radians();
    let pr = cam.pitch_deg.clamp(-85.0, 85.0).to_radians();
    let dir = Vec3::new(yr.sin() * pr.cos(), pr.sin(), yr.cos() * pr.cos()).norm();
    let target = Vec3::from_arr(cam.target);
    let eye = target + dir * cam.dist.max(0.05);
    let view = crate::math::Mat4::look_at(eye, target, Vec3::Y);
    let proj = if cam.ortho {
        let hh = cam.ortho_half_h.max(0.05);
        let hw = hh * cam.aspect.max(0.1);
        crate::math::Mat4::ortho(-hw, hw, -hh, hh, 0.01, cam.dist * 6.0 + 10.0)
    } else {
        crate::math::Mat4::perspective(cam.fov_deg.clamp(8.0, 110.0), cam.aspect.max(0.1), 0.02, cam.dist * 8.0 + 20.0)
    };
    let vp = proj.mul_mat(&view);
    let (c, cw) = vp.transform_point(p);
    if (!cam.ortho && cw <= 0.01) || cw.abs() < 1e-6 {
        return None;
    }
    let inv = 1.0 / cw;
    let u = (c.x * inv) * 0.5 + 0.5;
    let v = 1.0 - ((c.y * inv) * 0.5 + 0.5);
    Some([u, v])
}

/// Unproject normalized `[u, v]` (0..1) into a world-space 3D ray `(origin, dir)`.
pub fn unproject_ref_camera(cam: &crate::scene::RefCamera, u: f32, v: f32) -> (Vec3, Vec3) {
    let yr = cam.yaw_deg.to_radians();
    let pr = cam.pitch_deg.clamp(-85.0, 85.0).to_radians();
    let offset_dir = Vec3::new(yr.sin() * pr.cos(), pr.sin(), yr.cos() * pr.cos()).norm();
    let target = Vec3::from_arr(cam.target);
    let eye = target + offset_dir * cam.dist.max(0.05);
    let forward = (target - eye).norm_or(Vec3::new(0.0, 0.0, -1.0));
    let right = forward.cross(Vec3::Y).norm_or(Vec3::X);
    let up = right.cross(forward).norm_or(Vec3::Y);
    let nx = u * 2.0 - 1.0;
    let ny = 1.0 - v * 2.0;
    if cam.ortho {
        let hh = cam.ortho_half_h.max(0.05);
        let hw = hh * cam.aspect.max(0.1);
        let orig = eye + right * (nx * hw) + up * (ny * hh);
        (orig, forward)
    } else {
        let half_h = (cam.fov_deg.clamp(8.0, 110.0).to_radians() * 0.5).tan();
        let half_w = half_h * cam.aspect.max(0.1);
        let dir = (forward + right * (nx * half_w) + up * (ny * half_h)).norm();
        (eye, dir)
    }
}

/// Solve `RefCamera` parameters from 2D↔3D point correspondences `[(u_norm, v_norm, Vec3), ...]`
/// via coarse hemisphere search + Nelder-Mead simplex optimization (handles coupled yaw/pitch/target/dist valleys!).
pub fn solve_camera_from_pairs(
    pairs: &[([f32; 2], Vec3)],
    aspect: f32,
    init_cam: crate::scene::RefCamera,
    fix_fov: bool,
    fix_ortho: bool,
) -> (crate::scene::RefCamera, f32, Vec<f32>) {
    let base_tz = init_cam.target[2];
    let vec_to_cam = |x: &[f64; 6]| -> crate::scene::RefCamera {
        let mut c = init_cam.clone();
        c.aspect = aspect;
        c.yaw_deg = x[0] as f32;
        c.pitch_deg = (x[1] as f32).clamp(-80.0, 80.0);
        c.dist = (x[2] as f32).clamp(0.25, 50.0);
        c.target = [x[3] as f32, x[4] as f32, base_tz];
        if !fix_fov {
            if c.ortho {
                c.ortho_half_h = (x[5] as f32).clamp(0.05, 25.0);
            } else if !fix_ortho {
                c.fov_deg = (x[5] as f32).clamp(12.0, 85.0);
            }
        }
        c
    };

    let eval_cam = |c: &crate::scene::RefCamera| -> f64 {
        let mut sse = 0.0f64;
        for &(uv, pt) in pairs {
            if let Some([pu, pv]) = project_ref_camera(c, pt) {
                let du = (pu as f64 - uv[0] as f64) * aspect as f64;
                let dv = pv as f64 - uv[1] as f64;
                sse += du * du + dv * dv;
            } else {
                sse += 100.0;
            }
        }
        (sse / pairs.len().max(1) as f64).sqrt()
    };

    let eval_x = |x: &[f64; 6]| -> f64 {
        eval_cam(&vec_to_cam(x))
    };

    // 1) Coarse global sweep over (yaw, pitch, dist)
    let mut best_x = [
        init_cam.yaw_deg as f64,
        init_cam.pitch_deg as f64,
        init_cam.dist.max(0.5) as f64,
        init_cam.target[0] as f64,
        init_cam.target[1] as f64,
        if init_cam.ortho { init_cam.ortho_half_h as f64 } else { init_cam.fov_deg as f64 },
    ];
    let mut best_err = eval_x(&best_x);
    let base_dist = init_cam.dist.max(0.5) as f64;
    for &d_mult in &[0.6, 1.0, 1.6, 2.5] {
        for y_step in -3..=3 {
            let yaw = y_step as f64 * 15.0;
            for p_step in -2..=3 {
                let pitch = p_step as f64 * 12.0;
                let cand = [yaw, pitch, (base_dist * d_mult).clamp(0.3, 40.0), best_x[3], best_x[4], best_x[5]];
                let e = eval_x(&cand);
                if e < best_err {
                    best_err = e;
                    best_x = cand;
                }
            }
        }
    }

    // 2) Nelder-Mead simplex optimization (2 restarts with shrinking steps for sub-pixel convergence!)
    let dim = if fix_fov { 5usize } else { 6usize };
    let base_steps = [8.0, 8.0, best_x[2] * 0.25, 0.25, 0.25, if init_cam.ortho { 0.2 } else { 6.0 }];
    for &restart_scale in &[1.0f64, 0.2f64] {
        let mut simp: Vec<([f64; 6], f64)> = Vec::with_capacity(dim + 1);
        simp.push((best_x, eval_x(&best_x)));
        for d in 0..dim {
            let mut v = best_x;
            v[d] += base_steps[d] * restart_scale;
            simp.push((v, eval_x(&v)));
        }
        for _ in 0..350 {
            simp.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            if simp[dim].1 - simp[0].1 < 1e-9 { break; }
            let mut cen = [0.0f64; 6];
            for i in 0..dim {
                for j in 0..6 { cen[j] += simp[i].0[j]; }
            }
            for j in 0..6 { cen[j] /= dim as f64; }
            let worst = simp[dim].0;
            let mut xr = best_x;
            for j in 0..dim { xr[j] = cen[j] + (cen[j] - worst[j]); }
            let fr = eval_x(&xr);
            if fr < simp[0].1 {
                let mut xe = best_x;
                for j in 0..dim { xe[j] = cen[j] + 2.0 * (xr[j] - cen[j]); }
                let fe = eval_x(&xe);
                if fe < fr { simp[dim] = (xe, fe); } else { simp[dim] = (xr, fr); }
            } else if fr < simp[dim - 1].1 {
                simp[dim] = (xr, fr);
            } else {
                let mut xc = best_x;
                let base_v = if fr < simp[dim].1 { xr } else { worst };
                for j in 0..dim { xc[j] = cen[j] + 0.5 * (base_v[j] - cen[j]); }
                let fc = eval_x(&xc);
                if fc < simp[dim].1.min(fr) {
                    simp[dim] = (xc, fc);
                } else {
                    let b0 = simp[0].0;
                    for i in 1..=dim {
                        for j in 0..dim { simp[i].0[j] = b0[j] + 0.5 * (simp[i].0[j] - b0[j]); }
                        simp[i].1 = eval_x(&simp[i].0);
                    }
                }
            }
        }
        simp.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        if simp[0].1 < best_err {
            best_err = simp[0].1;
            best_x = simp[0].0;
        }
    }

    let best = vec_to_cam(&best_x);
    let per_pt: Vec<f32> = pairs.iter().map(|&(uv, pt)| {
        if let Some([pu, pv]) = project_ref_camera(&best, pt) {
            let du = (pu - uv[0]) * aspect;
            let dv = pv - uv[1];
            (du * du + dv * dv).sqrt()
        } else {
            1.0
        }
    }).collect();

    (best, best_err as f32, per_pt)
}
