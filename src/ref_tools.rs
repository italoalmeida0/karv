use crate::io::encode_png_bytes;
use crate::render::Framebuffer;
use crate::scene::CachedImage;
use serde_json::{Value, json};
use std::collections::HashMap;

fn sample_px(img: &CachedImage, x: u32, y: u32) -> [u8; 3] {
    let cx = x.min(img.width.saturating_sub(1));
    let cy = y.min(img.height.saturating_sub(1));
    let p = ((cy * img.width + cx) * 4) as usize;
    [img.rgba[p], img.rgba[p + 1], img.rgba[p + 2]]
}

fn sample_alpha(img: &CachedImage, x: u32, y: u32) -> u8 {
    let cx = x.min(img.width.saturating_sub(1));
    let cy = y.min(img.height.saturating_sub(1));
    img.rgba[((cy * img.width + cx) * 4 + 3) as usize]
}

fn has_transparency(img: &CachedImage) -> bool {
    let step = ((img.width.max(img.height) / 64).max(1)) as usize;
    let w = img.width as usize;
    let h = img.height as usize;
    let mut y = 0;
    while y < h {
        let mut x = 0;
        while x < w {
            if img.rgba[(y * w + x) * 4 + 3] < 245 {
                return true;
            }
            x += step;
        }
        y += step;
    }
    false
}

fn is_fg_pixel(img: &CachedImage, has_alpha: bool, x: u32, y: u32, bg: [f32; 3], d_hi: f32, d_sat: f32) -> bool {
    if has_alpha {
        return sample_alpha(img, x, y) >= 128;
    }
    let c = sample_px(img, x, y);
    let d = bg_dist(c, bg);
    d > d_hi || (d > d_sat && sat_f(c) > 0.14)
}

fn to_hex(rgb: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

fn scale_rgb(rgb: [u8; 3], factor: f32) -> [u8; 3] {
    [
        (rgb[0] as f32 * factor).clamp(0.0, 255.0) as u8,
        (rgb[1] as f32 * factor).clamp(0.0, 255.0) as u8,
        (rgb[2] as f32 * factor).clamp(0.0, 255.0) as u8,
    ]
}

fn sat_f(c: [u8; 3]) -> f32 {
    let mx = c[0].max(c[1]).max(c[2]) as f32;
    let mn = c[0].min(c[1]).min(c[2]) as f32;
    if mx > 1.0 { (mx - mn) / mx } else { 0.0 }
}

fn bg_dist(c: [u8; 3], bg: [f32; 3]) -> f32 {
    let dr = c[0] as f32 - bg[0];
    let dg = c[1] as f32 - bg[1];
    let db = c[2] as f32 - bg[2];
    (dr * dr + dg * dg + db * db).sqrt()
}

fn row_bg(img: &CachedImage, y: u32) -> [f32; 3] {
    let l = sample_px(img, 3, y);
    let r = sample_px(img, img.width.saturating_sub(4), y);
    [
        (l[0] as f32 + r[0] as f32) * 0.5,
        (l[1] as f32 + r[1] as f32) * 0.5,
        (l[2] as f32 + r[2] as f32) * 0.5,
    ]
}

/// Convert normalized [0..1] OR pixel coords into clamped pixel coords.
fn norm_or_px(v: f32, max_dim: u32) -> u32 {
    if v <= 1.0001 && v >= 0.0 {
        (v * (max_dim.saturating_sub(1)) as f32).round() as u32
    } else {
        (v.round().max(0.0) as u32).min(max_dim.saturating_sub(1))
    }
}

/// Eyedropper (`ref_pick`): pick exact color at (x, y) or average over box [x0, y0, x1, y1].
/// Coordinates in `[0..1]` are normalized; values > 1 are treated as raw pixels.
/// Returns hex, rgb, luminance, plus suggested shadow/highlight pair ready for `paint_fill`!
pub fn ref_pick(img: &CachedImage, x: f32, y: f32, x1: Option<f32>, y1: Option<f32>, radius: u32) -> Value {
    let (px0, py0, px1, py1) = if let (Some(bx1), Some(by1)) = (x1, y1) {
        let a = norm_or_px(x, img.width);
        let b = norm_or_px(y, img.height);
        let c = norm_or_px(bx1, img.width);
        let d = norm_or_px(by1, img.height);
        (a.min(c), b.min(d), a.max(c), b.max(d))
    } else {
        let cx = norm_or_px(x, img.width);
        let cy = norm_or_px(y, img.height);
        let r = radius.min(40);
        (
            cx.saturating_sub(r),
            cy.saturating_sub(r),
            (cx + r).min(img.width.saturating_sub(1)),
            (cy + r).min(img.height.saturating_sub(1)),
        )
    };

    let mut sr = 0u64;
    let mut sg = 0u64;
    let mut sb = 0u64;
    let mut cnt = 0u64;
    let mut min_lum = 255.0f32;
    let mut max_lum = 0.0f32;
    for py in py0..=py1 {
        for px in px0..=px1 {
            let c = sample_px(img, px, py);
            let lum = 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32;
            min_lum = min_lum.min(lum);
            max_lum = max_lum.max(lum);
            sr += c[0] as u64;
            sg += c[1] as u64;
            sb += c[2] as u64;
            cnt += 1;
        }
    }
    let cnt = cnt.max(1);
    let avg = [(sr / cnt) as u8, (sg / cnt) as u8, (sb / cnt) as u8];
    let lum = (0.299 * avg[0] as f32 + 0.587 * avg[1] as f32 + 0.114 * avg[2] as f32) / 255.0;
    let suggested_dark = scale_rgb(avg, 0.78);
    let suggested_light = scale_rgb(avg, 1.15);
    json!({
        "ok": true,
        "cmd": "ref_pick",
        "hex": to_hex(avg),
        "rgb": avg,
        "luminance": (lum * 1000.0).round() / 1000.0,
        "suggested_color": to_hex(avg),
        "suggested_color2_dark": to_hex(suggested_dark),
        "suggested_color2_light": to_hex(suggested_light),
        "suggested_jitter": (((max_lum - min_lum) / 255.0) * 0.15).clamp(0.015, 0.04),
        "region_px": [px0, py0, px1, py1],
        "samples": cnt,
    })
}

/// Extract dominant foreground color palette from the reference image (or cropped region!).
pub fn ref_palette(img: &CachedImage, count: usize) -> Value {
    ref_palette_crop(img, count, None)
}

pub fn ref_palette_crop(img: &CachedImage, count: usize, crop: Option<[u32; 4]>) -> Value {
    if img.width == 0 || img.height == 0 {
        return json!({ "ok": true, "cmd": "ref_palette", "colors": [] });
    }
    let max_x = img.width - 1;
    let max_y = img.height - 1;
    let [rx0, ry0, rx1, ry1] = crop.unwrap_or([0, 0, max_x, max_y]);
    let cx0 = rx0.min(max_x);
    let cy0 = ry0.min(max_y);
    let cx1 = rx1.min(max_x).max(cx0);
    let cy1 = ry1.min(max_y).max(cy0);
    let span = (cx1.saturating_sub(cx0)).max(cy1.saturating_sub(cy0)).max(1);
    let step = (span / 180).max(1);
    let fg_mask = crate::ref_vision::cached_fg_mask_full(img, true);
    let img_w = img.width as usize;

    // Fine 32x32x32 color quantization buckets over verified foreground pixels
    let mut buckets: HashMap<(u8, u8, u8), (u64, u64, u64, u64)> = HashMap::new();
    let mut total_fg = 0u64;
    let mut y = cy0;
    while y <= cy1 {
        let row = y as usize * img_w;
        let mut x = cx0;
        while x <= cx1 {
            if fg_mask[row + x as usize] {
                let c = sample_px(img, x, y);
                let k = (c[0] >> 3, c[1] >> 3, c[2] >> 3);
                let e = buckets.entry(k).or_insert((0, 0, 0, 0));
                e.0 += 1;
                e.1 += c[0] as u64;
                e.2 += c[1] as u64;
                e.3 += c[2] as u64;
                total_fg += 1;
            }
            x += step;
        }
        y += step;
    }

    let k_target = count.clamp(1, 24);
    let total = total_fg.max(1) as f32;
    struct Cand { n: u64, rgb: [u8; 3], sat: f32 }
    let mut cands: Vec<Cand> = buckets
        .into_values()
        .filter(|(n, _, _, _)| *n >= 2)
        .map(|(n, sr, sg, sb)| {
            let rgb = [(sr / n) as u8, (sg / n) as u8, (sb / n) as u8];
            Cand { n, rgb, sat: sat_f(rgb) }
        })
        .collect();
    // Sort by area descending initially
    cands.sort_by(|a, b| b.n.cmp(&a.n));

    let percep_dist = |a: [u8; 3], b: [u8; 3]| -> f32 {
        let dr = a[0] as f32 - b[0] as f32;
        let dg = a[1] as f32 - b[1] as f32;
        let db = a[2] as f32 - b[2] as f32;
        let rmean = 0.5 * (a[0] as f32 + b[0] as f32);
        let wr = 2.0 + rmean / 256.0;
        let wg = 4.0;
        let wb = 2.0 + (255.0 - rmean) / 256.0;
        (wr * dr * dr + wg * dg * dg + wb * db * db).sqrt() / 3.0
    };

    // Merge very close raw buckets first so cluster weights reflect true regions
    let mut merged: Vec<(u64, f64, f64, f64)> = Vec::new();
    for c in &cands {
        let mut best_i = None;
        let mut best_d = 18.0f32;
        for (i, m) in merged.iter().enumerate() {
            let mr = [(m.1 / m.0 as f64) as u8, (m.2 / m.0 as f64) as u8, (m.3 / m.0 as f64) as u8];
            let d = percep_dist(c.rgb, mr);
            if d < best_d {
                best_d = d;
                best_i = Some(i);
            }
        }
        if let Some(i) = best_i {
            merged[i].0 += c.n;
            merged[i].1 += c.rgb[0] as f64 * c.n as f64;
            merged[i].2 += c.rgb[1] as f64 * c.n as f64;
            merged[i].3 += c.rgb[2] as f64 * c.n as f64;
        } else {
            merged.push((c.n, c.rgb[0] as f64 * c.n as f64, c.rgb[1] as f64 * c.n as f64, c.rgb[2] as f64 * c.n as f64));
        }
    }

    let pool: Vec<Cand> = merged
        .into_iter()
        .map(|(n, sr, sg, sb)| {
            let rgb = [(sr / n as f64).round() as u8, (sg / n as f64).round() as u8, (sb / n as f64).round() as u8];
            Cand { n, rgb, sat: sat_f(rgb) }
        })
        .collect();

    // Diverse chroma-aware farthest-point selection:
    // Balances pixel coverage with perceptual distinctness + chroma bonus so jacket/shirt/eye/accent colors
    // are always represented alongside large grass/dirt/hair regions!
    let mut chosen: Vec<usize> = Vec::with_capacity(k_target);
    let mut used = vec![false; pool.len()];
    if !pool.is_empty() {
        // Seed with the largest foreground color region
        let first = pool.iter().enumerate().max_by_key(|(_, c)| c.n).map(|(i, _)| i).unwrap_or(0);
        chosen.push(first);
        used[first] = true;
    }
    while chosen.len() < k_target && chosen.len() < pool.len() {
        let mut best_idx = None;
        let mut best_score = -1.0f32;
        for (i, c) in pool.iter().enumerate() {
            if used[i] { continue; }
            let pct = c.n as f32 / total;
            // Ignore tiny 1-pixel anti-aliasing fringes (< 0.08% of fg)
            if pct < 0.0008 && chosen.len() < k_target { continue; }
            let min_d = chosen.iter().map(|&j| percep_dist(c.rgb, pool[j].rgb)).fold(f32::INFINITY, f32::min);
            // Distinctness saturates gracefully; chroma boosts vivid accent colors (blue jacket, orange shirt, green eyes!)
            let score = min_d.powf(1.35) * (pct.powf(0.32)) * (1.0 + 1.8 * c.sat);
            if score > best_score {
                best_score = score;
                best_idx = Some(i);
            }
        }
        if let Some(i) = best_idx {
            chosen.push(i);
            used[i] = true;
        } else {
            // Fallback: pick largest remaining
            if let Some((i, _)) = pool.iter().enumerate().filter(|(i, _)| !used[*i]).max_by_key(|(_, c)| c.n) {
                chosen.push(i);
                used[i] = true;
            } else {
                break;
            }
        }
    }

    // Re-assign all foreground samples to nearest chosen swatch for accurate region coverage %
    let mut swatch_counts = vec![0u64; chosen.len()];
    for c in &pool {
        if let Some((bi, _)) = chosen.iter().enumerate().min_by(|x, y| {
            percep_dist(c.rgb, pool[*x.1].rgb).partial_cmp(&percep_dist(c.rgb, pool[*y.1].rgb)).unwrap_or(std::cmp::Ordering::Equal)
        }) {
            swatch_counts[bi] += c.n;
        }
    }

    let mut out_items: Vec<(u64, [u8; 3], f32)> = chosen
        .into_iter()
        .enumerate()
        .map(|(k, i)| (swatch_counts[k], pool[i].rgb, pool[i].sat))
        .collect();
    out_items.sort_by(|a, b| b.0.cmp(&a.0));

    let colors: Vec<_> = out_items
        .into_iter()
        .map(|(n, rgb, s)| {
            json!({
                "hex": to_hex(rgb),
                "rgb": rgb,
                "pct": ((n as f32 / total) * 1000.0).round() / 10.0,
                "sat": (s * 100.0).round() / 100.0,
            })
        })
        .collect();
    json!({
        "ok": true,
        "cmd": "ref_palette",
        "foreground_samples": total_fg,
        "colors": colors,
    })
}

/// Auto-trace the outer 2D silhouette polyline of any cropped reference region (or target color!).
/// Returns normalized [0..1] coords AND optional world-mapped `[x, y]` coords ready for `extrude` / `strand` / `loft`!
pub fn ref_contour(
    img: &CachedImage,
    crop: [f32; 4],
    target_rgb: Option<[u8; 3]>,
    color_tol: f32,
    samples: usize,
    map_box: Option<[f32; 4]>,
) -> Value {
    let x0 = norm_or_px(crop[0], img.width);
    let y0 = norm_or_px(crop[1], img.height);
    let x1 = norm_or_px(crop[2], img.width);
    let y1 = norm_or_px(crop[3], img.height);
    let (cx0, cy0, cx1, cy1) = (x0.min(x1), y0.min(y1), x0.max(x1).max(x0.min(x1) + 4), y0.max(y1).max(y0.min(y1) + 4));
    let cw = (cx1 - cx0 + 1) as f32;
    let ch = (cy1 - cy0 + 1) as f32;

    let has_alpha = has_transparency(img);
    let is_inside = |px: u32, py: u32| -> bool {
        if has_alpha && sample_alpha(img, px, py) < 128 {
            return false;
        }
        let c = sample_px(img, px, py);
        if let Some(t) = target_rgb {
            let dr = c[0] as f32 - t[0] as f32;
            let dg = c[1] as f32 - t[1] as f32;
            let db = c[2] as f32 - t[2] as f32;
            (dr * dr + dg * dg + db * db).sqrt() <= color_tol
        } else {
            let bg = row_bg(img, py);
            is_fg_pixel(img, has_alpha, px, py, bg, 42.0, 24.0)
        }
    };

    // Find centroid of matching pixels
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut cnt = 0u64;
    let step = ((cw.max(ch) / 90.0).ceil() as u32).max(1);
    let mut y = cy0;
    while y <= cy1 {
        let mut x = cx0;
        while x <= cx1 {
            if is_inside(x, y) {
                sx += x as f64;
                sy += y as f64;
                cnt += 1;
            }
            x += step;
        }
        y += step;
    }
    if cnt == 0 {
        return json!({ "ok": false, "error": "no matching foreground/color pixels found in crop" });
    }
    let mcx = (sx / cnt as f64) as f32;
    let mcy = (sy / cnt as f64) as f32;
    let max_r = cw.max(ch) * 0.75;
    let n = samples.clamp(8, 64);
    let mut poly_norm = Vec::with_capacity(n);
    let mut poly_world = Vec::with_capacity(n);

    // Cast radial rays outward from centroid to trace exact outer contour angles!
    for i in 0..n {
        let ang = (i as f32 / n as f32) * std::f32::consts::TAU;
        let dx = ang.cos();
        let dy = ang.sin();
        let mut last_hit = (mcx, mcy);
        let mut r = 0.0f32;
        while r <= max_r {
            let rx = (mcx + dx * r).round();
            let ry = (mcy + dy * r).round();
            if rx < cx0 as f32 || rx > cx1 as f32 || ry < cy0 as f32 || ry > cy1 as f32 {
                break;
            }
            if is_inside(rx as u32, ry as u32) {
                last_hit = (rx, ry);
            }
            r += 1.0;
        }
        let nx = last_hit.0 / img.width.max(1) as f32;
        let ny = last_hit.1 / img.height.max(1) as f32;
        poly_norm.push([round3(nx), round3(ny)]);
        if let Some([wx0, wy0, wx1, wy1]) = map_box {
            let tx = (last_hit.0 - cx0 as f32) / cw.max(1.0);
            let ty = 1.0 - (last_hit.1 - cy0 as f32) / ch.max(1.0); // image Y-down -> 3D Y-up!
            poly_world.push([round3(wx0 + tx * (wx1 - wx0)), round3(wy0 + ty * (wy1 - wy0))]);
        }
    }
    json!({
        "ok": true,
        "cmd": "ref_contour",
        "crop_px": [cx0, cy0, cx1, cy1],
        "centroid_norm": [round3(mcx / img.width as f32), round3(mcy / img.height as f32)],
        "points_norm": poly_norm,
        "points_world": if map_box.is_some() { json!(poly_world) } else { Value::Null },
    })
}

fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

/// Measure reference foreground silhouette bounding box, aspect ratio, center, and row widths.
pub fn ref_measure(img: &CachedImage, crop: Option<[f32; 4]>) -> Value {
    let (cx0, cy0, cx1, cy1) = if let Some([a, b, c, d]) = crop {
        (
            norm_or_px(a, img.width),
            norm_or_px(b, img.height),
            norm_or_px(c, img.width),
            norm_or_px(d, img.height),
        )
    } else {
        (0, 0, img.width.saturating_sub(1), img.height.saturating_sub(1))
    };

    let mut min_x = cx1;
    let mut max_x = cx0;
    let mut min_y = cy1;
    let mut max_y = cy0;
    let mut fg_cnt = 0u64;
    let mut sum_x = 0u64;
    let mut sum_y = 0u64;

    let fg_mask = crate::ref_vision::cached_fg_mask_full(img, true);
    let img_w = img.width as usize;
    for y in cy0..=cy1 {
        let row = y as usize * img_w;
        for x in cx0..=cx1 {
            if fg_mask[row + x as usize] {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                fg_cnt += 1;
                sum_x += x as u64;
                sum_y += y as u64;
            }
        }
    }
    let w = img.width.max(1) as f32;
    let h = img.height.max(1) as f32;
    let bw = max_x.saturating_sub(min_x).max(1) as f32;
    let bh = max_y.saturating_sub(min_y).max(1) as f32;
    let mut slices = Vec::new();
    for i in 0..8 {
        let t = (i as f32 + 0.5) / 8.0;
        let y = (min_y as f32 + t * bh).round() as u32;
        let row = y.min(img.height.saturating_sub(1)) as usize * img_w;
        let mut sx0 = cx1;
        let mut sx1 = cx0;
        for x in cx0..=cx1 {
            if fg_mask[row + x as usize] {
                sx0 = sx0.min(x);
                sx1 = sx1.max(x);
            }
        }
        let width_frac = if sx1 >= sx0 { (sx1 - sx0) as f32 / bh } else { 0.0 };
        slices.push(json!({
            "h_from_top": ((t) * 100.0).round() / 100.0,
            "y_norm": ((y as f32 / h) * 1000.0).round() / 1000.0,
            "x_min": ((sx0 as f32 / w) * 1000.0).round() / 1000.0,
            "x_max": ((sx1 as f32 / w) * 1000.0).round() / 1000.0,
            "width_over_height": (width_frac * 1000.0).round() / 1000.0,
        }));
    }
    json!({
        "ok": true,
        "cmd": "ref_measure",
        "image_size": [img.width, img.height],
        "fg_bbox_norm": [
            ((min_x as f32 / w) * 1000.0).round() / 1000.0,
            ((min_y as f32 / h) * 1000.0).round() / 1000.0,
            ((max_x as f32 / w) * 1000.0).round() / 1000.0,
            ((max_y as f32 / h) * 1000.0).round() / 1000.0,
        ],
        "fg_bbox_px": [min_x, min_y, max_x, max_y],
        "aspect_w_over_h": ((bw / bh) * 1000.0).round() / 1000.0,
        "centroid_norm": if fg_cnt > 0 {
            [((sum_x as f32 / fg_cnt as f32 / w) * 1000.0).round() / 1000.0,
             ((sum_y as f32 / fg_cnt as f32 / h) * 1000.0).round() / 1000.0]
        } else { [0.5, 0.5] },
        "horizontal_slices": slices,
    })
}

/// Render reference image (or cropped region `[x0,y0,x1,y1]`) with a crisp coordinate grid overlay!
/// Returns PNG bytes (for inline MCP return or saving to disk) + metadata.
pub fn ref_grid_render(
    img: &CachedImage,
    crop: Option<[f32; 4]>,
    divisions: u32,
    out_w: u32,
    out_h: u32,
    show_palette: bool,
) -> Result<(Vec<u8>, Value), String> {
    if img.width == 0 || img.height == 0 {
        return Err("reference image is empty".into());
    }
    let max_x = img.width - 1;
    let max_y = img.height - 1;
    let (cx0, cy0, cx1, cy1) = if let Some([a, b, c, d]) = crop {
        let x0 = norm_or_px(a, img.width).min(max_x);
        let y0 = norm_or_px(b, img.height).min(max_y);
        let x1 = norm_or_px(c, img.width).min(max_x);
        let y1 = norm_or_px(d, img.height).min(max_y);
        let lo_x = x0.min(x1);
        let lo_y = y0.min(y1);
        let hi_x = x0.max(x1).max((lo_x + 1).min(max_x));
        let hi_y = y0.max(y1).max((lo_y + 1).min(max_y));
        (lo_x, lo_y, hi_x, hi_y)
    } else {
        (0, 0, max_x, max_y)
    };

    let src_w = (cx1 - cx0 + 1).max(1) as f32;
    let src_h = (cy1 - cy0 + 1).max(1) as f32;
    let scale = (out_w as f32 / src_w).min(out_h as f32 / src_h);
    let rw = (src_w * scale).round().max(64.0) as u32;
    let rh = (src_h * scale).round().max(64.0) as u32;
    let mut palette_val = Value::Null;
    let pal_items: Vec<([u8; 3], String)> = if show_palette {
        let pal = ref_palette_crop(img, 8, Some([cx0, cy0, cx1, cy1]));
        let mut items = Vec::new();
        if let Some(arr) = pal.get("colors").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(rgb) = item.get("rgb").and_then(|v| v.as_array()) {
                    if rgb.len() == 3 {
                        let c = [
                            rgb[0].as_u64().unwrap_or(128) as u8,
                            rgb[1].as_u64().unwrap_or(128) as u8,
                            rgb[2].as_u64().unwrap_or(128) as u8,
                        ];
                        let hex = item.get("hex").and_then(|v| v.as_str()).unwrap_or("").to_string();
                        items.push((c, hex));
                    }
                }
            }
        }
        palette_val = pal;
        items
    } else {
        Vec::new()
    };

    let swatch_w = 66i32;
    let per_row = ((rw as i32 - 12).max(swatch_w) / swatch_w).max(1) as usize;
    let pal_rows = if pal_items.is_empty() { 0usize } else { (pal_items.len() + per_row - 1) / per_row };
    let header_h = if pal_rows > 0 { 18u32 + (pal_rows as u32) * 16u32 } else { 22u32 };
    let mut fb = Framebuffer::new(rw, rh + header_h, [22, 26, 34]);

    for y in 0..rh {
        let sy = cy0 + ((y as f32 / rh as f32) * src_h) as u32;
        for x in 0..rw {
            let sx = cx0 + ((x as f32 / rw as f32) * src_w) as u32;
            let rgb = sample_px(img, sx, sy);
            fb.set_px(x as i32, (y + header_h) as i32, rgb);
        }
    }

    let divs = divisions.clamp(2, 20);
    for i in 0..=divs {
        let t = i as f32 / divs as f32;
        let gx = (t * (rw - 1) as f32).round() as i32;
        let gy = header_h as i32 + (t * (rh - 1) as f32).round() as i32;
        let col = if i == divs / 2 { [255, 85, 85] } else { [30, 38, 52] };
        let al = if i == divs / 2 { 0.65 } else { 0.38 };
        fb.draw_line(gx, header_h as i32, gx, (header_h + rh - 1) as i32, col, al);
        fb.draw_line(0, gy, (rw - 1) as i32, gy, col, al);

        let nx = (cx0 as f32 + t * src_w) / img.width.max(1) as f32;
        let ny = (cy0 as f32 + t * src_h) / img.height.max(1) as f32;
        if i > 0 && i < divs {
            fb.draw_pill_label(gx - 12, header_h as i32 + 4, &format!("{nx:.2}"), [255, 255, 255], [22, 28, 38], 1);
            fb.draw_pill_label(4, gy - 5, &format!("{ny:.2}"), [255, 240, 140], [22, 28, 38], 1);
        }
    }

    fb.draw_text(8, 6, &format!("REF GRID  {}x{}  CROP:[{},{}-{},{},{}]", img.width, img.height, cx0, cy0, cx1, cy1, divs), [236, 242, 250], 1);
    for (idx, (c, hex)) in pal_items.iter().enumerate() {
        let r = idx / per_row;
        let col_i = idx % per_row;
        let sx = 8 + (col_i as i32) * swatch_w;
        let sy = 18 + (r as i32) * 16;
        fb.fill_rect(sx, sy, sx + 14, sy + 12, *c, 1.0);
        fb.draw_text(sx + 17, sy + 2, hex, [220, 228, 240], 1);
    }

    let png = encode_png_bytes(fb.w, fb.h, &fb.rgba)?;
    let meta = json!({
        "ok": true,
        "cmd": "ref_grid",
        "width": fb.w,
        "height": fb.h,
        "crop_px": [cx0, cy0, cx1, cy1],
        "divisions": divs,
        "palette": palette_val,
    });
    Ok((png, meta))
}
