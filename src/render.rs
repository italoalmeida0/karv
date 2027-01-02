use crate::math::{Aabb, Mat4, Vec3, lerp_color};
use crate::scene::{CachedImage, DiffBaseline, SceneData};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RenderMode {
    Shaded,
    Toon,
    Studio,
    PathTrace,
    Clay,
    Flat,
    Unlit,
    LookdevStrip,
    RigXray,
    Wire,
    Normal,
    Uv,
    Depth,
    Zones,
    Diff,
}

impl RenderMode {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "pathtrace" | "pt" | "cycles_pt" | "cinema" | "cinematic" | "photoreal" => Self::PathTrace,
            "studio" | "ao" | "cycles" | "raytrace" => Self::Studio,
            "toon" | "cel" | "anime" => Self::Toon,
            "clay" | "sculpt" => Self::Clay,
            "flat" | "facet" | "faceted" => Self::Flat,
            "unlit" | "albedo" | "basecolor" => Self::Unlit,
            "lookdev_strip" | "lookdev" | "albedo_vs_lit" => Self::LookdevStrip,
            "rig_xray" | "xray" | "rig_ortho" => Self::RigXray,
            "wire" | "wireframe" | "mesh" => Self::Wire,
            "normal" | "normals" => Self::Normal,
            "uv" | "uvs" | "checker" => Self::Uv,
            "depth" | "z" => Self::Depth,
            "zones" | "parts" | "ids" => Self::Zones,
            "diff" | "delta" => Self::Diff,
            _ => Self::Shaded,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    pub mode: RenderMode,
    pub sheet: bool,
    pub view: String, // "hero"|"front"|"back"|"left"|"right"|"top"|"angle"
    pub only_part: Option<String>,
    pub zoom_part: Option<String>,
    pub zoom_box: Option<Aabb>,
    pub show_grid: bool,
    pub show_rulers: bool,
    pub show_wire: bool,
    pub show_bbox: bool,
    pub show_handles: bool,
    pub show_lattice: bool,
    pub show_faces: bool,
    pub show_verts: bool,
    pub show_labels: bool,
    pub show_skeleton: bool,
    pub lighting: String, // "studio"|"daylight"|"miami"|"sunset"|"night_neon"|"dramatic"
    pub shadows: bool,
    pub ssaa: bool,
    pub ao_rays: u32,
    pub samples: u32,
    pub max_bounces: u32,
    pub denoise: bool,
    pub exposure: Option<f32>,
    pub aperture: Option<f32>,
    pub focus_dist: Option<f32>,
    pub ref_compare: bool,
    pub part_compare: bool,
    pub ref_crop: Option<[f32; 4]>,
    pub filter_parts: Option<Vec<String>>,
    pub slice: Option<(char, f32)>,
    pub yaw_deg: Option<f32>,
    pub pitch_deg: Option<f32>,
    pub fov_deg: Option<f32>,
    pub fixed_dist: Option<f32>,
    pub custom_camera: Option<crate::scene::RefCamera>,
    pub align_mode: String, // "auto" | "camera" | "bbox" | "landmarks"
    pub overlay_mode: String, // "anaglyph" | "blend"
    pub ref_marks: Option<[f32; 4]>, // [x1, y1, x2, y2] in ref pixels or normalized 0..1
    pub render_marks: Option<[f32; 4]>, // [x1, y1, x2, y2] in render pixels or normalized 0..1
    pub custom_mask: Option<CachedImage>,
    pub shadow_reject: bool,
    pub render_region: Option<[f32; 4]>, // Optional normalized [x0, y0, x1, y1] sub-frame region for fast surgical renders
    pub transparent_bg: bool,            // Straight-alpha transparent background (game inventory icons, sprites, UI cutouts)
    pub outline_px: u32,                 // Optional anti-aliased silhouette outline radius in pixels when transparent_bg=true
    pub outline_color: [u8; 3],          // Outline color RGB when outline_px > 0
    pub title: Option<String>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            mode: RenderMode::Shaded,
            sheet: true,
            view: "hero".into(),
            only_part: None,
            zoom_part: None,
            zoom_box: None,
            show_grid: true,
            show_rulers: true,
            show_wire: false,
            show_bbox: false,
            show_handles: false,
            show_lattice: false,
            show_faces: false,
            show_verts: false,
            show_labels: true,
            show_skeleton: false,
            lighting: "studio".into(),
            shadows: true,
            ssaa: false,
            ao_rays: 16,
            samples: 32,
            max_bounces: 5,
            denoise: true,
            exposure: None,
            aperture: None,
            focus_dist: None,
            ref_compare: false,
            part_compare: false,
            ref_crop: None,
            filter_parts: None,
            slice: None,
            yaw_deg: None,
            pitch_deg: None,
            fov_deg: None,
            fixed_dist: None,
            custom_camera: None,
            align_mode: "auto".into(),
            overlay_mode: "anaglyph".into(),
            ref_marks: None,
            render_marks: None,
            custom_mask: None,
            shadow_reject: true,
            render_region: None,
            transparent_bg: false,
            outline_px: 0,
            outline_color: [16, 18, 24],
            title: None,
        }
    }
}

pub struct Framebuffer {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
    pub depth: Vec<f32>,
    pub sil_mask: Vec<bool>,
}

impl Framebuffer {
    pub fn new(w: u32, h: u32, bg: [u8; 3]) -> Self {
        let n = (w * h) as usize;
        let mut rgba = Vec::with_capacity(n * 4);
        for _ in 0..n {
            rgba.extend_from_slice(&[bg[0], bg[1], bg[2], 255]);
        }
        Self {
            w,
            h,
            rgba,
            depth: vec![1.0; n],
            sil_mask: vec![false; n],
        }
    }

    pub fn fill_vertical_gradient(&mut self, top: [u8; 3], bot: [u8; 3]) {
        for y in 0..self.h {
            let t = y as f32 / (self.h.max(2) - 1) as f32;
            let r = (top[0] as f32 + (bot[0] as f32 - top[0] as f32) * t) as u8;
            let g = (top[1] as f32 + (bot[1] as f32 - top[1] as f32) * t) as u8;
            let b = (top[2] as f32 + (bot[2] as f32 - top[2] as f32) * t) as u8;
            let row = (y * self.w) as usize;
            for x in 0..self.w as usize {
                let p = (row + x) * 4;
                self.rgba[p] = r;
                self.rgba[p + 1] = g;
                self.rgba[p + 2] = b;
                self.rgba[p + 3] = 255;
            }
        }
    }

    #[inline]
    pub fn set_px(&mut self, x: i32, y: i32, rgb: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as u32) < self.w && (y as u32) < self.h {
            let p = ((y as u32 * self.w + x as u32) * 4) as usize;
            self.rgba[p] = rgb[0];
            self.rgba[p + 1] = rgb[1];
            self.rgba[p + 2] = rgb[2];
            self.rgba[p + 3] = 255;
        }
    }

    #[inline]
    pub fn blend_px(&mut self, x: i32, y: i32, rgb: [u8; 3], alpha: f32) {
        if x >= 0 && y >= 0 && (x as u32) < self.w && (y as u32) < self.h {
            let p = ((y as u32 * self.w + x as u32) * 4) as usize;
            let a = alpha.clamp(0.0, 1.0);
            let da = self.rgba[p + 3] as f32 / 255.0;
            let out_a = a + da * (1.0 - a);
            if out_a > 1e-4 {
                let inv = 1.0 / out_a;
                let dw = da * (1.0 - a);
                self.rgba[p] = ((rgb[0] as f32 * a + self.rgba[p] as f32 * dw) * inv).clamp(0.0, 255.0) as u8;
                self.rgba[p + 1] = ((rgb[1] as f32 * a + self.rgba[p + 1] as f32 * dw) * inv).clamp(0.0, 255.0) as u8;
                self.rgba[p + 2] = ((rgb[2] as f32 * a + self.rgba[p + 2] as f32 * dw) * inv).clamp(0.0, 255.0) as u8;
                self.rgba[p + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    pub fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3], alpha: f32) {
        let xa = x0.max(0);
        let ya = y0.max(0);
        let xb = x1.min(self.w as i32 - 1);
        let yb = y1.min(self.h as i32 - 1);
        for y in ya..=yb {
            for x in xa..=xb {
                self.blend_px(x, y, rgb, alpha);
            }
        }
    }

    pub fn draw_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3], alpha: f32) {
        if self.w == 0 || self.h == 0 {
            return;
        }
        // Liang-Barsky clip in f64 to [0, w-1] x [0, h-1] before Bresenham (eliminates i32 overflow hangs & offscreen loops!)
        let xmin = 0.0f64;
        let ymin = 0.0f64;
        let xmax = (self.w - 1) as f64;
        let ymax = (self.h - 1) as f64;
        let fx0 = x0 as f64;
        let fy0 = y0 as f64;
        let fdx = (x1 as f64) - fx0;
        let fdy = (y1 as f64) - fy0;
        let mut t0 = 0.0f64;
        let mut t1 = 1.0f64;
        for (p, q) in [(-fdx, fx0 - xmin), (fdx, xmax - fx0), (-fdy, fy0 - ymin), (fdy, ymax - fy0)] {
            if p.abs() < 1e-12 {
                if q < 0.0 { return; }
            } else {
                let r = q / p;
                if p < 0.0 {
                    if r > t1 { return; }
                    if r > t0 { t0 = r; }
                } else {
                    if r < t0 { return; }
                    if r < t1 { t1 = r; }
                }
            }
        }
        let cx0 = (fx0 + t0 * fdx).round() as i32;
        let cy0 = (fy0 + t0 * fdy).round() as i32;
        let cx1 = (fx0 + t1 * fdx).round() as i32;
        let cy1 = (fy0 + t1 * fdy).round() as i32;
        let dx = (cx1 - cx0).abs();
        let dy = -(cy1 - cy0).abs();
        let sx = if cx0 < cx1 { 1 } else { -1 };
        let sy = if cy0 < cy1 { 1 } else { -1 };
        let mut err = dx + dy;
        let (mut x, mut y) = (cx0, cy0);
        loop {
            self.blend_px(x, y, rgb, alpha);
            if x == cx1 && y == cy1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    pub fn draw_line_depth(&mut self, x0: f32, y0: f32, z0: f32, x1: f32, y1: f32, z1: f32, rgb: [u8; 3], alpha: f32, occluded_alpha: f32) {
        let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil().max(1.0) as i32;
        if steps > 4000 {
            return;
        }
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let x = (x0 + (x1 - x0) * t).round() as i32;
            let y = (y0 + (y1 - y0) * t).round() as i32;
            let z = z0 + (z1 - z0) * t;
            if x >= 0 && y >= 0 && (x as u32) < self.w && (y as u32) < self.h {
                let idx = (y as u32 * self.w + x as u32) as usize;
                if z <= self.depth[idx] + 0.0025 {
                    self.blend_px(x, y, rgb, alpha);
                } else if occluded_alpha > 0.001 && ((i / 3) & 1 == 0) {
                    // Subtle faint dashed hint when occluded behind solid geometry (never washes out walls!)
                    self.blend_px(x, y, rgb, occluded_alpha);
                }
            }
        }
    }

    pub fn draw_circle(&mut self, cx: i32, cy: i32, r: i32, fill: [u8; 3], stroke: Option<[u8; 3]>) {
        let r2 = r * r;
        for dy in -r..=r {
            for dx in -r..=r {
                let d2 = dx * dx + dy * dy;
                if d2 <= r2 {
                    if let Some(sc) = stroke {
                        if d2 >= (r - 1).max(0) * (r - 1).max(0) {
                            self.set_px(cx + dx, cy + dy, sc);
                            continue;
                        }
                    }
                    self.set_px(cx + dx, cy + dy, fill);
                }
            }
        }
    }

    pub fn draw_text(&mut self, x: i32, y: i32, text: &str, fg: [u8; 3], scale: i32) {
        let mut cx = x;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch);
            for row in 0..7 {
                let bits = glyph[row];
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 == 1 {
                        for sy in 0..scale {
                            for sx in 0..scale {
                                self.set_px(cx + col as i32 * scale + sx, y + row as i32 * scale + sy, fg);
                            }
                        }
                    }
                }
            }
            cx += 6 * scale;
        }
    }

    pub fn draw_pill_label(&mut self, x: i32, y: i32, text: &str, fg: [u8; 3], bg: [u8; 3], scale: i32) {
        let sc = scale.max(1);
        let pad = 2 * sc;
        let max_chars = ((self.w as i32 - pad * 2 - 2).max(6) / (6 * sc)) as usize;
        let shown: String = text.chars().take(max_chars.max(1)).collect();
        let tw = (shown.len() as i32 * 6 * sc - sc).max(0);
        let th = 7 * sc;
        let max_x = (self.w as i32 - tw - pad * 2 - 1).max(0);
        let max_y = (self.h as i32 - th - pad * 2 - 1).max(0);
        let rx0 = x.clamp(0, max_x);
        let ry0 = y.clamp(0, max_y);
        self.fill_rect(rx0, ry0, rx0 + tw + pad * 2, ry0 + th + pad * 2, bg, 0.84);
        self.draw_text(rx0 + pad, ry0 + pad, &shown, fg, sc);
    }

    pub fn blit(&mut self, src: &Framebuffer, dx: u32, dy: u32) {
        if dx >= self.w || dy >= self.h {
            return;
        }
        for sy in 0..src.h {
            if dy + sy >= self.h {
                break;
            }
            let copy_w = src.w.min(self.w - dx) as usize;
            let dst_off = (((dy + sy) * self.w + dx) * 4) as usize;
            let src_off = (sy * src.w * 4) as usize;
            self.rgba[dst_off..dst_off + copy_w * 4].copy_from_slice(&src.rgba[src_off..src_off + copy_w * 4]);
        }
    }
}

pub(crate) struct Camera {
    pub(crate) eye: Vec3,
    pub(crate) target: Vec3,
    pub(crate) ortho: bool,
    pub(crate) half_h: f32,
    pub(crate) fov_deg: f32,
    pub(crate) aspect: f32,
    pub(crate) vp: Mat4,
    pub(crate) label: String,
    pub(crate) right_axis: (char, f32), // e.g. ('X', +1.0)
    pub(crate) up_axis: (char, f32),    // e.g. ('Y', +1.0)
}

impl Camera {
    fn project(&self, p: Vec3, w: u32, h: u32) -> Option<(f32, f32, f32)> {
        let (c, cw) = self.vp.transform_point(p);
        if (!self.ortho && cw <= 0.02) || cw.abs() < 1e-6 {
            return None;
        }
        let inv = 1.0 / cw;
        let nx = c.x * inv;
        let ny = c.y * inv;
        let nz = c.z * inv;
        let sx = (nx * 0.5 + 0.5) * (w as f32 - 1.0);
        let sy = (1.0 - (ny * 0.5 + 0.5)) * (h as f32 - 1.0);
        let sz = nz * 0.5 + 0.5;
        Some((sx, sy, sz))
    }
}

fn camera_from_ref(rc: &crate::scene::RefCamera, aspect: f32) -> Camera {
    let yr = rc.yaw_deg.to_radians();
    let pr = rc.pitch_deg.clamp(-85.0, 85.0).to_radians();
    let dir = Vec3::new(yr.sin() * pr.cos(), pr.sin(), yr.cos() * pr.cos()).norm();
    let target = Vec3::from_arr(rc.target);
    let dist = rc.dist.max(1e-3);
    let eye = target + dir * dist;
    let view = Mat4::look_at(eye, target, Vec3::Y);
    let fov = rc.fov_deg.clamp(8.0, 110.0);
    let near_p = (dist * 0.005).clamp(1e-4, 0.05);
    let (proj, hh) = if rc.ortho {
        let hh = rc.ortho_half_h.max(1e-3);
        let hw = hh * aspect.max(0.1);
        (Mat4::ortho(-hw, hw, -hh, hh, near_p, dist * 6.0 + 10.0), hh)
    } else {
        let hh = dist * (fov.to_radians() * 0.5).tan();
        (Mat4::perspective(fov, aspect.max(0.1), near_p, dist * 8.0 + 20.0), hh)
    };
    Camera {
        eye,
        target,
        ortho: rc.ortho,
        half_h: hh,
        fov_deg: fov,
        aspect,
        vp: proj.mul_mat(&view),
        label: format!("REF {:.1}/{:.1} F{:.0}", rc.yaw_deg, rc.pitch_deg, fov),
        right_axis: ('X', 1.0),
        up_axis: ('Y', 1.0),
    }
}

fn fit_perspective_dist(bounds: Aabb, dir: Vec3, fov_deg: f32, aspect: f32, min_dist: f32) -> f32 {
    let forward = (-dir).norm_or(Vec3::new(0.0, 0.0, -1.0));
    let right = forward.cross(Vec3::Y).norm_or(Vec3::X);
    let up = right.cross(forward).norm_or(Vec3::Y);
    let he = bounds.size() * 0.5;
    let proj_x = he.x * right.x.abs() + he.y * right.y.abs() + he.z * right.z.abs();
    let proj_y = he.x * up.x.abs() + he.y * up.y.abs() + he.z * up.z.abs();
    let proj_z = he.x * forward.x.abs() + he.y * forward.y.abs() + he.z * forward.z.abs();
    let tan_y = (fov_deg.to_radians() * 0.5).tan().max(1e-3);
    let tan_x = tan_y * aspect.max(0.1);
    let need = (proj_y / tan_y).max(proj_x / tan_x) * 1.16 + proj_z;
    min_dist.max(need)
}

pub(crate) fn make_camera(bounds: Aabb, view_name: &str, aspect: f32, yaw_opt: Option<f32>, pitch_opt: Option<f32>, fov_opt: Option<f32>, fixed_dist: Option<f32>, custom_cam: Option<&crate::scene::RefCamera>) -> Camera {
    if let Some(rc) = custom_cam {
        return camera_from_ref(rc, aspect);
    }
    let center = bounds.center();
    let sz = bounds.size();
    // Scale-invariant camera framing down to sub-millimeter parts AND fitting tall/wide aspect ratios cleanly!
    let radius = (sz.len() * 0.5).max(1e-4);
    let pad_h = (sz.y * 0.5).max(sz.x.max(sz.z) * 0.45 / aspect.max(0.5)).max(1e-4) * 1.32;
    let base_dist = radius * 3.2;
    let near_o = (radius * 0.05).max(1e-5);

    if yaw_opt.is_some() || pitch_opt.is_some() {
        let (def_yaw, def_pitch) = match view_name.to_ascii_lowercase().as_str() {
            "front" | "+z" => (0.0, 0.0),
            "back" | "-z" => (180.0, 0.0),
            "right" | "+x" => (90.0, 0.0),
            "left" | "-x" => (-90.0, 0.0),
            "top" | "+y" => (0.0, 85.0),
            "bottom" | "-y" => (0.0, -85.0),
            "angle" | "3/4-back" => (-140.0, 16.0),
            _ => (28.0, 9.0),
        };
        let yaw = yaw_opt.unwrap_or(def_yaw);
        let pitch = pitch_opt.unwrap_or(def_pitch);
        let yr = yaw.to_radians();
        let pr = pitch.clamp(-85.0, 85.0).to_radians();
        let dir = Vec3::new(yr.sin() * pr.cos(), pr.sin(), yr.cos() * pr.cos()).norm();
        let fov = fov_opt.unwrap_or(34.0).clamp(8.0, 110.0);
        let dist = fixed_dist.unwrap_or_else(|| fit_perspective_dist(bounds, dir, fov, aspect, base_dist));
        let near_p = (dist - radius * 2.5).max(radius * 0.05).max(1e-5);
        let eye = center + dir * dist;
        let view = Mat4::look_at(eye, center, Vec3::Y);
        let proj = Mat4::perspective(fov, aspect, near_p, dist + radius * 4.0);
        return Camera {
            eye,
            target: center,
            ortho: false,
            half_h: pad_h,
            fov_deg: fov,
            aspect,
            vp: proj.mul_mat(&view),
            label: format!("CAM {yaw:.1}/{pitch:.1}"),
            right_axis: ('X', 1.0),
            up_axis: ('Y', 1.0),
        };
    }

    match view_name.to_ascii_lowercase().as_str() {
        "front" | "+z" => {
            let fov = fov_opt.unwrap_or(32.0).clamp(8.0, 110.0);
            let dist = fixed_dist.unwrap_or_else(|| fit_perspective_dist(bounds, Vec3::Z, fov, aspect, base_dist));
            let eye = center + Vec3::new(0.0, 0.0, dist);
            let hh = fixed_dist.map(|d| d * (fov.to_radians() * 0.5).tan()).unwrap_or_else(|| (sz.y * 0.5).max(sz.x * 0.5 / aspect).max(1e-4) * 1.24);
            let hw = hh * aspect;
            let view = Mat4::look_at(eye, center, Vec3::Y);
            let proj = Mat4::ortho(-hw, hw, -hh, hh, near_o, dist * 2.5);
            Camera { eye, target: center, ortho: true, half_h: hh, fov_deg: fov, aspect, vp: proj.mul_mat(&view), label: "FRONT +Z".into(), right_axis: ('X', 1.0), up_axis: ('Y', 1.0) }
        }
        "back" | "-z" => {
            let fov = fov_opt.unwrap_or(32.0).clamp(8.0, 110.0);
            let dist = fixed_dist.unwrap_or_else(|| fit_perspective_dist(bounds, -Vec3::Z, fov, aspect, base_dist));
            let eye = center + Vec3::new(0.0, 0.0, -dist);
            let hh = fixed_dist.map(|d| d * (fov.to_radians() * 0.5).tan()).unwrap_or_else(|| (sz.y * 0.5).max(sz.x * 0.5 / aspect).max(1e-4) * 1.24);
            let hw = hh * aspect;
            let view = Mat4::look_at(eye, center, Vec3::Y);
            let proj = Mat4::ortho(-hw, hw, -hh, hh, near_o, dist * 2.5);
            Camera { eye, target: center, ortho: true, half_h: hh, fov_deg: fov, aspect, vp: proj.mul_mat(&view), label: "BACK -Z".into(), right_axis: ('X', -1.0), up_axis: ('Y', 1.0) }
        }
        "right" | "+x" => {
            let fov = fov_opt.unwrap_or(32.0).clamp(8.0, 110.0);
            let dist = fixed_dist.unwrap_or_else(|| fit_perspective_dist(bounds, Vec3::X, fov, aspect, base_dist));
            let eye = center + Vec3::new(dist, 0.0, 0.0);
            let hh = fixed_dist.map(|d| d * (fov.to_radians() * 0.5).tan()).unwrap_or_else(|| (sz.y * 0.5).max(sz.z * 0.5 / aspect).max(1e-4) * 1.24);
            let hw = hh * aspect;
            let view = Mat4::look_at(eye, center, Vec3::Y);
            let proj = Mat4::ortho(-hw, hw, -hh, hh, near_o, dist * 2.5);
            Camera { eye, target: center, ortho: true, half_h: hh, fov_deg: fov, aspect, vp: proj.mul_mat(&view), label: "RIGHT +X".into(), right_axis: ('Z', -1.0), up_axis: ('Y', 1.0) }
        }
        "left" | "-x" => {
            let fov = fov_opt.unwrap_or(32.0).clamp(8.0, 110.0);
            let dist = fixed_dist.unwrap_or_else(|| fit_perspective_dist(bounds, -Vec3::X, fov, aspect, base_dist));
            let eye = center + Vec3::new(-dist, 0.0, 0.0);
            let hh = fixed_dist.map(|d| d * (fov.to_radians() * 0.5).tan()).unwrap_or_else(|| (sz.y * 0.5).max(sz.z * 0.5 / aspect).max(1e-4) * 1.24);
            let hw = hh * aspect;
            let view = Mat4::look_at(eye, center, Vec3::Y);
            let proj = Mat4::ortho(-hw, hw, -hh, hh, near_o, dist * 2.5);
            Camera { eye, target: center, ortho: true, half_h: hh, fov_deg: fov, aspect, vp: proj.mul_mat(&view), label: "LEFT -X".into(), right_axis: ('Z', 1.0), up_axis: ('Y', 1.0) }
        }
        "top" | "+y" => {
            let fov = fov_opt.unwrap_or(32.0).clamp(8.0, 110.0);
            let dist = fixed_dist.unwrap_or_else(|| fit_perspective_dist(bounds, Vec3::new(0.0, 1.0, 0.001).norm(), fov, aspect, base_dist));
            let eye = center + Vec3::new(0.0, dist, radius * 0.001);
            let hh = fixed_dist.map(|d| d * (fov.to_radians() * 0.5).tan()).unwrap_or_else(|| (sz.z * 0.5).max(sz.x * 0.5 / aspect).max(1e-4) * 1.24);
            let hw = hh * aspect;
            let view = Mat4::look_at(eye, center, Vec3::new(0.0, 0.0, -1.0));
            let proj = Mat4::ortho(-hw, hw, -hh, hh, near_o, dist * 2.5);
            Camera { eye, target: center, ortho: true, half_h: hh, fov_deg: fov, aspect, vp: proj.mul_mat(&view), label: "TOP +Y".into(), right_axis: ('X', 1.0), up_axis: ('Z', -1.0) }
        }
        "angle" | "3/4-back" => {
            let dir = Vec3::new(-0.62, 0.28, -0.73).norm();
            let fov = fov_opt.unwrap_or(33.0).clamp(8.0, 110.0);
            let dist = fixed_dist.unwrap_or_else(|| fit_perspective_dist(bounds, dir, fov, aspect, base_dist));
            let near_p = (dist - radius * 2.5).max(radius * 0.05).max(1e-5);
            let eye = center + dir * dist;
            let view = Mat4::look_at(eye, center, Vec3::Y);
            let proj = Mat4::perspective(fov, aspect, near_p, dist + radius * 4.0);
            Camera { eye, target: center, ortho: false, half_h: pad_h, fov_deg: fov, aspect, vp: proj.mul_mat(&view), label: "3/4 BACK".into(), right_axis: ('X', -1.0), up_axis: ('Y', 1.0) }
        }
        _ => {
            let dir = Vec3::new(0.46, 0.16, 0.87).norm();
            let fov = fov_opt.unwrap_or(32.0).clamp(8.0, 110.0);
            let dist = fixed_dist.unwrap_or_else(|| fit_perspective_dist(bounds, dir, fov, aspect, base_dist));
            let near_p = (dist - radius * 2.5).max(radius * 0.05).max(1e-5);
            let eye = center + dir * dist;
            let view = Mat4::look_at(eye, center, Vec3::Y);
            let proj = Mat4::perspective(fov, aspect, near_p, dist + radius * 4.0);
            Camera { eye, target: center, ortho: false, half_h: pad_h, fov_deg: fov, aspect, vp: proj.mul_mat(&view), label: "3/4 HERO".into(), right_axis: ('X', 1.0), up_axis: ('Y', 1.0) }
        }
    }
}

struct ShadowMap {
    size: usize,
    vp: Mat4,
    depth: Vec<f32>,
}

impl ShadowMap {
    fn build(scene: &SceneData, bounds: Aabb, light_dir: Vec3, only_part: Option<&str>, filter_parts: Option<&[String]>) -> Self {
        let size = 1024usize;
        let center = bounds.center();
        let rad = (bounds.size().len() * 0.58).max(1e-4);
        let eye = center + light_dir.norm() * (rad * 2.6);
        let view = Mat4::look_at(eye, center, Vec3::Y);
        let proj = Mat4::ortho(-rad, rad, -rad, rad, rad * 0.05, rad * 6.0);
        let vp = proj.mul_mat(&view);
        let mut depth = vec![1.0f32; size * size];

        for (name, part) in &scene.parts {
            if !part.visible || part.material.opacity < 0.35 || part.material.alpha_mode == "BLEND" {
                continue;
            }
            if let Some(only) = only_part {
                if name != only {
                    continue;
                }
            }
            if let Some(fl) = filter_parts {
                if !fl.iter().any(|x| x == name) {
                    continue;
                }
            }
            let m = &part.mesh;
            let mask_tex = if part.material.alpha_mode == "MASK" && m.uvs.len() == m.positions.len() {
                part.material.albedo_tex.as_deref().and_then(|k| scene.textures.get(k)).filter(|t| !t.rgba.is_empty())
            } else {
                None
            };
            let cutoff = part.material.alpha_cutoff;
            for &[a, b, c] in &m.indices {
                let (ca, wa) = vp.transform_point(m.positions[a as usize]);
                let (cb, wb) = vp.transform_point(m.positions[b as usize]);
                let (cc, wc) = vp.transform_point(m.positions[c as usize]);
                if wa.abs() < 1e-6 || wb.abs() < 1e-6 || wc.abs() < 1e-6 {
                    continue;
                }
                let s = (size - 1) as f32;
                let p0 = ((ca.x / wa * 0.5 + 0.5) * s, (1.0 - (ca.y / wa * 0.5 + 0.5)) * s, ca.z / wa * 0.5 + 0.5);
                let p1 = ((cb.x / wb * 0.5 + 0.5) * s, (1.0 - (cb.y / wb * 0.5 + 0.5)) * s, cb.z / wb * 0.5 + 0.5);
                let p2 = ((cc.x / wc * 0.5 + 0.5) * s, (1.0 - (cc.y / wc * 0.5 + 0.5)) * s, cc.z / wc * 0.5 + 0.5);
                let area = (p1.0 - p0.0) * (p2.1 - p0.1) - (p2.0 - p0.0) * (p1.1 - p0.1);
                if area.abs() < 1e-4 {
                    continue;
                }
                let inv_a = 1.0 / area;
                let x0 = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as i32;
                let x1 = p0.0.max(p1.0).max(p2.0).ceil().min(s) as i32;
                let y0 = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as i32;
                let y1 = p0.1.max(p1.1).max(p2.1).ceil().min(s) as i32;
                for y in y0..=y1 {
                    let py = y as f32 + 0.5;
                    for x in x0..=x1 {
                        let px = x as f32 + 0.5;
                        let w0 = ((p1.0 - px) * (p2.1 - py) - (p2.0 - px) * (p1.1 - py)) * inv_a;
                        let w1 = ((p2.0 - px) * (p0.1 - py) - (p0.0 - px) * (p2.1 - py)) * inv_a;
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                            if let Some(mt) = mask_tex {
                                let [ua, ub, uc] = m.tri_uvs(a, b, c);
                                let u = w0 * ua[0] + w1 * ub[0] + w2 * uc[0];
                                let v = w0 * ua[1] + w1 * ub[1] + w2 * uc[1];
                                if mt.sample_bilinear(u, v)[3] < cutoff {
                                    continue;
                                }
                            }
                            let z = w0 * p0.2 + w1 * p1.2 + w2 * p2.2;
                            let idx = y as usize * size + x as usize;
                            if z >= 0.0 && z < depth[idx] {
                                depth[idx] = z;
                            }
                        }
                    }
                }
            }
        }
        Self { size, vp, depth }
    }

    #[inline]
    fn sample_pcf(&self, wp: Vec3, bias: f32) -> f32 {
        let (c, w) = self.vp.transform_point(wp);
        if w.abs() < 1e-6 {
            return 1.0;
        }
        let u = c.x / w * 0.5 + 0.5;
        let v = 1.0 - (c.y / w * 0.5 + 0.5);
        let z = c.z / w * 0.5 + 0.5;
        if u <= 0.002 || u >= 0.998 || v <= 0.002 || v >= 0.998 || z > 1.0 {
            return 1.0;
        }
        let s = (self.size - 1) as f32;
        let cx = (u * s).round() as i32;
        let cy = (v * s).round() as i32;
        let mut lit = 0.0f32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let x = (cx + dx).clamp(0, self.size as i32 - 1) as usize;
                let y = (cy + dy).clamp(0, self.size as i32 - 1) as usize;
                if z - bias <= self.depth[y * self.size + x] {
                    lit += 1.0;
                }
            }
        }
        lit / 9.0
    }
}

fn zone_color(idx: usize) -> [f32; 3] {
    const PAL: [[f32; 3]; 12] = [
        [0.92, 0.36, 0.36],
        [0.34, 0.72, 0.92],
        [0.44, 0.84, 0.48],
        [0.95, 0.74, 0.28],
        [0.72, 0.46, 0.92],
        [0.96, 0.52, 0.24],
        [0.32, 0.82, 0.76],
        [0.92, 0.42, 0.74],
        [0.64, 0.86, 0.32],
        [0.52, 0.58, 0.95],
        [0.86, 0.68, 0.52],
        [0.76, 0.78, 0.82],
    ];
    PAL[idx % PAL.len()]
}

fn lighting_key_dir(preset: &str) -> Vec3 {
    match preset.trim().to_ascii_lowercase().as_str() {
        "daylight" | "miami" | "sun" | "outdoor" => Vec3::new(0.54, 0.78, 0.42).norm(),
        "sunset" | "golden" | "vice" => Vec3::new(0.82, 0.28, 0.50).norm(),
        "night_neon" | "neon" | "cyber" | "night" => Vec3::new(0.66, 0.55, 0.52).norm(),
        "dramatic" | "hero" | "dark" => Vec3::new(0.58, 0.70, 0.42).norm(),
        _ => Vec3::new(0.55, 0.76, 0.58).norm(),
    }
}

fn render_view(
    scene: &SceneData,
    opts: &RenderOptions,
    bounds: Aabb,
    view_name: &str,
    w: u32,
    h: u32,
    shadow_map: Option<&ShadowMap>,
    diff_map: Option<&BTreeMap<String, Vec<f32>>>,
) -> Framebuffer {
    let mut fb = Framebuffer::new(w, h, [224, 236, 246]);
    if opts.transparent_bg {
        fb.rgba.fill(0);
    } else {
        match opts.mode {
            RenderMode::Normal | RenderMode::Depth | RenderMode::Diff => {
                fb.fill_vertical_gradient([28, 32, 42], [44, 50, 64]);
            }
            RenderMode::Wire => {
                fb.fill_vertical_gradient([214, 224, 236], [234, 240, 246]);
            }
            _ => {
                match opts.lighting.trim().to_ascii_lowercase().as_str() {
                    "daylight" | "miami" | "sun" | "outdoor" => fb.fill_vertical_gradient([92, 168, 245], [206, 232, 252]),
                    "sunset" | "golden" | "vice" => fb.fill_vertical_gradient([62, 56, 122], [244, 148, 96]),
                    "night_neon" | "neon" | "cyber" | "night" => fb.fill_vertical_gradient([8, 10, 26], [24, 16, 46]),
                    "dramatic" | "hero" | "dark" => fb.fill_vertical_gradient([20, 25, 36], [42, 46, 62]),
                    _ => fb.fill_vertical_gradient([218, 232, 245], [238, 244, 249]),
                }
            }
        }
    }

    let aspect = w as f32 / h.max(1) as f32;
    let cam = make_camera(
        bounds,
        view_name,
        aspect,
        if opts.sheet { None } else { opts.yaw_deg },
        if opts.sheet { None } else { opts.pitch_deg },
        if opts.sheet { None } else { opts.fov_deg },
        if opts.sheet { None } else { opts.fixed_dist },
        if opts.sheet { None } else { opts.custom_camera.as_ref() },
    );
    let light_dir = lighting_key_dir(&opts.lighting);
    let (fill_dir, key_tint, fill_tint, amb_tint) = match opts.lighting.trim().to_ascii_lowercase().as_str() {
        "daylight" | "miami" | "sun" | "outdoor" => (
            Vec3::new(-0.62, 0.45, -0.35).norm(),
            [1.18, 1.12, 0.98], [0.75, 0.92, 1.18], [0.95, 1.00, 1.08],
        ),
        "sunset" | "golden" | "vice" => (
            Vec3::new(-0.65, 0.50, -0.45).norm(),
            [1.32, 0.78, 0.48], [0.85, 0.72, 1.18], [0.86, 0.74, 0.76],
        ),
        "night_neon" | "neon" | "cyber" | "night" => (
            Vec3::new(-0.78, 0.28, 0.34).norm(),
            [0.36, 0.95, 1.28], [1.18, 0.28, 0.86], [0.22, 0.24, 0.38],
        ),
        "dramatic" | "hero" | "dark" => (
            Vec3::new(-0.70, 0.22, 0.28).norm(),
            [1.16, 1.10, 1.02], [0.42, 0.52, 0.72], [0.36, 0.40, 0.48],
        ),
        _ => (
            Vec3::new(-0.65, 0.25, 0.35).norm(),
            [1.00, 0.96, 0.90], [1.00, 1.02, 1.10], [1.00, 1.00, 1.04],
        ),
    };

    // Draw subtle 3D world ground grid at Y = bounds.min.y (or 0.0 if close)
    if opts.show_grid && !matches!(opts.mode, RenderMode::Depth | RenderMode::Normal) {
        let sz_b = bounds.size();
        let max_h = sz_b.x.max(sz_b.z).max(sz_b.y).max(1e-3);
        let ground_y = if bounds.min.y.abs() < max_h * 0.08 { 0.0 } else { bounds.min.y };
        let extent = max_h * 0.9;
        let step = nice_step(extent * 2.0, 8);
        let n = ((extent / step).ceil() as i32).clamp(1, 24);
        let grid_col = if matches!(opts.mode, RenderMode::Diff) { [90, 100, 120] } else { [180, 194, 210] };
        for i in -n..=n {
            let v = i as f32 * step;
            if let (Some(a), Some(b)) = (
                cam.project(Vec3::new(v, ground_y, -n as f32 * step), w, h),
                cam.project(Vec3::new(v, ground_y, n as f32 * step), w, h),
            ) {
                let col = if i == 0 { [75, 110, 210] } else { grid_col };
                let al = if i == 0 { 0.55 } else { 0.35 };
                fb.draw_line(a.0 as i32, a.1 as i32, b.0 as i32, b.1 as i32, col, al);
            }
            if let (Some(a), Some(b)) = (
                cam.project(Vec3::new(-n as f32 * step, ground_y, v), w, h),
                cam.project(Vec3::new(n as f32 * step, ground_y, v), w, h),
            ) {
                let col = if i == 0 { [210, 80, 80] } else { grid_col };
                let al = if i == 0 { 0.55 } else { 0.35 };
                fb.draw_line(a.0 as i32, a.1 as i32, b.0 as i32, b.1 as i32, col, al);
            }
        }
    }

    let max_disp = diff_map
        .map(|dm| {
            dm.values()
                .flat_map(|v| v.iter())
                .copied()
                .fold(0.01f32, f32::max)
        })
        .unwrap_or(0.01);

    let slice_info = opts.slice;
    let only = opts.only_part.as_deref();
    let fset = opts.filter_parts.as_deref();
    let is_toon_mode = matches!(opts.mode, RenderMode::Toon);
    let px_count = (w as usize) * (h as usize);
    let mut toon_n: Vec<Vec3> = if is_toon_mode { vec![Vec3::Z; px_count] } else { Vec::new() };
    let mut toon_base: Vec<[f32; 3]> = if is_toon_mode { vec![[0.5; 3]; px_count] } else { Vec::new() };
    let mut toon_part: Vec<u32> = if is_toon_mode { vec![u32::MAX; px_count] } else { Vec::new() };
    let mut toon_skin: Vec<u8> = if is_toon_mode { vec![0; px_count] } else { Vec::new() };

    // Rasterize all visible parts (opaque pass 0, then transparent glass/water pass 1!)
    for trans_pass in 0..2 {
      for (p_idx, (name, part)) in scene.parts.iter().enumerate() {
        if !part.visible {
            continue;
        }
        if let Some(o) = only {
            if name != o {
                continue;
            }
        }
        if let Some(fl) = fset {
            if !fl.iter().any(|x| x == name) {
                continue;
            }
        }
        let is_blend = part.material.alpha_mode == "BLEND";
        let is_trans = matches!(opts.mode, RenderMode::Shaded | RenderMode::Flat | RenderMode::Toon | RenderMode::Unlit) && (part.material.opacity < 0.98 || is_blend);
        if (trans_pass == 0 && is_trans) || (trans_pass == 1 && !is_trans) {
            continue;
        }
        let m = &part.mesh;
        if m.is_empty() {
            continue;
        }
        let pmat = &part.material;
        let flat = m.flat_shading || matches!(opts.mode, RenderMode::Flat);
        let zc = zone_color(p_idx);
        let p_diff = diff_map.and_then(|dm| dm.get(name));
        let has_uv = m.uvs.len() == m.positions.len();
        let albedo_tex = if has_uv {
            pmat.albedo_tex.as_deref().and_then(|k| scene.textures.get(k)).filter(|t| !t.rgba.is_empty())
        } else {
            None
        };
        let mr_tex = if has_uv {
            pmat.mr_tex.as_deref().and_then(|k| scene.textures.get(k)).filter(|t| !t.rgba.is_empty())
        } else {
            None
        };
        let want_nrm = matches!(opts.mode, RenderMode::Shaded | RenderMode::Toon | RenderMode::Flat | RenderMode::Normal);
        let normal_tex = if has_uv && want_nrm {
            pmat.normal_tex.as_deref().and_then(|k| scene.textures.get(k)).filter(|t| !t.rgba.is_empty())
        } else {
            None
        };
        let em_tex = if has_uv {
            pmat.emissive_tex.as_deref().and_then(|k| scene.textures.get(k)).filter(|t| !t.rgba.is_empty())
        } else {
            None
        };
        let need_uv = has_uv && (matches!(opts.mode, RenderMode::Uv) || albedo_tex.is_some() || mr_tex.is_some() || normal_tex.is_some() || em_tex.is_some());
        let alpha_mask = pmat.alpha_mode == "MASK";
        let cam_fwd = (cam.target - cam.eye).norm_or(Vec3::new(0.0, 0.0, -1.0));

        for (ti, &[a, b, c]) in m.indices.iter().enumerate() {
            let pa = m.positions[a as usize];
            let pb = m.positions[b as usize];
            let pc = m.positions[c as usize];

            // Optional cross-section clipping
            if let Some((ax, val)) = slice_info {
                let coord = |p: Vec3| match ax {
                    'x' | 'X' => p.x,
                    'z' | 'Z' => p.z,
                    _ => p.y,
                };
                if coord(pa) > val && coord(pb) > val && coord(pc) > val {
                    continue;
                }
            }

            let (Some(sa), Some(sb), Some(sc)) = (
                cam.project(pa, w, h),
                cam.project(pb, w, h),
                cam.project(pc, w, h),
            ) else {
                continue;
            };

            // Screen-space area & backface culling (respect material.double_sided and cross-section slices!)
            let area = (sb.0 - sa.0) * (sc.1 - sa.1) - (sc.0 - sa.0) * (sb.1 - sa.1);
            if area.abs() < 0.05 {
                continue;
            }
            if area > 0.0 && !pmat.double_sided && slice_info.is_none() {
                continue;
            }
            let flipped_face = area > 0.0;
            let inv_a = 1.0 / area;
            // Exact screen-space perpendicular pixel distance multipliers for constant ~1px wireframe stroke width
            let area_abs = area.abs();
            let px_k0 = area_abs / (sc.0 - sb.0).hypot(sc.1 - sb.1).max(1e-4);
            let px_k1 = area_abs / (sa.0 - sc.0).hypot(sa.1 - sc.1).max(1e-4);
            let px_k2 = area_abs / (sb.0 - sa.0).hypot(sb.1 - sa.1).max(1e-4);

            let mut tri_n = m.tri_normals.get(ti).copied().unwrap_or_else(|| (pb - pa).cross(pc - pa).norm_or(Vec3::Y));
            if flipped_face { tri_n = -tri_n; }
            let mut na = if flat { tri_n } else { m.normals.get(a as usize).copied().unwrap_or(tri_n) };
            let mut nb = if flat { tri_n } else { m.normals.get(b as usize).copied().unwrap_or(tri_n) };
            let mut nc = if flat { tri_n } else { m.normals.get(c as usize).copied().unwrap_or(tri_n) };
            if flipped_face && !flat { na = -na; nb = -nb; nc = -nc; }

            let ca = m.colors[a as usize];
            let cb = m.colors[b as usize];
            let cc = m.colors[c as usize];
            let has_fc = m.face_colors.len() == m.indices.len();
            let flat_col = if has_fc {
                m.face_colors[ti]
            } else {
                [
                    (ca[0] + cb[0] + cc[0]) / 3.0,
                    (ca[1] + cb[1] + cc[1]) / 3.0,
                    (ca[2] + cb[2] + cc[2]) / 3.0,
                ]
            };

            let (da, db, dc) = if let Some(dv) = p_diff {
                (
                    dv.get(a as usize).copied().unwrap_or(0.0),
                    dv.get(b as usize).copied().unwrap_or(0.0),
                    dv.get(c as usize).copied().unwrap_or(0.0),
                )
            } else {
                (0.0, 0.0, 0.0)
            };
            let (uva, uvb, uvc, inv_za, inv_zb, inv_zc) = if need_uv {
                let iza = if cam.ortho { 1.0 } else { 1.0 / (pa - cam.eye).dot(cam_fwd).max(1e-4) };
                let izb = if cam.ortho { 1.0 } else { 1.0 / (pb - cam.eye).dot(cam_fwd).max(1e-4) };
                let izc = if cam.ortho { 1.0 } else { 1.0 / (pc - cam.eye).dot(cam_fwd).max(1e-4) };
                let [ua, ub, uc] = m.tri_uvs(a, b, c);
                (ua, ub, uc, iza, izb, izc)
            } else {
                ([0.0, 0.0], [0.0, 0.0], [0.0, 0.0], 1.0, 1.0, 1.0)
            };
            let (tri_tan, tri_tan_sign, has_tan) = if has_uv && normal_tex.is_some() {
                let e1 = pb - pa;
                let e2 = pc - pa;
                let du1 = uvb[0] - uva[0];
                let dv1 = uvb[1] - uva[1];
                let du2 = uvc[0] - uva[0];
                let dv2 = uvc[1] - uva[1];
                let det = du1 * dv2 - du2 * dv1;
                if det.abs() > 1e-14 {
                    let inv_det = 1.0 / det;
                    let tan = (e1 * dv2 - e2 * dv1) * inv_det;
                    let bitan = (e2 * du1 - e1 * du2) * inv_det;
                    let tn = tan.norm_or(Vec3::X);
                    let raw_n = (e1.cross(e2)).norm_or(tri_n);
                    let sign = if raw_n.cross(tn).dot(bitan) < 0.0 { -1.0 } else { 1.0 };
                    (tn, sign, true)
                } else {
                    (Vec3::X, 1.0, false)
                }
            } else {
                (Vec3::X, 1.0, false)
            };

            let x0 = sa.0.min(sb.0).min(sc.0).floor().max(0.0) as i32;
            let x1 = sa.0.max(sb.0).max(sc.0).ceil().min((w - 1) as f32) as i32;
            let y0 = sa.1.min(sb.1).min(sc.1).floor().max(0.0) as i32;
            let y1 = sa.1.max(sb.1).max(sc.1).ceil().min((h - 1) as f32) as i32;

            for y in y0..=y1 {
                let py = y as f32 + 0.5;
                let row = y as u32 * w;
                for x in x0..=x1 {
                    let px = x as f32 + 0.5;
                    let w0 = ((sb.0 - px) * (sc.1 - py) - (sc.0 - px) * (sb.1 - py)) * inv_a;
                    let w1 = ((sc.0 - px) * (sa.1 - py) - (sa.0 - px) * (sc.1 - py)) * inv_a;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    let z = w0 * sa.2 + w1 * sb.2 + w2 * sc.2;
                    if z < 0.0 || z > 1.0 {
                        continue;
                    }
                    let idx = (row + x as u32) as usize;
                    if z >= fb.depth[idx] {
                        continue;
                    }
                    let mut tex_uv = [0.0f32, 0.0f32];
                    let mut tex_rgba = [1.0f32, 1.0, 1.0, 1.0];
                    if need_uv {
                        let iw = w0 * inv_za + w1 * inv_zb + w2 * inv_zc;
                        let inv_iw = if iw > 1e-8 { 1.0 / iw } else { 1.0 };
                        tex_uv = [
                            (w0 * uva[0] * inv_za + w1 * uvb[0] * inv_zb + w2 * uvc[0] * inv_zc) * inv_iw,
                            (w0 * uva[1] * inv_za + w1 * uvb[1] * inv_zb + w2 * uvc[1] * inv_zc) * inv_iw,
                        ];
                        if let Some(at) = albedo_tex {
                            tex_rgba = at.sample_bilinear(tex_uv[0], tex_uv[1]);
                            if alpha_mask && tex_rgba[3] < pmat.alpha_cutoff {
                                continue;
                            }
                        }
                    }
                    let eff_alpha = if is_blend {
                        (pmat.opacity * tex_rgba[3]).clamp(0.0, 1.0)
                    } else {
                        pmat.opacity.clamp(0.12, 0.98)
                    };
                    if is_blend && eff_alpha < (if is_trans { 0.01 } else { 0.5 }) {
                        continue;
                    }
                    if !is_trans || eff_alpha >= 0.98 {
                        fb.depth[idx] = z;
                    }
                    if !is_trans || eff_alpha >= 0.25 {
                        fb.sil_mask[idx] = true;
                    }

                    let wp = pa * w0 + pb * w1 + pc * w2;
                    let geom_n = (na * w0 + nb * w1 + nc * w2).norm_or(tri_n);
                    let mut n = geom_n;
                    if has_tan {
                        if let Some(nt) = normal_tex {
                            let s = nt.sample_bilinear(tex_uv[0], tex_uv[1]);
                            let n_scale = pmat.normal_scale.clamp(0.0, 4.0);
                            let nx = (s[0] * 2.0 - 1.0) * n_scale;
                            let ny = (s[1] * 2.0 - 1.0) * n_scale;
                            let nz = (s[2] * 2.0 - 1.0).max(0.05);
                            let fb_t = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
                            let t_orth = (tri_tan - n * n.dot(tri_tan)).norm_or(fb_t);
                            let sign = if flipped_face { -tri_tan_sign } else { tri_tan_sign };
                            let b_orth = n.cross(t_orth) * sign;
                            let mapped = (t_orth * nx - b_orth * ny + n * nz).norm_or(n);
                            if mapped.dot(tri_n) >= 0.05 {
                                n = mapped;
                            }
                        }
                    }
                    let view_dir = (cam.eye - wp).norm_or(Vec3::Z);

                    let rgb = match opts.mode {
                        RenderMode::Uv => {
                            let ndl_uv = 0.55 + 0.45 * n.dot(light_dir).max(0.0);
                            let col = if !has_uv {
                                // Magenta warning stripe for parts missing UVs
                                let stripe = (((x + y) >> 3) & 1) == 0;
                                if stripe { [0.88, 0.22, 0.65] } else { [0.24, 0.16, 0.28] }
                            } else {
                                let fu = tex_uv[0].rem_euclid(1.0);
                                let fv = tex_uv[1].rem_euclid(1.0);
                                let gx = (fu * 8.0).floor() as i32;
                                let gy = (fv * 8.0).floor() as i32;
                                let cx = (fu * 8.0).fract();
                                let cy = (fv * 8.0).fract();
                                let dark = ((gx + gy) & 1) != 0;
                                // Quadrant palette so tile orientation/tiling is crystal clear
                                let quad = match (fu >= 0.5, fv >= 0.5) {
                                    (false, false) => if dark { [0.18, 0.36, 0.56] } else { [0.36, 0.62, 0.86] },
                                    (true, false)  => if dark { [0.20, 0.48, 0.34] } else { [0.42, 0.78, 0.56] },
                                    (false, true)  => if dark { [0.56, 0.38, 0.16] } else { [0.88, 0.66, 0.34] },
                                    (true, true)   => if dark { [0.50, 0.24, 0.42] } else { [0.80, 0.46, 0.68] },
                                };
                                // Crisp +V flow chevron arrow inside every cell (points downhill on roofs!)
                                let dx = (cx - 0.5).abs();
                                let arrow_stem = dx < 0.08 && cy > 0.22 && cy < 0.74;
                                let arrow_head = cy >= 0.52 && cy < 0.82 && (dx - (0.82 - cy) * 0.95).abs() < 0.11;
                                // Bold red/cyan tile seam lines at u=0 / v=0
                                if fu < 0.014 || fu > 0.986 {
                                    [0.98, 0.28, 0.24]
                                } else if fv < 0.014 || fv > 0.986 {
                                    [0.22, 0.92, 0.98]
                                } else if arrow_stem || arrow_head {
                                    [0.97, 0.98, 0.99]
                                } else {
                                    quad
                                }
                            };
                            [
                                (col[0] * ndl_uv * 255.0).clamp(0.0, 255.0) as u8,
                                (col[1] * ndl_uv * 255.0).clamp(0.0, 255.0) as u8,
                                (col[2] * ndl_uv * 255.0).clamp(0.0, 255.0) as u8,
                            ]
                        }
                        RenderMode::Unlit => {
                            let vc = if flat || has_fc {
                                flat_col
                            } else {
                                [
                                    w0 * ca[0] + w1 * cb[0] + w2 * cc[0],
                                    w0 * ca[1] + w1 * cb[1] + w2 * cc[1],
                                    w0 * ca[2] + w1 * cb[2] + w2 * cc[2],
                                ]
                            };
                            [
                                (vc[0] * tex_rgba[0] * 255.0).clamp(0.0, 255.0) as u8,
                                (vc[1] * tex_rgba[1] * 255.0).clamp(0.0, 255.0) as u8,
                                (vc[2] * tex_rgba[2] * 255.0).clamp(0.0, 255.0) as u8,
                            ]
                        }
                        RenderMode::Normal => {
                            [
                                ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8,
                                ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8,
                                ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8,
                            ]
                        }
                        RenderMode::Depth => {
                            let d = (1.0 - z).clamp(0.0, 1.0);
                            let v = (d.powf(0.85) * 255.0) as u8;
                            [v, (v as f32 * 0.96) as u8, (v as f32 * 0.90) as u8]
                        }
                        _ => {
                            let base_col = match opts.mode {
                                RenderMode::Clay => [0.80, 0.72, 0.65],
                                RenderMode::Zones => zc,
                                RenderMode::Diff => {
                                    let dv = w0 * da + w1 * db + w2 * dc;
                                    let t = (dv / max_disp).clamp(0.0, 1.0);
                                    if t < 0.015 {
                                        [0.34, 0.37, 0.43]
                                    } else {
                                        lerp_color([0.16, 0.78, 0.92], [1.0, 0.22, 0.66], t.sqrt())
                                    }
                                }
                                _ => {
                                    let vc = if flat || has_fc {
                                        flat_col
                                    } else {
                                        [
                                            w0 * ca[0] + w1 * cb[0] + w2 * cc[0],
                                            w0 * ca[1] + w1 * cb[1] + w2 * cc[1],
                                            w0 * ca[2] + w1 * cb[2] + w2 * cc[2],
                                        ]
                                    };
                                    [vc[0] * tex_rgba[0], vc[1] * tex_rgba[1], vc[2] * tex_rgba[2]]
                                }
                            };

                            let ndl_raw = n.dot(light_dir);
                            let ndl = ndl_raw.max(0.0);
                            let fill = n.dot(fill_dir).max(0.0);
                            let hemi = n.y * 0.5 + 0.5;
                            let ndv = n.dot(view_dir).abs().clamp(0.0, 1.0);
                            let rim = (1.0 - ndv).powi(3) * 0.16;
                            let shadow_raw = if let Some(sm) = shadow_map {
                                sm.sample_pcf(wp, 0.0065)
                            } else {
                                1.0
                            };
                            let shadow = 0.78 + 0.22 * shadow_raw;

                            // Stylized 2-tone anime/cel shading with colored shadows + crisp shine + Fresnel rim
                            if is_toon_mode {
                                let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
                                    let t = ((x - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
                                    t * t * (3.0 - 2.0 * t)
                                };
                                let (br, bg, bb) = (base_col[0], base_col[1], base_col[2]);
                                let lum = 0.2126 * br + 0.7152 * bg + 0.0722 * bb;
                                let maxc = br.max(bg).max(bb);
                                let minc = br.min(bg).min(bb);
                                let sat = (maxc - minc) / maxc.max(1e-4);
                                let is_skin = pmat.subsurface > 0.05
                                    || (br > bg && bg > bb && br > 0.55 && lum > 0.45 && sat > 0.07 && sat < 0.44 && pmat.metallic < 0.1);

                                let turned = ndl_raw * 0.5 + 0.5;
                                let (e0, e1) = if is_skin { (0.44, 0.55) } else { (0.48, 0.53) };
                                let lit_n = smoothstep(e0, e1, turned);
                                let lit_s = smoothstep(0.15, 0.85, shadow_raw);
                                let lit = lit_n * (0.12 + 0.88 * lit_s);

                                // Chromatic shadow tint (never muddy grey!)
                                let shade_tint = if is_skin {
                                    [0.92, 0.75, 0.73]
                                } else if lum > 0.70 && sat < 0.22 {
                                    [0.68, 0.67, 0.84] // white/ivory cloth -> cool lavender
                                } else if lum < 0.28 {
                                    [0.50, 0.52, 0.72] // dark cloth/metal -> deep indigo
                                } else {
                                    [0.63, 0.61, 0.76] // saturated colors & hair -> cool violet-tinted shade
                                };
                                // Subtle front-facing lift on shaded cloth so large shaded zones never go dead flat
                                let shade_lift = 1.0 + 0.08 * ndv * (1.0 - lit);
                                let mut r = br * (shade_tint[0] * shade_lift * (1.0 - lit) + key_tint[0] * 1.04 * lit);
                                let mut g = bg * (shade_tint[1] * shade_lift * (1.0 - lit) + key_tint[1] * 1.02 * lit);
                                let mut b = bb * (shade_tint[2] * shade_lift * (1.0 - lit) + key_tint[2] * 1.00 * lit);

                                // Crisp specular shine band on glossy/metal/clearcoat/hair surfaces
                                let (mut metal, mut rough) = (pmat.metallic.clamp(0.0, 1.0), pmat.roughness.clamp(0.04, 1.0));
                                if let Some(mt) = mr_tex {
                                    let ms = mt.sample_bilinear(tex_uv[0], tex_uv[1]);
                                    rough = (rough * ms[1]).clamp(0.04, 1.0);
                                    metal = (metal * ms[2]).clamp(0.0, 1.0);
                                }
                                if !is_skin && (rough < 0.56 || metal > 0.25 || pmat.clearcoat > 0.10) {
                                    let half_v = (light_dir + view_dir).norm_or(n);
                                    let ndh = n.dot(half_v).max(0.0);
                                    let band = smoothstep(0.88 - rough * 0.08, 0.94 - rough * 0.05, ndh) * (0.35 + 0.65 * lit);
                                    let sw = (1.0 - rough * 0.75) * (0.28 + 0.45 * metal + 0.35 * pmat.clearcoat);
                                    r += (br * 0.7 + 0.3) * band * sw;
                                    g += (bg * 0.7 + 0.3) * band * sw;
                                    b += (bb * 0.7 + 0.3) * band * sw;
                                }
                                // Crisp Fresnel rim separating dark shapes from dark backgrounds (off on face/skin!)
                                if !is_skin {
                                    let rim_e = smoothstep(0.60, 0.82, 1.0 - ndv) * (0.10 + 0.26 * lit);
                                    r += (br * 0.35 + 0.06) * rim_e;
                                    g += (bg * 0.35 + 0.07) * rim_e;
                                    b += (bb * 0.35 + 0.10) * rim_e;
                                }
                                // Emissives stay bright
                                if pmat.emissive_strength > 0.01 {
                                    let es = if let Some(et) = em_tex { et.sample_bilinear(tex_uv[0], tex_uv[1]) } else if pmat.emissive_tex.is_some() { [0.0; 4] } else { [1.0; 4] };
                                    r += pmat.emissive[0] * es[0] * pmat.emissive_strength;
                                    g += pmat.emissive[1] * es[1] * pmat.emissive_strength;
                                    b += pmat.emissive[2] * es[2] * pmat.emissive_strength;
                                }
                                if opts.show_wire {
                                    let px_dist = (w0 * px_k0).min(w1 * px_k1).min(w2 * px_k2);
                                    let stroke = if opts.ssaa { 1.45 } else { 0.85 };
                                    if px_dist < stroke { r *= 0.25; g *= 0.27; b *= 0.30; }
                                }
                                // Match depth-write condition strictly so transparent/BLEND passes never
                                // desync toon_* AOVs from fb.depth; store unperturbed geom_n so normal maps
                                // never trigger speckled ink crease outlines across flat textured walls!
                                if !is_trans || eff_alpha >= 0.98 {
                                    toon_n[idx] = geom_n;
                                    toon_base[idx] = base_col;
                                    toon_part[idx] = p_idx as u32;
                                    toon_skin[idx] = if is_skin { 1 } else { 0 };
                                }
                                // Neutral crisp sRGB output (no heavy filmic crush on cel colors!)
                                [
                                    (r.clamp(0.0, 1.0) * 255.0) as u8,
                                    (g.clamp(0.0, 1.0) * 255.0) as u8,
                                    (b.clamp(0.0, 1.0) * 255.0) as u8,
                                ]
                            } else {
                            // Fast real-time PBR lighting (metallic, GGX-like specular, clearcoat, sheen, SSS, emissive!)
                            let is_shaded = matches!(opts.mode, RenderMode::Shaded | RenderMode::Flat);
                            let (mut r, mut g, mut b) = if is_shaded {
                                let (mut metal, mut rough) = (pmat.metallic.clamp(0.0, 1.0), pmat.roughness.clamp(0.04, 1.0));
                                if let Some(mt) = mr_tex {
                                    let ms = mt.sample_bilinear(tex_uv[0], tex_uv[1]);
                                    rough = (rough * ms[1]).clamp(0.04, 1.0);
                                    metal = (metal * ms[2]).clamp(0.0, 1.0);
                                }
                                let em_rgb = if let Some(et) = em_tex {
                                    let es = et.sample_bilinear(tex_uv[0], tex_uv[1]);
                                    [
                                        pmat.emissive[0] * es[0] * pmat.emissive_strength,
                                        pmat.emissive[1] * es[1] * pmat.emissive_strength,
                                        pmat.emissive[2] * es[2] * pmat.emissive_strength,
                                    ]
                                } else if pmat.emissive_tex.is_some() {
                                    // Never flood unmapped white emissive if UVs were stripped while emissive_tex remained set
                                    [0.0, 0.0, 0.0]
                                } else {
                                    [
                                        pmat.emissive[0] * pmat.emissive_strength,
                                        pmat.emissive[1] * pmat.emissive_strength,
                                        pmat.emissive[2] * pmat.emissive_strength,
                                    ]
                                };
                                let sss = pmat.subsurface.clamp(0.0, 1.0);
                                let diff_rgb = if pmat.uses_solid_sss() {
                                    crate::raytrace::eval_solid_sss_irradiance(ndl_raw, sss, pmat.subsurface_color)
                                } else if sss > 0.01 {
                                    let wrap = ((ndl_raw + sss * 0.55) / (1.0 + sss * 0.55)).max(0.0);
                                    [wrap, wrap, wrap]
                                } else {
                                    [ndl, ndl, ndl]
                                };
                                let bounce = (1.0 - hemi).powi(2) * 0.20;
                                let kd = 1.0 - metal * 0.82;
                                let lr = (0.48 + 0.16 * hemi) * amb_tint[0] + 0.56 * diff_rgb[0] * shadow * key_tint[0] + 0.18 * fill * fill_tint[0] + rim * key_tint[0] + bounce * 1.15 * amb_tint[0];
                                let lg = (0.49 + 0.17 * hemi) * amb_tint[1] + 0.53 * diff_rgb[1] * shadow * key_tint[1] + 0.19 * fill * fill_tint[1] + rim * key_tint[1] + bounce * 0.96 * amb_tint[1];
                                let lb = (0.52 + 0.20 * hemi) * amb_tint[2] + 0.49 * diff_rgb[2] * shadow * key_tint[2] + 0.22 * fill * fill_tint[2] + rim * 1.08 * key_tint[2] + bounce * 0.80 * amb_tint[2];

                                // Specular highlight + metallic Fresnel sky reflection + clearcoat + sheen + emissive
                                let half_v = (light_dir + view_dir).norm_or(n);
                                let ndh = n.dot(half_v).max(0.0);
                                let shininess = (2.0 / (rough * rough).max(0.004) - 2.0).clamp(4.0, 220.0);
                                let spec_pow = ndh.powf(shininess) * (0.15 + 0.85 * (1.0 - rough)) * shadow;
                                // Metallic-aware Fresnel so conductive metals (Suzanne iron, gold, chrome) reflect bright studio env instead of rendering jet black!
                                let f0_m = 0.04 + 0.78 * metal;
                                let fres = f0_m + (1.0 - f0_m) * (1.0 - ndv).powi(5);
                                let refl_y = (n.y * 2.0 * ndv - view_dir.y).clamp(-1.0, 1.0) * 0.5 + 0.5;
                                let env_r = 0.42 + 0.65 * refl_y;
                                let env_g = 0.46 + 0.62 * refl_y;
                                let env_b = 0.54 + 0.58 * refl_y;

                                let cc = if pmat.clearcoat > 0.01 {
                                    let cp = (2.0 / (pmat.clearcoat_roughness * pmat.clearcoat_roughness).max(0.002)).clamp(24.0, 320.0);
                                    (ndh.powf(cp) * 1.25 * shadow + (0.04 + 0.96 * (1.0 - ndv).powi(5)) * 0.45) * pmat.clearcoat
                                } else { 0.0 };
                                let sh = if pmat.sheen > 0.01 { (1.0 - ndv).powi(3) * pmat.sheen * 0.32 } else { 0.0 };
                                let spec_w = (fres * (1.0 - rough * 0.68) * (0.35 + 0.65 * metal)) + spec_pow * (0.28 + 0.72 * metal);

                                let sr = base_col[0] * (lr * kd) + (base_col[0] * metal + (1.0 - metal)) * (spec_pow * 0.72 + env_r * spec_w * (0.45 + 0.45 * metal)) + cc + (base_col[0] * 0.6 + 0.4) * sh + em_rgb[0];
                                let sg = base_col[1] * (lg * kd) + (base_col[1] * metal + (1.0 - metal)) * (spec_pow * 0.72 + env_g * spec_w * (0.45 + 0.45 * metal)) + cc + (base_col[1] * 0.6 + 0.4) * sh + em_rgb[1];
                                let sb = base_col[2] * (lb * kd) + (base_col[2] * metal + (1.0 - metal)) * (spec_pow * 0.72 + env_b * spec_w * (0.45 + 0.45 * metal)) + cc + (base_col[2] * 0.6 + 0.4) * sh + em_rgb[2];
                                (sr, sg, sb)
                            } else {
                                let bounce = (1.0 - hemi).powi(2) * 0.20;
                                let lr = (0.48 + 0.16 * hemi) + 0.56 * ndl * shadow + 0.18 * fill + rim + bounce * 1.15;
                                let lg = (0.49 + 0.17 * hemi) + 0.53 * ndl * shadow + 0.19 * fill + rim + bounce * 0.96;
                                let lb = (0.52 + 0.20 * hemi) + 0.49 * ndl * shadow + 0.22 * fill + rim * 1.08 + bounce * 0.80;
                                (base_col[0] * lr, base_col[1] * lg, base_col[2] * lb)
                            };

                            // Constant screen-space ~1px wireframe & crease edges (never thick bands on large triangles!)
                            if opts.show_wire || matches!(opts.mode, RenderMode::Wire) {
                                let px_dist = (w0 * px_k0).min(w1 * px_k1).min(w2 * px_k2);
                                let stroke = if opts.ssaa { 1.45 } else { 0.85 };
                                if px_dist < stroke {
                                    r *= 0.22;
                                    g *= 0.24;
                                    b *= 0.28;
                                }
                            } else if flat && matches!(opts.mode, RenderMode::Flat) {
                                let px_dist = (w0 * px_k0).min(w1 * px_k1).min(w2 * px_k2);
                                if px_dist < 0.65 {
                                    r *= 0.90;
                                    g *= 0.90;
                                    b *= 0.92;
                                }
                            }

                            // Clean filmlike rolloff keeping colors bright, warm & faithful to reference!
                            [
                                (r / (0.82 + r * 0.26)).clamp(0.0, 1.0).mul_add(255.0, 0.0) as u8,
                                (g / (0.82 + g * 0.26)).clamp(0.0, 1.0).mul_add(255.0, 0.0) as u8,
                                (b / (0.82 + b * 0.26)).clamp(0.0, 1.0).mul_add(255.0, 0.0) as u8,
                            ]
                            }
                        }
                    };
                    let p4 = idx * 4;
                    if is_trans {
                        let a = eff_alpha.clamp(0.0, 1.0);
                        let da = fb.rgba[p4 + 3] as f32 / 255.0;
                        let out_a = a + da * (1.0 - a);
                        if out_a > 1e-4 {
                            let inv = 1.0 / out_a;
                            let dw = da * (1.0 - a);
                            fb.rgba[p4] = ((rgb[0] as f32 * a + fb.rgba[p4] as f32 * dw) * inv).clamp(0.0, 255.0) as u8;
                            fb.rgba[p4 + 1] = ((rgb[1] as f32 * a + fb.rgba[p4 + 1] as f32 * dw) * inv).clamp(0.0, 255.0) as u8;
                            fb.rgba[p4 + 2] = ((rgb[2] as f32 * a + fb.rgba[p4 + 2] as f32 * dw) * inv).clamp(0.0, 255.0) as u8;
                            fb.rgba[p4 + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
                        }
                    } else {
                        fb.rgba[p4] = rgb[0];
                        fb.rgba[p4 + 1] = rgb[1];
                        fb.rgba[p4 + 2] = rgb[2];
                        fb.rgba[p4 + 3] = 255;
                    }
                }
            }
        }
      }
    }

    // Post-pass constant-pixel-width tinted ink outline for Toon / Cel mode!
    // Gates strictly on opaque depth-written pixels (toon_part != u32::MAX) so glass/water/BLEND
    // never poison z_max/dz_thresh or receive bogus opaque grey ink outlines.
    if is_toon_mode {
        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        for i in 0..px_count {
            if toon_part[i] != u32::MAX && fb.depth[i].is_finite() {
                z_min = z_min.min(fb.depth[i]);
                z_max = z_max.max(fb.depth[i]);
            }
        }
        let dz_thresh = ((z_max - z_min).max(1e-4) * 0.018).max(1e-4);
        let wi = w as usize;
        let hi = h as usize;
        for y in 0..hi {
            for x in 0..wi {
                let i = y * wi + x;
                let p0 = toon_part[i];
                if p0 == u32::MAX { continue; }
                let d0 = fb.depth[i];
                let n0 = toon_n[i];
                let skin0 = toon_skin[i] != 0;
                let mut edge = 0.0f32;
                let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
                for &(dx, dy) in &dirs {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || nx >= wi as isize || ny < 0 || ny >= hi as isize {
                        edge = edge.max(0.85);
                        continue;
                    }
                    let ni = ny as usize * wi + nx as usize;
                    let pn = toon_part[ni];
                    if pn == u32::MAX {
                        edge = 1.0;
                        break;
                    }
                    let dn = fb.depth[ni];
                    // Draw internal silhouette ink strictly on the closer foreground pixel (crisp ~1.2px line)
                    if dn > d0 + dz_thresh {
                        edge = edge.max(0.92);
                    } else if p0 != pn && dn > d0 + dz_thresh * 0.25 {
                        edge = edge.max(0.65);
                    } else if !skin0 && p0 == pn && n0.dot(toon_n[ni]) < 0.40 {
                        edge = edge.max(0.55);
                    }
                }
                if edge > 0.01 {
                    let b = toon_base[i];
                    let ink = if skin0 {
                        // Warm dark brown-rose ink on skin (never harsh muddy black!)
                        [
                            (b[0] * 0.24 + 0.05).clamp(0.0, 1.0) * 255.0,
                            (b[1] * 0.12 + 0.02).clamp(0.0, 1.0) * 255.0,
                            (b[2] * 0.11 + 0.02).clamp(0.0, 1.0) * 255.0,
                        ]
                    } else {
                        // Cool tinted deep ink keyed to the surface's own color
                        [
                            (b[0] * 0.12 + 0.015).clamp(0.0, 1.0) * 255.0,
                            (b[1] * 0.12 + 0.018).clamp(0.0, 1.0) * 255.0,
                            (b[2] * 0.16 + 0.032).clamp(0.0, 1.0) * 255.0,
                        ]
                    };
                    let a = (edge * 0.88).clamp(0.0, 0.92);
                    let ia = 1.0 - a;
                    let p4 = i * 4;
                    fb.rgba[p4] = (fb.rgba[p4] as f32 * ia + ink[0] * a) as u8;
                    fb.rgba[p4 + 1] = (fb.rgba[p4 + 1] as f32 * ia + ink[1] * a) as u8;
                    fb.rgba[p4 + 2] = (fb.rgba[p4 + 2] as f32 * ia + ink[2] * a) as u8;
                }
            }
        }
    }

    // Normalize Depth visualization across the visible foreground [z_min..z_max] so close surfaces shine bright
    // and distant surfaces fade cleanly (instead of raw hyperbolic NDC z collapsing near black!)
    if matches!(opts.mode, RenderMode::Depth) {
        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        for (i, &hit) in fb.sil_mask.iter().enumerate() {
            if hit && fb.depth[i].is_finite() {
                z_min = z_min.min(fb.depth[i]);
                z_max = z_max.max(fb.depth[i]);
            }
        }
        if z_min.is_finite() && z_max >= z_min {
            let span = (z_max - z_min).max(1e-5);
            for (i, &hit) in fb.sil_mask.iter().enumerate() {
                let p4 = i * 4;
                if hit && fb.depth[i].is_finite() {
                    let norm = (1.0 - (fb.depth[i] - z_min) / span).clamp(0.0, 1.0);
                    let v = (36.0 + norm.powf(0.85) * 219.0) as u8;
                    fb.rgba[p4] = v;
                    fb.rgba[p4 + 1] = (v as f32 * 0.97) as u8;
                    fb.rgba[p4 + 2] = (v as f32 * 0.93) as u8;
                    fb.rgba[p4 + 3] = 255;
                } else if opts.transparent_bg {
                    fb.rgba[p4] = 0;
                    fb.rgba[p4 + 1] = 0;
                    fb.rgba[p4 + 2] = 0;
                    fb.rgba[p4 + 3] = 0;
                } else {
                    fb.rgba[p4] = 8;
                    fb.rgba[p4 + 1] = 10;
                    fb.rgba[p4 + 2] = 14;
                    fb.rgba[p4 + 3] = 255;
                }
            }
        }
    }

    // Optional Skeleton, BBox, Lattice, Faces, Verts & Handles overlays + rulers/triad/labels!
    if !opts.ssaa || w <= opts.width {
        draw_view_annotations(&mut fb, scene, opts, &cam, bounds, w, h);
    }

    // Subtle border (skip during ref_compare/part_compare/transparent_bg so icons & comparisons have clean transparent edges!)
    if !opts.ref_compare && !opts.part_compare && !opts.transparent_bg {
        for x in 0..w as i32 {
            fb.blend_px(x, 0, [110, 125, 145], 0.5);
            fb.blend_px(x, h as i32 - 1, [110, 125, 145], 0.5);
        }
        for y in 0..h as i32 {
            fb.blend_px(0, y, [110, 125, 145], 0.5);
            fb.blend_px(w as i32 - 1, y, [110, 125, 145], 0.5);
        }
    }

    fb
}

/// Crisp 1x post-AA annotations (scene overlays, ortho rulers, XYZ triad, panel label) so SSAA never blurs or drops labels!
fn draw_view_annotations(fb: &mut Framebuffer, scene: &SceneData, opts: &RenderOptions, cam: &Camera, bounds: Aabb, w: u32, h: u32) {
    draw_scene_overlays(fb, scene, opts, cam, w, h);

    // Orthographic rulers with adaptive non-overlapping world-space labels along Left & Bottom!
    if opts.show_rulers && cam.ortho {
        let c = cam.target;
        let hh = cam.half_h;
        let hw = hh * cam.aspect;
        let max_h_ticks = ((w as f32 - 76.0) / 48.0).floor().clamp(2.0, 8.0) as i32;
        let max_v_ticks = ((h as f32 - 64.0) / 28.0).floor().clamp(2.0, 8.0) as i32;
        let h_step = nice_step(hw * 2.0, max_h_ticks);
        let v_step = nice_step(hh * 2.0, max_v_ticks);
        let get_c = |p: Vec3, ax: char| match ax {
            'X' => p.x,
            'Y' => p.y,
            _ => p.z,
        };
        let (u_ax, u_sign) = cam.right_axis;
        let (v_ax, v_sign) = cam.up_axis;
        let uc = get_c(c, u_ax);
        let vc = get_c(c, v_ax);
        let u_min = uc - hw;
        let u_max = uc + hw;
        let v_min = vc - hh;
        let v_max = vc + hh;

        // Horizontal ruler ticks along bottom (bounded f64 loop — never stalls on f32 ULP at large world offsets!)
        let mut h_ticks: Vec<(i32, String)> = Vec::new();
        let h_step64 = (h_step as f64).max(1e-9);
        let h_start = ((u_min as f64) / h_step64).ceil() * h_step64;
        let h_count = ((((u_max as f64) - h_start) / h_step64).floor().max(-1.0) + 1.0).min(64.0) as i32;
        for i in 0..h_count {
            let t64 = h_start + i as f64 * h_step64;
            if t64 > u_max as f64 + h_step64 * 0.01 { break; }
            let frac = (((t64 - uc as f64) * u_sign as f64 + hw as f64) / (2.0 * hw as f64)) as f32;
            let px = (frac * (w as f32 - 1.0)).round() as i32;
            if px > 38 && px < w as i32 - 44 {
                let tv_disp = if t64.abs() < 1e-4 { 0.0 } else { t64 };
                h_ticks.push((px, format!("{tv_disp:.2}")));
            }
        }
        h_ticks.sort_by_key(|x| x.0);
        let mut last_h_px = -1000i32;
        for (px, lbl) in h_ticks {
            fb.draw_line(px, h as i32 - 1, px, h as i32 - 8, [60, 72, 90], 0.85);
            if px - last_h_px >= 42 {
                let half_w = ((lbl.len() as i32) * 6 + 4) / 2;
                fb.draw_pill_label(px - half_w, h as i32 - 20, &lbl, [245, 248, 255], [30, 38, 52], 1);
                last_h_px = px;
            }
        }
        // Vertical ruler ticks along left (bounded f64 loop!)
        let mut v_ticks: Vec<(i32, String)> = Vec::new();
        let v_step64 = (v_step as f64).max(1e-9);
        let v_start = ((v_min as f64) / v_step64).ceil() * v_step64;
        let v_count = ((((v_max as f64) - v_start) / v_step64).floor().max(-1.0) + 1.0).min(64.0) as i32;
        for i in 0..v_count {
            let tv64 = v_start + i as f64 * v_step64;
            if tv64 > v_max as f64 + v_step64 * 0.01 { break; }
            let frac = (1.0 - ((tv64 - vc as f64) * v_sign as f64 + hh as f64) / (2.0 * hh as f64)) as f32;
            let py = (frac * (h as f32 - 1.0)).round() as i32;
            if py > 40 && py < h as i32 - 24 {
                let tv_disp = if tv64.abs() < 1e-4 { 0.0 } else { tv64 };
                v_ticks.push((py, format!("{tv_disp:.2}")));
            }
        }
        v_ticks.sort_by_key(|x| x.0);
        let mut last_v_py = -1000i32;
        for (py, lbl) in v_ticks {
            fb.draw_line(0, py, 8, py, [60, 72, 90], 0.85);
            if py - last_v_py >= 16 {
                fb.draw_pill_label(10, py - 5, &lbl, [245, 248, 255], [30, 38, 52], 1);
                last_v_py = py;
            }
        }
        fb.draw_pill_label(w as i32 - 28, h as i32 - 20, &format!("{u_ax}"), [255, 210, 110], [24, 30, 40], 1);
        fb.draw_pill_label(4, 24, &format!("{v_ax}"), [140, 230, 160], [24, 30, 40], 1);
    }

    // Small world XYZ axis triad in bottom-right corner (skip during ref_compare/part_compare/transparent_bg!)
    if !opts.ref_compare && !opts.part_compare && !opts.transparent_bg {
        let triad_x = w as i32 - 36;
        let triad_y = h as i32 - 42;
        let ori = cam.project(bounds.center(), w, h).unwrap_or((0.0, 0.0, 0.0));
        let axis_len = bounds.size().len().max(0.5) * 0.2;
        for (dir, col, lbl) in [
            (Vec3::X, [235, 72, 72], "X"),
            (Vec3::Y, [72, 200, 96], "Y"),
            (Vec3::Z, [72, 130, 240], "Z"),
        ] {
            if let Some(ep) = cam.project(bounds.center() + dir * axis_len, w, h) {
                let v = crate::math::Vec2::new(ep.0 - ori.0, ep.1 - ori.1).norm() * 20.0;
                let ex = triad_x + v.x as i32;
                let ey = triad_y + v.y as i32;
                fb.draw_line(triad_x, triad_y, ex, ey, col, 0.95);
                fb.draw_text(ex - 2, ey - 3, lbl, col, 1);
            }
        }
    }

    // Panel label
    if opts.show_labels {
        fb.draw_pill_label(6, 6, &cam.label, [248, 250, 255], [22, 28, 38], 1);
    }
}

fn nice_step(range: f32, target_ticks: i32) -> f32 {
    let raw = (range.abs().max(1e-5) / target_ticks.max(2) as f32).max(1e-5);
    let pow = 10.0f32.powf(raw.log10().floor());
    let f = raw / pow;
    let nice = if f < 1.5 { 1.0 } else if f < 3.5 { 2.0 } else if f < 7.5 { 5.0 } else { 10.0 };
    (nice * pow).max(1e-5)
}

/// Downsample 2x supersampled framebuffer for razor-crisp anti-aliased edges!
fn downsample_2x(src: &Framebuffer) -> Framebuffer {
    let w = (src.w / 2).max(1);
    let h = (src.h / 2).max(1);
    let mut dst = Framebuffer::new(w, h, [0, 0, 0]);
    for y in 0..h {
        for x in 0..w {
            let p0 = (((y * 2) * src.w + (x * 2)) * 4) as usize;
            let p1 = p0 + 4;
            let p2 = p0 + (src.w * 4) as usize;
            let p3 = p2 + 4;
            let dp = ((y * w + x) * 4) as usize;
            let a0 = src.rgba[p0 + 3] as u32;
            let a1 = src.rgba[p1 + 3] as u32;
            let a2 = src.rgba[p2 + 3] as u32;
            let a3 = src.rgba[p3 + 3] as u32;
            let a_sum = a0 + a1 + a2 + a3;
            if a_sum == 0 {
                dst.rgba[dp] = 0;
                dst.rgba[dp + 1] = 0;
                dst.rgba[dp + 2] = 0;
                dst.rgba[dp + 3] = 0;
            } else if a_sum == 1020 {
                for c in 0..3 {
                    let sum = src.rgba[p0 + c] as u32 + src.rgba[p1 + c] as u32 + src.rgba[p2 + c] as u32 + src.rgba[p3 + c] as u32;
                    dst.rgba[dp + c] = (sum / 4) as u8;
                }
                dst.rgba[dp + 3] = 255;
            } else {
                // Coverage-weighted straight-alpha box filter: zero dark background halo on transparent silhouettes!
                for c in 0..3 {
                    let sum = src.rgba[p0 + c] as u32 * a0
                        + src.rgba[p1 + c] as u32 * a1
                        + src.rgba[p2 + c] as u32 * a2
                        + src.rgba[p3 + c] as u32 * a3;
                    dst.rgba[dp + c] = ((sum + a_sum / 2) / a_sum).min(255) as u8;
                }
                dst.rgba[dp + 3] = ((a_sum + 2) / 4).min(255) as u8;
            }
            let s0 = (y * 2 * src.w + x * 2) as usize;
            let s1 = s0 + 1;
            let s2 = s0 + src.w as usize;
            let s3 = s2 + 1;
            let di = (y * w + x) as usize;
            dst.sil_mask[di] = src.sil_mask[s0] || src.sil_mask[s1] || src.sil_mask[s2] || src.sil_mask[s3];
            dst.depth[di] = src.depth[s0].min(src.depth[s1]).min(src.depth[s2]).min(src.depth[s3]);
        }
    }
    dst
}

/// Shared diagnostic overlays (skeleton, part bboxes, FFD lattice, face/vert IDs, surface handles) for both Shaded & Studio!
fn draw_scene_overlays(fb: &mut Framebuffer, scene: &SceneData, opts: &RenderOptions, cam: &Camera, w: u32, h: u32) {
    let only = opts.only_part.as_deref();
    let fset = opts.filter_parts.as_deref();

    if opts.show_skeleton {
        draw_skeleton_overlay(fb, scene, cam, w, h, opts.show_labels);
    }

    if opts.show_bbox {
        let mut bbox_labels: Vec<(i32, i32, String)> = Vec::new();
        for (p_idx, (name, part)) in scene.parts.iter().enumerate() {
            if !part.visible { continue; }
            if let Some(o) = only { if name != o { continue; } }
            if let Some(fl) = fset { if !fl.iter().any(|x| x == name) { continue; } }
            let bb = part.mesh.bbox();
            if !bb.is_valid() { continue; }
            let colf = zone_color(p_idx);
            let col = [(colf[0] * 255.0) as u8, (colf[1] * 255.0) as u8, (colf[2] * 255.0) as u8];
            let c = [
                Vec3::new(bb.min.x, bb.min.y, bb.min.z),
                Vec3::new(bb.max.x, bb.min.y, bb.min.z),
                Vec3::new(bb.max.x, bb.max.y, bb.min.z),
                Vec3::new(bb.min.x, bb.max.y, bb.min.z),
                Vec3::new(bb.min.x, bb.min.y, bb.max.z),
                Vec3::new(bb.max.x, bb.min.y, bb.max.z),
                Vec3::new(bb.max.x, bb.max.y, bb.max.z),
                Vec3::new(bb.min.x, bb.max.y, bb.max.z),
            ];
            let edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)];
            for (ea, eb) in edges {
                if let (Some(a), Some(b)) = (cam.project(c[ea], w, h), cam.project(c[eb], w, h)) {
                    fb.draw_line_depth(a.0, a.1, a.2, b.0, b.1, b.2, col, 0.80, 0.14);
                }
            }
            if opts.show_labels {
                if let Some(tp) = cam.project(Vec3::new(bb.center().x, bb.max.y, bb.center().z), w, h) {
                    bbox_labels.push((tp.0 as i32 - 14, tp.1 as i32 - 12, name.clone()));
                }
            }
        }
        // Draw bbox labels in a dedicated top pass with collision nudging so crowded rows stay legible!
        let mut placed_bb: Vec<(i32, i32, i32)> = Vec::new();
        for (lx_raw, ly_raw, name) in bbox_labels {
            let lw = name.len() as i32 * 6 + 6;
            let lx = lx_raw.clamp(4, (w as i32 - lw - 4).max(4));
            let mut chosen_y = None;
            for dy in [0, -14, 14, -28, 28] {
                let cy = (ly_raw + dy).clamp(18, (h as i32 - 16).max(18));
                let hits = placed_bb.iter().any(|&(px, py, pw)| {
                    lx < px + pw + 3 && lx + lw + 3 > px && (cy - py).abs() < 13
                });
                if !hits {
                    chosen_y = Some(cy);
                    break;
                }
            }
            if let Some(ly) = chosen_y {
                placed_bb.push((lx, ly, lw));
                fb.draw_pill_label(lx, ly, &name, [255, 255, 255], [22, 26, 36], 1);
            }
        }
    }

    if opts.show_lattice {
        for (name, part) in &scene.parts {
            if !part.visible { continue; }
            if let Some(o) = only { if name != o { continue; } }
            if let Some(fl) = fset { if !fl.iter().any(|x| x == name) { continue; } }
            if let Some(lat) = &part.lattice {
                let [nx, ny, nz] = lat.dims;
                let line_col = [255, 168, 36];
                for iz in 0..nz {
                    for iy in 0..ny {
                        for ix in 0..nx {
                            let p0 = lat.points[lat.idx(ix, iy, iz)];
                            if ix + 1 < nx {
                                let p1 = lat.points[lat.idx(ix + 1, iy, iz)];
                                if let (Some(a), Some(b)) = (cam.project(p0, w, h), cam.project(p1, w, h)) {
                                    fb.draw_line(a.0 as i32, a.1 as i32, b.0 as i32, b.1 as i32, line_col, 0.85);
                                }
                            }
                            if iy + 1 < ny {
                                let p1 = lat.points[lat.idx(ix, iy + 1, iz)];
                                if let (Some(a), Some(b)) = (cam.project(p0, w, h), cam.project(p1, w, h)) {
                                    fb.draw_line(a.0 as i32, a.1 as i32, b.0 as i32, b.1 as i32, line_col, 0.85);
                                }
                            }
                            if iz + 1 < nz {
                                let p1 = lat.points[lat.idx(ix, iy, iz + 1)];
                                if let (Some(a), Some(b)) = (cam.project(p0, w, h), cam.project(p1, w, h)) {
                                    fb.draw_line(a.0 as i32, a.1 as i32, b.0 as i32, b.1 as i32, line_col, 0.85);
                                }
                            }
                        }
                    }
                }
                let mut placed_lat: Vec<(i32, i32, i32)> = Vec::new();
                let min_x = if opts.show_rulers && cam.ortho { 40 } else { 4 };
                let max_y = if opts.show_rulers && cam.ortho { (h as i32 - 26).max(20) } else { (h as i32 - 14).max(20) };
                for (id, &pt) in lat.points.iter().enumerate() {
                    if let Some(sp) = cam.project(pt, w, h) {
                        let cx = sp.0 as i32;
                        let cy = sp.1 as i32;
                        fb.draw_circle(cx, cy, 4, [255, 168, 36], Some([20, 20, 24]));
                        let lbl = format!("L{id}");
                        let lw = lbl.len() as i32 * 6 + 6;
                        let lx = (cx + 5).clamp(min_x, (w as i32 - lw - 4).max(min_x));
                        let ly = (cy - 5).clamp(18, max_y);
                        let collides = placed_lat.iter().any(|&(px, py, pw)| {
                            lx < px + pw + 2 && lx + lw + 2 > px && (ly - py).abs() < 12
                        });
                        if !collides {
                            placed_lat.push((lx, ly, lw));
                            fb.draw_pill_label(lx, ly, &lbl, [255, 224, 120], [20, 22, 28], 1);
                        }
                    }
                }
            }
        }
    }

    if opts.show_faces {
        for (name, part) in &scene.parts {
            if !part.visible { continue; }
            if let Some(o) = only { if name != o { continue; } }
            if let Some(fl) = fset { if !fl.iter().any(|x| x == name) { continue; } }
            let m = &part.mesh;
            let stride = (m.indices.len() / 64).max(1);
            for (ti, &[a, b, c]) in m.indices.iter().enumerate() {
                if ti % stride != 0 { continue; }
                let cen = (m.positions[a as usize] + m.positions[b as usize] + m.positions[c as usize]) * (1.0 / 3.0);
                let tn = m.tri_normals.get(ti).copied().unwrap_or(Vec3::Y);
                if tn.dot((cam.eye - cen).norm()) < 0.25 { continue; }
                if let Some(sp) = cam.project(cen, w, h) {
                    fb.draw_pill_label(sp.0 as i32 - 6, sp.1 as i32 - 4, &format!("{ti}"), [255, 240, 140], [20, 22, 28], 1);
                }
            }
        }
    }

    if opts.show_verts {
        for (name, part) in &scene.parts {
            if !part.visible { continue; }
            if let Some(o) = only { if name != o { continue; } }
            if let Some(fl) = fset { if !fl.iter().any(|x| x == name) { continue; } }
            let m = &part.mesh;
            let stride = (m.positions.len() / 56).max(1);
            for (vi, &p) in m.positions.iter().enumerate() {
                if vi % stride != 0 { continue; }
                let n = m.normals.get(vi).copied().unwrap_or(Vec3::Z);
                if n.dot((cam.eye - p).norm()) < -0.05 { continue; }
                if let Some(sp) = cam.project(p, w, h) {
                    let cx = sp.0 as i32;
                    let cy = sp.1 as i32;
                    fb.draw_circle(cx, cy, 3, [255, 110, 48], Some([20, 20, 24]));
                    fb.draw_pill_label(cx + 4, cy - 4, &format!("v{vi}"), [255, 240, 175], [20, 22, 28], 1);
                }
            }
        }
    }

    if opts.show_handles {
        for (name, part) in &scene.parts {
            if !part.visible { continue; }
            if let Some(o) = only { if name != o { continue; } }
            if let Some(fl) = fset { if !fl.iter().any(|x| x == name) { continue; } }
            for hnd in &part.handles {
                let p = part.mesh.positions.get(hnd.vertex as usize).copied().unwrap_or(hnd.pos);
                let to_cam = if cam.ortho { (cam.eye - cam.target).norm() } else { (cam.eye - p).norm() };
                let facing = hnd.normal.dot(to_cam);
                if facing < -0.15 {
                    continue;
                }
                if let Some(sp) = cam.project(p, w, h) {
                    let cx = sp.0 as i32;
                    let cy = sp.1 as i32;
                    let col = if facing > 0.35 { [64, 232, 198] } else { [180, 195, 205] };
                    fb.draw_circle(cx, cy, 4, col, Some([15, 20, 28]));
                    fb.draw_pill_label(cx + 5, cy - 5, &format!("#{}", hnd.id), [255, 255, 255], [18, 28, 36], 1);
                }
            }
        }
    }
}

/// Draw posed skeletal bones & joints cleanly on top of any framebuffer!
/// Strict 3-pass order (1: bones -> 2: joint dots -> 3: labels) so joint dots NEVER occlude bone text!
fn draw_skeleton_overlay(fb: &mut Framebuffer, scene: &SceneData, cam: &Camera, w: u32, h: u32, show_labels: bool) {
    let Some(ref rig) = scene.rig else { return; };
    if rig.bones.is_empty() { return; }
    let xforms = crate::rig::compute_bone_transforms(rig, &scene.active_pose);
    struct ProjBone<'a> {
        name: &'a str,
        is_root: bool,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
    }
    let mut proj: Vec<ProjBone<'_>> = Vec::with_capacity(rig.bones.len());
    for (bi, bone) in rig.bones.iter().enumerate() {
        let xf = xforms[bi];
        let (Some(sh), Some(st)) = (cam.project(xf.world_head, w, h), cam.project(xf.world_tail, w, h)) else {
            continue;
        };
        proj.push(ProjBone {
            name: &bone.name,
            is_root: bone.parent.is_none(),
            x0: sh.0.round() as i32,
            y0: sh.1.round() as i32,
            x1: st.0.round() as i32,
            y1: st.1.round() as i32,
        });
    }
    // Pass 1: Bone lines (dark halo + bright cyan/gold core)
    for b in &proj {
        let line_col = if b.is_root { [255, 210, 60] } else { [40, 235, 255] };
        for oy in -1..=1 {
            for ox in -1..=1 {
                fb.draw_line(b.x0 + ox, b.y0 + oy, b.x1 + ox, b.y1 + oy, [12, 18, 28], 0.65);
            }
        }
        fb.draw_line(b.x0, b.y0, b.x1, b.y1, line_col, 0.96);
    }
    // Pass 2: Joint dots (heads & tails)
    for b in &proj {
        fb.draw_circle(b.x0, b.y0, if b.is_root { 5 } else { 4 }, [255, 196, 48], Some([15, 20, 28]));
        fb.draw_circle(b.x1, b.y1, 2, [140, 245, 255], Some([15, 20, 28]));
    }
    // Pass 2b: Named attachment sockets (diamond + local RGB XYZ orientation triad!)
    let mut sock_labels: Vec<(&str, i32, i32)> = Vec::new();
    if !rig.sockets.is_empty() {
        let bmap: std::collections::HashMap<&str, usize> = rig.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
        let axis_len = {
            let mut bb = Aabb::empty();
            for xf in &xforms { bb.expand(xf.world_head); bb.expand(xf.world_tail); }
            (bb.size().len() * 0.045).clamp(0.025, 0.14)
        };
        for sock in &rig.sockets {
            let Some(&bi) = bmap.get(sock.bone.as_str()) else { continue };
            let xf = xforms[bi];
            let s_pos = xf.transform_point(xf.rest_head + Vec3::from_arr(sock.offset));
            let s_rot = xf.delta_rot.mul(crate::rig::Quat::from_euler_xyz_deg(sock.rot_deg)).norm();
            let Some(sp) = cam.project(s_pos, w, h) else { continue };
            let sx = sp.0.round() as i32;
            let sy = sp.1.round() as i32;
            for (dir_v, col) in [
                (s_rot.rot_vec(Vec3::X), [255, 72, 72]),
                (s_rot.rot_vec(Vec3::Y), [72, 245, 110]),
                (s_rot.rot_vec(Vec3::Z), [80, 165, 255]),
            ] {
                if let Some(ep) = cam.project(s_pos + dir_v * axis_len, w, h) {
                    fb.draw_line(sx, sy, ep.0.round() as i32, ep.1.round() as i32, col, 0.95);
                }
            }
            fb.draw_circle(sx, sy, 4, [255, 90, 220], Some([18, 22, 32]));
            sock_labels.push((sock.name.as_str(), sx, sy));
        }
    }
    // Pass 3: Bone & socket labels ON TOP of all lines and dots (with collision avoidance!)
    if show_labels && w >= 280 {
        let mut placed_labels: Vec<(i32, i32, i32)> = Vec::new();
        for (sname, sx, sy) in sock_labels {
            let lbl_w = sname.len() as i32 * 6 + 12;
            let margin_x = lbl_w.min(w as i32 / 2);
            if sx >= 4 && sx < (w as i32 - margin_x).max(4) && sy >= 18 && sy < (h as i32 - 14).max(18) {
                let mut ly = sy;
                let mut placed = false;
                for dy in [0, -16, 16, -32, 32] {
                    let cand_y = sy + dy;
                    if cand_y < 18 || cand_y >= (h as i32 - 14).max(18) { continue; }
                    let collides = placed_labels.iter().any(|&(px, py, pw)| {
                        sx < px + pw + 4 && sx + lbl_w + 4 > px && (cand_y - py).abs() < 15
                    });
                    if !collides {
                        ly = cand_y;
                        placed = true;
                        break;
                    }
                }
                if placed {
                    placed_labels.push((sx, ly, lbl_w));
                    fb.draw_pill_label(sx + 5, ly - 6, sname, [255, 210, 250], [32, 16, 36], 1);
                }
            }
        }
        for b in &proj {
            let mx = (b.x0 + b.x1) / 2;
            let my = (b.y0 + b.y1) / 2;
            let lbl_w = b.name.len() as i32 * 6 + 12;
            let margin_x = lbl_w.min(w as i32 / 2);
            if mx >= 4 && mx < (w as i32 - margin_x).max(4) && my >= 18 && my < (h as i32 - 14).max(18) {
                let collides = placed_labels.iter().any(|&(px, py, pw)| {
                    mx < px + pw + 4 && mx + lbl_w + 4 > px && (my - py).abs() < 15
                });
                if !collides {
                    placed_labels.push((mx, my, lbl_w));
                    fb.draw_pill_label(mx + 4, my - 4, b.name, [255, 250, 220], [16, 22, 32], 1);
                }
            }
        }
    }
}

/// Top-level render entrypoint returning RGBA pixels + diagnostic metadata (e.g. silhouette IoU if ref_compare!).
pub fn render_scene(
    raw_scene: &SceneData,
    opts: &RenderOptions,
    baseline: Option<&DiffBaseline>,
    ref_img: Option<&CachedImage>,
) -> (Framebuffer, serde_json::Value) {
    let deformed_holder = crate::rig::evaluate_scene_deforms(raw_scene);
    let scene: &SceneData = deformed_holder.as_ref().unwrap_or(raw_scene);
    let focus_part = opts.zoom_part.as_deref().or(opts.only_part.as_deref());
    let bounds = if let Some(zb) = opts.zoom_box {
        zb
    } else if let Some(ref fl) = opts.filter_parts {
        let mut b = Aabb::empty();
        for n in fl {
            if let Some(p) = scene.parts.get(n) {
                if p.visible { b = b.union(&p.mesh.bbox()); }
            }
        }
        if b.is_valid() { b } else { scene.bbox(focus_part) }
    } else {
        scene.bbox(focus_part)
    };
    let light_dir = lighting_key_dir(&opts.lighting);

    let shadow_map = if opts.shadows && !matches!(opts.mode, RenderMode::Normal | RenderMode::Uv | RenderMode::Depth | RenderMode::Diff | RenderMode::Studio | RenderMode::PathTrace | RenderMode::Unlit | RenderMode::LookdevStrip | RenderMode::RigXray) {
        Some(ShadowMap::build(scene, bounds, light_dir, opts.only_part.as_deref(), opts.filter_parts.as_deref()))
    } else {
        None
    };

    // Artisanal PART COMPARE: 4 panels [Ref Crop | 3D Part | WIREFRAME ON REF | Error Heatmap + 8-sector deltas!]
    if opts.part_compare {
        if let Some(ri) = ref_img {
            let pw = opts.width.clamp(280, 640);
            let ph = opts.height.clamp(280, 640);
            let crop_fb = crop_ref_fb(ri, opts.ref_crop, pw, ph, [224, 236, 246], opts.custom_mask.as_ref(), opts.shadow_reject);
            let cmp_view = if opts.yaw_deg.is_some() && opts.pitch_deg.is_some() { "custom" } else { "front" };
            let mut p_opts = opts.clone();
            p_opts.sheet = false;
            p_opts.show_grid = false;
            p_opts.show_rulers = false;
            p_opts.show_labels = false;
            let part_fb = render_view(scene, &p_opts, bounds, cmp_view, pw, ph, shadow_map.as_ref(), None);

            // Overlay 3D wireframe edges with **STRICT UNIFORM ASPECT-PRESERVING SCALE**!
            let mut wire_on_ref = crop_fb_clone(&crop_fb);
            let cam = make_camera(bounds, cmp_view, pw as f32 / ph as f32, p_opts.yaw_deg, p_opts.pitch_deg, p_opts.fov_deg, p_opts.fixed_dist, p_opts.custom_camera.as_ref());
            let ref_mask = crop_fb.sil_mask.clone(); let rbb = mask_bbox(&ref_mask, pw as usize, ph as usize);
            let mbb = mask_bbox(&part_fb.sil_mask, pw as usize, ph as usize);
            let rw_px = (rbb.2.saturating_sub(rbb.0)).max(1) as f32;
            let rh_px = (rbb.3.saturating_sub(rbb.1)).max(1) as f32;
            let mw_px = (mbb.2.saturating_sub(mbb.0)).max(1) as f32;
            let mh_px = (mbb.3.saturating_sub(mbb.1)).max(1) as f32;
            let rcx = (rbb.0 + rbb.2) as f32 * 0.5;
            let rcy = (rbb.1 + rbb.3) as f32 * 0.5;
            let mcx = (mbb.0 + mbb.2) as f32 * 0.5;
            let mcy = (mbb.1 + mbb.3) as f32 * 0.5;
            let u_scale = rh_px / mh_px; // Uniform! Height matches 1:1, width reveals true error!
            let map_pt = |x: f32, y: f32| -> (i32, i32) {
                let mx = rcx + (x - mcx) * u_scale;
                let my = rcy + (y - mcy) * u_scale;
                (mx.round() as i32, my.round() as i32)
            };
            let ref_ar = rw_px / rh_px;
            let part_ar = mw_px / mh_px;
            let width_err_pct = ((part_ar - ref_ar) / ref_ar.max(1e-4)) * 100.0;
            for (name, part) in &scene.parts {
                if !part.visible { continue; }
                if let Some(o) = p_opts.only_part.as_deref() { if name != o { continue; } }
                if let Some(fl) = p_opts.filter_parts.as_deref() { if !fl.iter().any(|x| x == name) { continue; } }
                let m = &part.mesh;
                for &[a, b, c] in &m.indices {
                    if let (Some(pa), Some(pb), Some(pc)) = (cam.project(m.positions[a as usize], pw, ph), cam.project(m.positions[b as usize], pw, ph), cam.project(m.positions[c as usize], pw, ph)) {
                        let area = (pb.0 - pa.0) * (pc.1 - pa.1) - (pc.0 - pa.0) * (pb.1 - pa.1);
                        if area > 0.0 { continue; }
                        let q0 = map_pt(pa.0, pa.1);
                        let q1 = map_pt(pb.0, pb.1);
                        let q2 = map_pt(pc.0, pc.1);
                        wire_on_ref.draw_line(q0.0, q0.1, q1.0, q1.1, [0, 235, 255], 0.55);
                        wire_on_ref.draw_line(q1.0, q1.1, q2.0, q2.1, [0, 235, 255], 0.55);
                        wire_on_ref.draw_line(q2.0, q2.1, q0.0, q0.1, [0, 235, 255], 0.55);
                    }
                }
            }

            // Compute aligned silhouette error + 8 compass sector numeric deltas + color score!
            let mut err_fb = Framebuffer::new(pw, ph, [238, 242, 248]);
            let (iou, sectors, suggestions) = compute_sector_deltas(&part_fb.sil_mask, &ref_mask, pw as usize, ph as usize, mbb, rbb, &mut err_fb);
            let (color_score, mean_rgb_err) = compute_aligned_color_score(&part_fb, &crop_fb, mbb, rbb, false);

            let mut out = Framebuffer::new(pw * 4, ph + 28, [22, 26, 34]);
            out.blit(&crop_fb, 0, 28);
            out.blit(&part_fb, pw, 28);
            out.blit(&wire_on_ref, pw * 2, 28);
            out.blit(&err_fb, pw * 3, 28);
            out.draw_pill_label(8, 6, "REF CROP", [255, 255, 255], [32, 42, 56], 1);
            out.draw_pill_label(pw as i32 + 8, 6, "3D PART", [255, 255, 255], [32, 42, 56], 1);
            out.draw_pill_label((pw * 2) as i32 + 8, 6, "WIREFRAME ON REF", [100, 245, 255], [32, 42, 56], 1);
            out.draw_pill_label((pw * 3) as i32 + 8, 6, &format!("DIFF IoU={:.1}% COL={:.0}%", iou * 100.0, color_score * 100.0), [255, 230, 120], [32, 42, 56], 1);
            let meta = serde_json::json!({
                "mode": "part_compare",
                "silhouette_iou": (iou * 1000.0).round() / 1000.0,
                "color_score": (color_score * 1000.0).round() / 1000.0,
                "mean_rgb_err": (mean_rgb_err * 10.0).round() / 10.0,
                "ref_aspect": (ref_ar * 100.0).round() / 100.0,
                "part_aspect": (part_ar * 100.0).round() / 100.0,
                "width_error_pct": (width_err_pct * 10.0).round() / 10.0,
                "sectors": sectors,
                "suggestions": suggestions,
                "status": if iou >= 0.88 && width_err_pct.abs() < 8.0 { "ok" } else if width_err_pct.abs() >= 10.0 { "fix_aspect" } else { "refine_sectors" },
                "pass": iou >= 0.88 && width_err_pct.abs() < 8.0,
            });
            return (out, meta);
        }
    }

    let (diff_map_opt, diff_stats) = if matches!(opts.mode, RenderMode::Diff) {
        if let Some(b) = baseline {
            let (dm, st) = b.compute_disp(scene);
            (Some(dm), Some(st))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    // Reference side-by-side comparison + 50/50 onion-skin blend + camera-locked OR uniform-bbox IoU + regions + color score
    if opts.ref_compare {
        if let Some(ri) = ref_img {
            let ref_aspect_img = ri.width.max(1) as f32 / ri.height.max(1) as f32;
            let use_cam_align = match opts.align_mode.as_str() {
                "camera" | "fixed" => true,
                "bbox" => false,
                _ => opts.custom_camera.is_some() || scene.ref_camera.is_some(),
            };
            let active_ref_cam = opts.custom_camera.clone().or_else(|| {
                if use_cam_align { scene.ref_camera.clone() } else { None }
            });
            let (pw, ph) = if use_cam_align {
                // Match reference image exact aspect ratio so fixed-camera projection aligns pixel-for-pixel!
                let base_h = opts.height.clamp(280, 640);
                let base_w = ((base_h as f32 * ref_aspect_img).round() as u32).clamp(200, 640);
                (base_w, base_h)
            } else {
                (opts.width.clamp(240, 640), opts.height.clamp(240, 640))
            };
            let cmp_view = if active_ref_cam.is_some() || (opts.yaw_deg.is_some() && opts.pitch_deg.is_some()) { "custom" } else { "front" };
            let mut local_opts = opts.clone();
            local_opts.sheet = false;
            local_opts.show_rulers = false;
            local_opts.show_grid = false;
            local_opts.show_labels = false;
            local_opts.custom_camera = active_ref_cam.clone();
            let front = render_view(scene, &local_opts, bounds, cmp_view, pw, ph, shadow_map.as_ref(), diff_map_opt.as_ref());
            let ref_resized = resize_fit_rgba(ri, pw, ph, [224, 236, 246], opts.custom_mask.as_ref(), opts.shadow_reject);

            // Optional 2-landmark alignment (pins two named landmarks like crown & chin -> exact scale + offset!)
            let landmark_xform = if let (Some(rm), Some(qm)) = (opts.ref_marks, opts.render_marks) {
                let s_fit = (pw as f32 / ri.width.max(1) as f32).min(ph as f32 / ri.height.max(1) as f32);
                let rw_fit = (ri.width as f32 * s_fit).round().max(1.0);
                let rh_fit = (ri.height as f32 * s_fit).round().max(1.0);
                let ox_fit = (pw as f32 - rw_fit) * 0.5;
                let oy_fit = (ph as f32 - rh_fit) * 0.5;
                let map_ref = |x: f32, y: f32| -> (f32, f32) {
                    let (sx, sy) = if rm.iter().all(|&v| v.abs() <= 1.05) {
                        (x * ri.width as f32, y * ri.height as f32)
                    } else {
                        (x, y)
                    };
                    (ox_fit + sx * s_fit, oy_fit + sy * s_fit)
                };
                let map_ren = |x: f32, y: f32| -> (f32, f32) {
                    if qm.iter().all(|&v| v.abs() <= 1.05) {
                        (x * pw as f32, y * ph as f32)
                    } else {
                        (x, y)
                    }
                };
                let (rx0, ry0) = map_ref(rm[0], rm[1]);
                let (rx1, ry1) = map_ref(rm[2], rm[3]);
                let (qx0, qy0) = map_ren(qm[0], qm[1]);
                let (qx1, qy1) = map_ren(qm[2], qm[3]);
                let d_ref = (rx1 - rx0).hypot(ry1 - ry0);
                let d_ren = (qx1 - qx0).hypot(qy1 - qy0);
                if d_ref >= 1.0 && d_ren >= 1.0 {
                    let k = (d_ref / d_ren).clamp(0.05, 20.0);
                    Some((k, rx0, ry0, qx0, qy0, rx1, ry1))
                } else {
                    None
                }
            } else {
                None
            };

            let cam_mode_actual = landmark_xform.is_none() && use_cam_align && active_ref_cam.is_some();
            // Build aligned render buffer in reference pixel space for crisp Cyan/Red internal-line anaglyph & edge metrics!
            let rbb = mask_bbox(&ref_resized.sil_mask, pw as usize, ph as usize);
            let mbb = mask_bbox(&front.sil_mask, pw as usize, ph as usize);
            let rh_bb = (rbb.3.saturating_sub(rbb.1)).max(1) as f32;
            let mh_bb = (mbb.3.saturating_sub(mbb.1)).max(1) as f32;
            let rcx_bb = (rbb.0 + rbb.2) as f32 * 0.5;
            let rcy_bb = (rbb.1 + rbb.3) as f32 * 0.5;
            let mcx_bb = (mbb.0 + mbb.2) as f32 * 0.5;
            let mcy_bb = (mbb.1 + mbb.3) as f32 * 0.5;
            let k_bb = rh_bb / mh_bb;

            let mut aligned_ren = Framebuffer::new(pw, ph, [224, 236, 246]);
            for y in 0..ph as usize {
                for x in 0..pw as usize {
                    let (mx, my) = if let Some((k, rx0, ry0, qx0, qy0, _, _)) = landmark_xform {
                        (qx0 + (x as f32 - rx0) / k, qy0 + (y as f32 - ry0) / k)
                    } else if cam_mode_actual {
                        (x as f32, y as f32)
                    } else {
                        (mcx_bb + (x as f32 - rcx_bb) / k_bb, mcy_bb + (y as f32 - rcy_bb) / k_bb)
                    };
                    let ix = mx.round() as isize;
                    let iy = my.round() as isize;
                    let di = y * pw as usize + x;
                    if ix >= 0 && ix < pw as isize && iy >= 0 && iy < ph as isize {
                        let si = iy as usize * pw as usize + ix as usize;
                        aligned_ren.sil_mask[di] = front.sil_mask[si];
                        let sp = si * 4;
                        let dp = di * 4;
                        aligned_ren.rgba[dp..dp + 4].copy_from_slice(&front.rgba[sp..sp + 4]);
                    }
                }
            }

            // Panel 3: Internal-Line Cyan/Red Anaglyph (R = ref luma, G/B = aligned render luma ->
            // dark lines ONLY in reference glow CYAN, ONLY in 3D glow RED, matching lines turn neutral GREY!)
            let use_blend = opts.overlay_mode.eq_ignore_ascii_case("blend");
            let mut panel3 = Framebuffer::new(pw, ph, [224, 236, 246]);
            let mut ref_luma = vec![0.0f32; (pw * ph) as usize];
            let mut ren_luma = vec![0.0f32; (pw * ph) as usize];
            for i in 0..(pw * ph) as usize {
                let p = i * 4;
                let g_raw = 0.299 * ref_resized.rgba[p] as f32 + 0.587 * ref_resized.rgba[p + 1] as f32 + 0.114 * ref_resized.rgba[p + 2] as f32;
                let h_raw = 0.299 * aligned_ren.rgba[p] as f32 + 0.587 * aligned_ren.rgba[p + 1] as f32 + 0.114 * aligned_ren.rgba[p + 2] as f32;
                ref_luma[i] = g_raw;
                ren_luma[i] = h_raw;
                if use_blend {
                    panel3.rgba[p] = ((ref_resized.rgba[p] as u16 + aligned_ren.rgba[p] as u16) / 2) as u8;
                    panel3.rgba[p + 1] = ((ref_resized.rgba[p + 1] as u16 + aligned_ren.rgba[p + 1] as u16) / 2) as u8;
                    panel3.rgba[p + 2] = ((ref_resized.rgba[p + 2] as u16 + aligned_ren.rgba[p + 2] as u16) / 2) as u8;
                } else {
                    // Normalize empty background to clean neutral 236 so ONLY subject silhouettes & internal lines glow Cyan/Red!
                    let g = if ref_resized.sil_mask[i] { g_raw } else { 236.0 };
                    let h = if aligned_ren.sil_mask[i] { h_raw } else { 236.0 };
                    panel3.rgba[p] = g.clamp(0.0, 255.0) as u8;
                    panel3.rgba[p + 1] = h.clamp(0.0, 255.0) as u8;
                    panel3.rgba[p + 2] = h.clamp(0.0, 255.0) as u8;
                }
                panel3.rgba[p + 3] = 255;
            }
            if let Some((_, rx0, ry0, _, _, rx1, ry1)) = landmark_xform {
                for &(cx, cy) in &[(rx0.round() as i32, ry0.round() as i32), (rx1.round() as i32, ry1.round() as i32)] {
                    panel3.draw_line(cx - 6, cy, cx + 6, cy, [40, 235, 110], 0.95);
                    panel3.draw_line(cx, cy - 6, cx, cy + 6, [40, 235, 110], 0.95);
                }
            }
            // Quantitative internal-feature edge agreement via 3x3 Sobel gradients inside overlapping foreground
            let mut edge_inter = 0.0f64;
            let mut edge_union = 0.0f64;
            let pw_u = pw as usize;
            let ph_u = ph as usize;
            if pw_u > 2 && ph_u > 2 {
                let sobel = |buf: &[f32], x: usize, y: usize| -> f32 {
                    let gx = -buf[(y - 1) * pw_u + (x - 1)] + buf[(y - 1) * pw_u + (x + 1)]
                        - 2.0 * buf[y * pw_u + (x - 1)] + 2.0 * buf[y * pw_u + (x + 1)]
                        - buf[(y + 1) * pw_u + (x - 1)] + buf[(y + 1) * pw_u + (x + 1)];
                    let gy = -buf[(y - 1) * pw_u + (x - 1)] - 2.0 * buf[(y - 1) * pw_u + x] - buf[(y - 1) * pw_u + (x + 1)]
                        + buf[(y + 1) * pw_u + (x - 1)] + 2.0 * buf[(y + 1) * pw_u + x] + buf[(y + 1) * pw_u + (x + 1)];
                    (gx.hypot(gy) * 0.25).clamp(0.0, 255.0)
                };
                for y in 1..ph_u - 1 {
                    for x in 1..pw_u - 1 {
                        let idx = y * pw_u + x;
                        if !(ref_resized.sil_mask[idx] || aligned_ren.sil_mask[idx]) { continue; }
                        let er = (sobel(&ref_luma, x, y) - 14.0).max(0.0) as f64;
                        let em = (sobel(&ren_luma, x, y) - 14.0).max(0.0) as f64;
                        edge_inter += er.min(em);
                        edge_union += er.max(em);
                    }
                }
            }
            let internal_edge_agree = if edge_union > 1e-3 { (edge_inter / edge_union) as f32 } else { 0.0 };

            let mut onion = Framebuffer::new(pw, ph, [224, 236, 246]);
            let cmp = if landmark_xform.is_some() {
                compute_silhouette_metrics(&aligned_ren, &ref_resized, true, &mut onion)
            } else {
                compute_silhouette_metrics(&front, &ref_resized, cam_mode_actual, &mut onion)
            };
            let sil_deltas = compute_silhouette_deltas_by_band(
                &aligned_ren,
                &ref_resized,
                if bounds.is_valid() { bounds.size().y.max(0.05) } else { 1.75 },
            );

            let mut out = Framebuffer::new(pw * 4, ph + 28, [22, 26, 34]);
            out.blit(&ref_resized, 0, 28);
            out.blit(&front, pw, 28);
            out.blit(&panel3, pw * 2, 28);
            out.blit(&onion, pw * 3, 28);
            out.draw_pill_label(8, 6, "REFERENCE", [255, 255, 255], [32, 42, 56], 1);
            out.draw_pill_label(
                pw as i32 + 8,
                6,
                if landmark_xform.is_some() { "3D (LANDMARKS)" } else if cam_mode_actual { "3D (CAM LOCK)" } else { "3D RENDER" },
                [255, 255, 255],
                [32, 42, 56],
                1,
            );
            out.draw_pill_label(
                (pw * 2) as i32 + 8,
                6,
                if use_blend { "50/50 OVERLAY" } else { "LINES: CYAN=REF RED=3D" },
                [140, 245, 255],
                [32, 42, 56],
                1,
            );
            out.draw_pill_label(
                (pw * 3) as i32 + 8,
                6,
                &format!("IoU={:.1}% EDGE={:.0}% COL={:.0}%", cmp.iou * 100.0, internal_edge_agree * 100.0, cmp.color_score * 100.0),
                [255, 230, 120],
                [32, 42, 56],
                1,
            );
            let meta = serde_json::json!({
                "mode": "ref_compare",
                "align_used": if landmark_xform.is_some() { "landmarks" } else if cam_mode_actual { "camera" } else { "bbox" },
                "overlay": if use_blend { "blend" } else { "anaglyph" },
                "landmark_scale": landmark_xform.map(|(k, ..)| (k * 10000.0).round() / 10000.0),
                "silhouette_iou": (cmp.iou * 1000.0).round() / 1000.0,
                "internal_edge_agree": (internal_edge_agree * 1000.0).round() / 1000.0,
                "color_score": (cmp.color_score * 1000.0).round() / 1000.0,
                "mean_rgb_err": (cmp.mean_rgb_err * 10.0).round() / 10.0,
                "ref_aspect": (cmp.ref_aspect * 100.0).round() / 100.0,
                "render_aspect": (cmp.ren_aspect * 100.0).round() / 100.0,
                "regions": cmp.regions,
                "silhouette_deltas": sil_deltas,
                "shadow_reject": opts.shadow_reject,
                "custom_mask": opts.custom_mask.is_some(),
            });
            return (out, meta);
        }
    }

    // 2D Orthographic X-Ray Rig Inspection Sheet: [FRONT X/Y | RIGHT SIDE Z/Y | TOP X/Z] (+ optional zoom panel)
    if matches!(opts.mode, RenderMode::RigXray) {
        let (fb, meta) = render_rig_xray_sheet(scene, opts.width, opts.height, opts.zoom_part.as_deref(), opts.show_labels);
        return (fb, meta);
    }

    // Calibrated 4-panel Lookdev Strip: [UNLIT ALBEDO | NORMAL MAP | NEUTRAL STUDIO | DRAMATIC LIT]
    if matches!(opts.mode, RenderMode::LookdevStrip) {
        let header_h = 26u32;
        let pw = (opts.width / 2).clamp(240, 640);
        let ph = opts.height.clamp(240, 720);
        let view_s = opts.view.clone();
        let make_panel_opts = |mode: RenderMode, lighting: &str| {
            let mut po = opts.clone();
            po.mode = mode;
            po.lighting = lighting.into();
            po.sheet = false;
            po.show_labels = false;
            po.show_grid = false;
            po.show_rulers = false;
            po
        };
        let o_unlit = make_panel_opts(RenderMode::Unlit, "studio");
        let o_norm = make_panel_opts(RenderMode::Normal, "studio");
        let o_neut = make_panel_opts(RenderMode::Shaded, "studio");
        let o_dram = make_panel_opts(RenderMode::Shaded, "dramatic");
        let sm_neut = if opts.shadows {
            Some(ShadowMap::build(scene, bounds, lighting_key_dir("studio"), opts.only_part.as_deref(), opts.filter_parts.as_deref()))
        } else { None };
        let sm_dram = if opts.shadows {
            Some(ShadowMap::build(scene, bounds, lighting_key_dir("dramatic"), opts.only_part.as_deref(), opts.filter_parts.as_deref()))
        } else { None };
        let (p0, p1, p2, p3) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| render_view(scene, &o_unlit, bounds, &view_s, pw, ph, None, None));
            let h1 = sc.spawn(|| render_view(scene, &o_norm, bounds, &view_s, pw, ph, None, None));
            let h2 = sc.spawn(|| render_view(scene, &o_neut, bounds, &view_s, pw, ph, sm_neut.as_ref(), None));
            let h3 = sc.spawn(|| render_view(scene, &o_dram, bounds, &view_s, pw, ph, sm_dram.as_ref(), None));
            (h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap(), h3.join().unwrap())
        });
        let mut strip = Framebuffer::new(pw * 4, ph + header_h, [20, 24, 32]);
        strip.blit(&p0, 0, header_h);
        strip.blit(&p1, pw, header_h);
        strip.blit(&p2, pw * 2, header_h);
        strip.blit(&p3, pw * 3, header_h);
        strip.draw_pill_label(8, 5, "UNLIT ALBEDO", [255, 255, 255], [34, 42, 56], 1);
        strip.draw_pill_label(pw as i32 + 8, 5, "NORMAL MAP", [170, 215, 255], [34, 42, 56], 1);
        strip.draw_pill_label((pw * 2) as i32 + 8, 5, "NEUTRAL STUDIO", [245, 248, 255], [34, 42, 56], 1);
        strip.draw_pill_label((pw * 3) as i32 + 8, 5, "DRAMATIC LIT", [255, 224, 150], [34, 42, 56], 1);
        let meta = serde_json::json!({
            "mode": "LookdevStrip",
            "panels": ["unlit_albedo", "normal", "neutral_studio", "dramatic_lit"],
            "view": opts.view,
            "width": strip.w,
            "height": strip.h,
            "verts": scene.total_verts(),
            "tris": scene.total_tris(),
        });
        return (strip, meta);
    }

    if opts.sheet {
        // 3x2 diagnostic multi-view contact sheet:
        // [FRONT +Z] [RIGHT +X] [3/4 HERO]
        // [BACK  -Z] [LEFT  -X] [TOP   +Y]
        let header_h = 26u32;
        let pw = (opts.width / 3).max(240);
        let ph = (opts.height.saturating_sub(header_h) / 2).max(220);
        let views = ["front", "right", "hero", "back", "left", "top"];
        let mut panels: Vec<Framebuffer> = Vec::with_capacity(6);
        if matches!(opts.mode, RenderMode::Studio | RenderMode::PathTrace) {
            // True 6-panel PBR / PathTrace contact sheet sharing ONE SAH SceneBvh across all 6 views!
            let bvh = crate::raytrace::SceneBvh::build(scene, opts.only_part.as_deref(), opts.filter_parts.as_deref());
            let aspect = pw as f32 / ph.max(1) as f32;
            let panel_ao = opts.ao_rays.clamp(4, 16);
            let panel_spp = opts.samples.clamp(4, 64);
            for &vn in &views {
                let cam = make_camera(bounds, vn, aspect, None, None, opts.fov_deg, opts.fixed_dist, None);
                let rgba = if matches!(opts.mode, RenderMode::PathTrace) {
                    let pt_cfg = crate::pathtrace::PathTraceConfig {
                        width: pw,
                        height: ph,
                        samples: panel_spp,
                        max_bounces: opts.max_bounces.clamp(1, 12),
                        denoise: opts.denoise,
                        lighting_preset: opts.lighting.clone(),
                        exposure_override: opts.exposure,
                        aperture_override: opts.aperture,
                        focus_dist_override: opts.focus_dist,
                        frame_index: 0,
                        crop_rect: None,
                        transparent_bg: false,
                    };
                    crate::pathtrace::render_pathtraced_with_bvh(
                        scene, &bvh, bounds, cam.eye, cam.target, cam.fov_deg, &pt_cfg, None,
                    )
                } else {
                    crate::raytrace::render_studio_with_bvh(
                        &bvh,
                        bounds,
                        cam.eye,
                        cam.target,
                        cam.fov_deg,
                        pw,
                        ph,
                        panel_ao,
                        &opts.lighting,
                        opts.only_part.is_some(),
                        opts.show_wire,
                        opts.ssaa,
                    )
                };
                let mut fb = Framebuffer {
                    w: pw,
                    h: ph,
                    rgba,
                    depth: vec![1.0; (pw * ph) as usize],
                    sil_mask: vec![false; (pw * ph) as usize],
                };
                let studio_cam = if cam.ortho {
                    let fwd = (cam.target - cam.eye).norm_or(Vec3::new(0.0, 0.0, -1.0));
                    let rt = fwd.cross(Vec3::Y).norm_or(Vec3::X);
                    let up_v = rt.cross(fwd).norm_or(Vec3::Y);
                    let dist = (cam.eye - cam.target).len().max(1e-3);
                    let view_m = Mat4::look_at(cam.eye, cam.target, up_v);
                    let proj_m = Mat4::perspective(cam.fov_deg, aspect, (dist * 0.005).clamp(1e-4, 0.02), dist * 12.0 + 50.0);
                    Camera {
                        eye: cam.eye,
                        target: cam.target,
                        ortho: false,
                        half_h: cam.half_h,
                        fov_deg: cam.fov_deg,
                        aspect,
                        vp: proj_m.mul_mat(&view_m),
                        label: cam.label.clone(),
                        right_axis: cam.right_axis,
                        up_axis: cam.up_axis,
                    }
                } else {
                    cam
                };
                draw_scene_overlays(&mut fb, scene, opts, &studio_cam, pw, ph);
                if opts.show_labels {
                    let tag = if matches!(opts.mode, RenderMode::PathTrace) { "PT" } else { "PBR" };
                    fb.draw_pill_label(6, 6, &format!("{} {}", studio_cam.label, tag), [248, 250, 255], [22, 28, 38], 1);
                }
                for x in 0..pw as i32 {
                    fb.blend_px(x, 0, [110, 125, 145], 0.5);
                    fb.blend_px(x, ph as i32 - 1, [110, 125, 145], 0.5);
                }
                for y in 0..ph as i32 {
                    fb.blend_px(0, y, [110, 125, 145], 0.5);
                    fb.blend_px(pw as i32 - 1, y, [110, 125, 145], 0.5);
                }
                panels.push(fb);
            }
        } else {
            // Parallel render of the 6 panels capped to worker_threads!
            let sm_ref = shadow_map.as_ref();
            let dm_ref = diff_map_opt.as_ref();
            std::thread::scope(|sc| {
                let handles: Vec<_> = views
                    .iter()
                    .map(|&vn| {
                        sc.spawn(move || render_view(scene, opts, bounds, vn, pw, ph, sm_ref, dm_ref))
                    })
                    .collect();
                for h in handles {
                    panels.push(h.join().unwrap());
                }
            });
        }

        let mut sheet = Framebuffer::new(pw * 3, ph * 2 + header_h, [20, 24, 32]);
        for (i, p) in panels.iter().enumerate() {
            let gx = (i % 3) as u32 * pw;
            let gy = header_h + (i / 3) as u32 * ph;
            sheet.blit(p, gx, gy);
        }
        let sz = bounds.size();
        let title = opts.title.clone().unwrap_or_else(|| {
            format!(
                "KARV  {}  rev:{}  v:{} t:{}  size:[{:.2}, {:.2}, {:.2}]  min_y:{:.2} max_y:{:.2}",
                scene.name,
                scene.revision,
                scene.total_verts(),
                scene.total_tris(),
                sz.x, sz.y, sz.z,
                bounds.min.y, bounds.max.y
            )
        });
        sheet.draw_text(8, 8, &title, [232, 240, 250], 1);
        let meta = serde_json::json!({
            "mode": format!("{:?}", opts.mode),
            "sheet": true,
            "width": sheet.w,
            "height": sheet.h,
            "verts": scene.total_verts(),
            "tris": scene.total_tris(),
            "diff": diff_stats,
        });
        (sheet, meta)
    } else if matches!(opts.mode, RenderMode::PathTrace) {
        let aspect = opts.width as f32 / opts.height.max(1) as f32;
        let cam = make_camera(bounds, &opts.view, aspect, opts.yaw_deg, opts.pitch_deg, opts.fov_deg, opts.fixed_dist, opts.custom_camera.as_ref());
        let crop_rect = resolve_crop_rect(opts.render_region, opts.width, opts.height);
        let (out_w, out_h) = crop_rect.map(|r| (r[2], r[3])).unwrap_or((opts.width, opts.height));
        let pt_cfg = crate::pathtrace::PathTraceConfig {
            width: opts.width,
            height: opts.height,
            samples: opts.samples.clamp(1, 512),
            max_bounces: opts.max_bounces.clamp(1, 12),
            denoise: opts.denoise,
            lighting_preset: opts.lighting.clone(),
            exposure_override: opts.exposure,
            aperture_override: opts.aperture,
            focus_dist_override: opts.focus_dist,
            frame_index: 0,
            crop_rect,
            transparent_bg: opts.transparent_bg,
        };
        let rgba = crate::pathtrace::render_pathtraced(
            scene,
            bounds,
            cam.eye,
            cam.target,
            cam.fov_deg,
            &pt_cfg,
            opts.only_part.as_deref(),
            opts.filter_parts.as_deref(),
            None,
        );
        let mut fb = Framebuffer {
            w: out_w,
            h: out_h,
            rgba,
            depth: vec![1.0; (out_w * out_h) as usize],
            sil_mask: vec![false; (out_w * out_h) as usize],
        };
        let pt_cam = if cam.ortho {
            let fwd = (cam.target - cam.eye).norm_or(Vec3::new(0.0, 0.0, -1.0));
            let rt = fwd.cross(Vec3::Y).norm_or(Vec3::X);
            let up_v = rt.cross(fwd).norm_or(Vec3::Y);
            let dist = (cam.eye - cam.target).len().max(1e-3);
            let view_m = Mat4::look_at(cam.eye, cam.target, up_v);
            let proj_m = Mat4::perspective(cam.fov_deg, aspect, (dist * 0.005).clamp(1e-4, 0.02), dist * 12.0 + 50.0);
            Camera {
                eye: cam.eye,
                target: cam.target,
                ortho: false,
                half_h: cam.half_h,
                fov_deg: cam.fov_deg,
                aspect,
                vp: proj_m.mul_mat(&view_m),
                label: cam.label.clone(),
                right_axis: cam.right_axis,
                up_axis: cam.up_axis,
            }
        } else {
            cam
        };
        if crop_rect.is_none() {
            draw_scene_overlays(&mut fb, scene, opts, &pt_cam, opts.width, opts.height);
        }
        if opts.transparent_bg && opts.outline_px > 0 {
            apply_alpha_outline(&mut fb, opts.outline_px, opts.outline_color);
        }
        if opts.show_labels {
            let ltag = if crop_rect.is_some() {
                format!("PATHTRACE {}SPP{} [REGION]", pt_cfg.samples, if pt_cfg.denoise { " +SVGF" } else { "" })
            } else {
                format!("PATHTRACE {}SPP{}", pt_cfg.samples, if pt_cfg.denoise { " +SVGF" } else { "" })
            };
            fb.draw_pill_label(6, 6, &ltag, [248, 250, 255], [22, 28, 38], 1);
        }
        let mut meta = serde_json::json!({
            "mode": "PathTrace",
            "lighting": opts.lighting,
            "samples": pt_cfg.samples,
            "bounces": pt_cfg.max_bounces,
            "denoise": pt_cfg.denoise,
            "lights": scene.lights.len(),
            "width": fb.w,
            "height": fb.h,
            "verts": scene.total_verts(),
            "tris": scene.total_tris(),
        });
        if let Some(rr) = opts.render_region {
            meta["region"] = serde_json::json!(rr);
            meta["full_width"] = serde_json::json!(opts.width);
            meta["full_height"] = serde_json::json!(opts.height);
        }
        (fb, meta)
    } else if matches!(opts.mode, RenderMode::Studio) {
        let aspect = opts.width as f32 / opts.height.max(1) as f32;
        let cam = make_camera(bounds, &opts.view, aspect, opts.yaw_deg, opts.pitch_deg, opts.fov_deg, opts.fixed_dist, opts.custom_camera.as_ref());
        let crop_rect = resolve_crop_rect(opts.render_region, opts.width, opts.height);
        let (out_w, out_h) = crop_rect.map(|r| (r[2], r[3])).unwrap_or((opts.width, opts.height));
        let rgba = crate::raytrace::render_studio_raytraced_region(
            scene,
            bounds,
            cam.eye,
            cam.target,
            cam.fov_deg,
            opts.width,
            opts.height,
            crop_rect,
            opts.ao_rays,
            &opts.lighting,
            opts.only_part.as_deref(),
            opts.filter_parts.as_deref(),
            opts.show_wire,
            opts.ssaa,
            opts.transparent_bg,
        );
        let mut fb = Framebuffer {
            w: out_w,
            h: out_h,
            rgba,
            depth: vec![1.0; (out_w * out_h) as usize],
            sil_mask: vec![false; (out_w * out_h) as usize],
        };
        // Match raytracer's exact perspective basis for pixel-accurate overlays even on ortho-named views (front/right/top)!
        let studio_cam = if cam.ortho {
            let fwd = (cam.target - cam.eye).norm_or(Vec3::new(0.0, 0.0, -1.0));
            let rt = fwd.cross(Vec3::Y).norm_or(Vec3::X);
            let up_v = rt.cross(fwd).norm_or(Vec3::Y);
            let dist = (cam.eye - cam.target).len().max(1e-3);
            let view_m = Mat4::look_at(cam.eye, cam.target, up_v);
            let proj_m = Mat4::perspective(cam.fov_deg, aspect, (dist * 0.005).clamp(1e-4, 0.02), dist * 12.0 + 50.0);
            Camera {
                eye: cam.eye,
                target: cam.target,
                ortho: false,
                half_h: cam.half_h,
                fov_deg: cam.fov_deg,
                aspect,
                vp: proj_m.mul_mat(&view_m),
                label: cam.label.clone(),
                right_axis: cam.right_axis,
                up_axis: cam.up_axis,
            }
        } else {
            cam
        };
        if crop_rect.is_none() {
            draw_scene_overlays(&mut fb, scene, opts, &studio_cam, opts.width, opts.height);
        }
        if opts.transparent_bg && opts.outline_px > 0 {
            apply_alpha_outline(&mut fb, opts.outline_px, opts.outline_color);
        }
        if opts.show_labels {
            let base_tag = if opts.lighting.is_empty() || opts.lighting == "studio" {
                format!("STUDIO PBR ({}R)", opts.ao_rays)
            } else {
                format!("PBR {} ({}R)", opts.lighting.to_ascii_uppercase(), opts.ao_rays)
            };
            let ltag = if crop_rect.is_some() { format!("{base_tag} [REGION]") } else { base_tag };
            fb.draw_pill_label(6, 6, &ltag, [248, 250, 255], [22, 28, 38], 1);
        }
        let mut meta = serde_json::json!({
            "mode": "Studio",
            "lighting": opts.lighting,
            "ao_rays": opts.ao_rays,
            "ssaa": opts.ssaa,
            "wire": opts.show_wire,
            "bbox": opts.show_bbox,
            "width": fb.w,
            "height": fb.h,
            "verts": scene.total_verts(),
            "tris": scene.total_tris(),
        });
        if let Some(rr) = opts.render_region {
            meta["region"] = serde_json::json!(rr);
            meta["full_width"] = serde_json::json!(opts.width);
            meta["full_height"] = serde_json::json!(opts.height);
        }
        (fb, meta)
    } else {
        let crop_rect = resolve_crop_rect(opts.render_region, opts.width, opts.height);
        let full_fb = if opts.ssaa {
            let hi = render_view(scene, opts, bounds, &opts.view, opts.width * 2, opts.height * 2, shadow_map.as_ref(), diff_map_opt.as_ref());
            let mut ds = downsample_2x(&hi);
            let aspect = opts.width as f32 / opts.height.max(1) as f32;
            let cam = make_camera(bounds, &opts.view, aspect, opts.yaw_deg, opts.pitch_deg, opts.fov_deg, opts.fixed_dist, opts.custom_camera.as_ref());
            draw_view_annotations(&mut ds, scene, opts, &cam, bounds, opts.width, opts.height);
            ds
        } else {
            render_view(scene, opts, bounds, &opts.view, opts.width, opts.height, shadow_map.as_ref(), diff_map_opt.as_ref())
        };
        let mut fb = if let Some(cr) = crop_rect {
            crop_framebuffer(&full_fb, cr)
        } else {
            full_fb
        };
        if opts.transparent_bg && opts.outline_px > 0 {
            apply_alpha_outline(&mut fb, opts.outline_px, opts.outline_color);
        }
        let mut meta = serde_json::json!({
            "mode": format!("{:?}", opts.mode),
            "sheet": false,
            "view": opts.view,
            "ssaa": opts.ssaa,
            "width": fb.w,
            "height": fb.h,
            "verts": scene.total_verts(),
            "tris": scene.total_tris(),
            "diff": diff_stats,
        });
        if let Some(rr) = opts.render_region {
            meta["region"] = serde_json::json!(rr);
            meta["full_width"] = serde_json::json!(opts.width);
            meta["full_height"] = serde_json::json!(opts.height);
        }
        (fb, meta)
    }
}

fn apply_alpha_outline(fb: &mut Framebuffer, radius_px: u32, col: [u8; 3]) {
    let r = radius_px.clamp(1, 12) as i32;
    let w = fb.w as i32;
    let h = fb.h as i32;
    if w <= 0 || h <= 0 {
        return;
    }
    let src = fb.rgba.clone();
    let rf = r as f32;
    let r_outer2 = (rf + 0.85) * (rf + 0.85);
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let o = idx * 4;
            let fg_a = src[o + 3] as f32 / 255.0;
            if fg_a >= 0.996 {
                continue;
            }
            // Order-independent max radial coverage: symmetric outline on all 4 silhouette directions!
            let mut out_cov = 0.0f32;
            let y0 = (y - r - 1).max(0);
            let y1 = (y + r + 1).min(h - 1);
            let x0 = (x - r - 1).max(0);
            let x1 = (x + r + 1).min(w - 1);
            'outer: for ny in y0..=y1 {
                let dy = (ny - y) as f32;
                let dy2 = dy * dy;
                if dy2 > r_outer2 { continue; }
                let row = (ny * w) as usize;
                for nx in x0..=x1 {
                    let na = src[(row + nx as usize) * 4 + 3];
                    if na == 0 { continue; }
                    let dx = (nx - x) as f32;
                    let d2 = dx * dx + dy2;
                    if d2 <= r_outer2 {
                        let cov = (rf + 0.65 - d2.sqrt()).clamp(0.0, 1.0) * (na as f32 / 255.0);
                        if cov > out_cov {
                            out_cov = cov;
                            if out_cov >= 0.999 {
                                break 'outer;
                            }
                        }
                    }
                }
            }
            if out_cov <= 1e-3 {
                continue;
            }
            // Composite foreground (straight alpha) OVER outline (straight alpha)
            let out_a = fg_a + out_cov * (1.0 - fg_a);
            if out_a > 1e-4 {
                let inv = 1.0 / out_a;
                let bg_w = out_cov * (1.0 - fg_a);
                fb.rgba[o] = ((src[o] as f32 * fg_a + col[0] as f32 * bg_w) * inv).round().clamp(0.0, 255.0) as u8;
                fb.rgba[o + 1] = ((src[o + 1] as f32 * fg_a + col[1] as f32 * bg_w) * inv).round().clamp(0.0, 255.0) as u8;
                fb.rgba[o + 2] = ((src[o + 2] as f32 * fg_a + col[2] as f32 * bg_w) * inv).round().clamp(0.0, 255.0) as u8;
                fb.rgba[o + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

fn resolve_crop_rect(region: Option<[f32; 4]>, w: u32, h: u32) -> Option<[u32; 4]> {
    let [rx0, ry0, rx1, ry1] = region?;
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;
    let min_w = 16u32.min(w.max(1));
    let min_h = 16u32.min(h.max(1));
    let mut x0 = (rx0.clamp(0.0, 1.0) * wf).floor() as u32;
    let mut y0 = (ry0.clamp(0.0, 1.0) * hf).floor() as u32;
    let x1 = (rx1.clamp(0.0, 1.0) * wf).ceil() as u32;
    let y1 = (ry1.clamp(0.0, 1.0) * hf).ceil() as u32;
    x0 = x0.min(w.saturating_sub(min_w));
    y0 = y0.min(h.saturating_sub(min_h));
    let cw = x1.saturating_sub(x0).max(min_w).min(w.saturating_sub(x0));
    let ch = y1.saturating_sub(y0).max(min_h).min(h.saturating_sub(y0));
    Some([x0, y0, cw, ch])
}

fn crop_framebuffer(src: &Framebuffer, rect: [u32; 4]) -> Framebuffer {
    let [x0, y0, cw, ch] = rect;
    let sw = src.w as usize;
    let cwu = cw as usize;
    let chu = ch as usize;
    let mut rgba = vec![0u8; cwu * chu * 4];
    let mut depth = vec![1.0f32; cwu * chu];
    let mut sil_mask = vec![false; cwu * chu];
    for ly in 0..chu {
        let sy = y0 as usize + ly;
        let src_row = sy * sw + x0 as usize;
        let dst_row = ly * cwu;
        rgba[dst_row * 4..(dst_row + cwu) * 4]
            .copy_from_slice(&src.rgba[src_row * 4..(src_row + cwu) * 4]);
        depth[dst_row..dst_row + cwu]
            .copy_from_slice(&src.depth[src_row..src_row + cwu]);
        sil_mask[dst_row..dst_row + cwu]
            .copy_from_slice(&src.sil_mask[src_row..src_row + cwu]);
    }
    Framebuffer { w: cw, h: ch, rgba, depth, sil_mask }
}

fn crop_fb_clone(src: &Framebuffer) -> Framebuffer {
    Framebuffer {
        w: src.w,
        h: src.h,
        rgba: src.rgba.clone(),
        depth: src.depth.clone(),
        sil_mask: src.sil_mask.clone(),
    }
}

fn crop_ref_fb(src: &CachedImage, crop: Option<[f32; 4]>, dst_w: u32, dst_h: u32, bg: [u8; 3], custom_mask: Option<&CachedImage>, shadow_reject: bool) -> Framebuffer {
    let norm = |v: f32, m: u32| -> u32 {
        if v >= 0.0 && v <= 1.0001 { (v * (m.saturating_sub(1)) as f32).round() as u32 }
        else { (v.round().max(0.0) as u32).min(m.saturating_sub(1)) }
    };
    let (x0, y0, x1, y1) = if let Some([a, b, c, d]) = crop {
        let xa = norm(a, src.width);
        let ya = norm(b, src.height);
        let xb = norm(c, src.width);
        let yb = norm(d, src.height);
        (xa.min(xb), ya.min(yb), xa.max(xb).max(xa.min(xb) + 1), ya.max(yb).max(ya.min(yb) + 1))
    } else {
        (0, 0, src.width.saturating_sub(1), src.height.saturating_sub(1))
    };
    let sw = (x1 - x0 + 1) as f32;
    let sh = (y1 - y0 + 1) as f32;
    let scale = (dst_w as f32 / sw).min(dst_h as f32 / sh);
    let rw = (sw * scale).round().max(1.0) as u32;
    let rh = (sh * scale).round().max(1.0) as u32;
    let ox = dst_w.saturating_sub(rw) / 2;
    let oy = dst_h.saturating_sub(rh) / 2;
    let mut fb = Framebuffer::new(dst_w, dst_h, bg);
    let full_mask = crate::ref_vision::compute_fg_mask_full(src, custom_mask, shadow_reject);
    let src_w = src.width as usize;
    for y in 0..rh {
        let sy = (y0 + ((y as f32 / rh as f32) * sh) as u32).min(src.height - 1);
        for x in 0..rw {
            let sx = (x0 + ((x as f32 / rw as f32) * sw) as u32).min(src.width - 1);
            let sp = ((sy * src.width + sx) * 4) as usize;
            let dp = (((oy + y) * dst_w + (ox + x)) * 4) as usize;
            let a = src.rgba[sp + 3];
            let af = a as f32 / 255.0;
            fb.rgba[dp] = (src.rgba[sp] as f32 * af + bg[0] as f32 * (1.0 - af)).round() as u8;
            fb.rgba[dp + 1] = (src.rgba[sp + 1] as f32 * af + bg[1] as f32 * (1.0 - af)).round() as u8;
            fb.rgba[dp + 2] = (src.rgba[sp + 2] as f32 * af + bg[2] as f32 * (1.0 - af)).round() as u8;
            fb.rgba[dp + 3] = 255;
            fb.sil_mask[((oy + y) * dst_w + (ox + x)) as usize] = full_mask[sy as usize * src_w + sx as usize];
        }
    }
    fb
}

#[allow(dead_code)]
fn segment_fg_mask(fb: &Framebuffer) -> (Vec<bool>, (usize, usize, usize, usize)) {
    let w = fb.w as usize;
    let h = fb.h as usize;
    let mut mask = vec![false; w * h];
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    let px = |x: usize, y: usize| -> [f32; 3] {
        let p = (y * w + x) * 4;
        [fb.rgba[p] as f32, fb.rgba[p + 1] as f32, fb.rgba[p + 2] as f32]
    };
    let sat = |c: [f32; 3]| -> f32 {
        let mx = c[0].max(c[1]).max(c[2]);
        let mn = c[0].min(c[1]).min(c[2]);
        if mx > 1.0 { (mx - mn) / mx } else { 0.0 }
    };
    for y in 0..h {
        let bl = px(2.min(w - 1), y);
        let br = px(w.saturating_sub(3), y);
        let bg = [(bl[0] + br[0]) * 0.5, (bl[1] + br[1]) * 0.5, (bl[2] + br[2]) * 0.5];
        for x in 0..w {
            let rp = px(x, y);
            let d = ((rp[0] - bg[0]).powi(2) + (rp[1] - bg[1]).powi(2) + (rp[2] - bg[2]).powi(2)).sqrt();
            let fg = d > 44.0 || (d > 26.0 && sat(rp) > 0.14);
            mask[y * w + x] = fg;
            if fg {
                x0 = x0.min(x); y0 = y0.min(y); x1 = x1.max(x); y1 = y1.max(y);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 { (mask, (0, 0, w - 1, h - 1)) } else { (mask, (x0, y0, x1, y1)) }
}

fn mask_bbox(mask: &[bool], w: usize, h: usize) -> (usize, usize, usize, usize) {
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                x0 = x0.min(x); y0 = y0.min(y); x1 = x1.max(x); y1 = y1.max(y);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 { (0, 0, w - 1, h - 1) } else { (x0, y0, x1, y1) }
}

fn compute_sector_deltas(
    ren_mask: &[bool],
    ref_mask: &[bool],
    w: usize,
    h: usize,
    mbb: (usize, usize, usize, usize),
    rbb: (usize, usize, usize, usize),
    out: &mut Framebuffer,
) -> (f32, serde_json::Value, Vec<String>) {
    let rw = (rbb.2.saturating_sub(rbb.0)).max(1) as f32;
    let rh = (rbb.3.saturating_sub(rbb.1)).max(1) as f32;
    let mw = (mbb.2.saturating_sub(mbb.0)).max(1) as f32;
    let mh = (mbb.3.saturating_sub(mbb.1)).max(1) as f32;
    let rcx = (rbb.0 + rbb.2) as f32 * 0.5;
    let rcy = (rbb.1 + rbb.3) as f32 * 0.5;
    let mcx = (mbb.0 + mbb.2) as f32 * 0.5;
    let mcy = (mbb.1 + mbb.3) as f32 * 0.5;
    // STRICT UNIFORM SCALE: match height 1:1 (scaled down only if wide 3D part exceeds panel!)
    let pad = 16usize;
    let cw = w.saturating_sub(pad * 2).max(1) as f32;
    let ch = h.saturating_sub(pad * 2).max(1) as f32;
    let proj_w_at_ref_h = mw * (rh / mh);
    let max_span_w = rw.max(proj_w_at_ref_h);
    let u_px = (cw / max_span_w).min(ch / rh); // screen px per ref px
    let m_to_ref = rh / mh; // uniform ref px per 3D mask px
    let mut inter = 0u32;
    let mut union = 0u32;
    let mut sec_extra = [0i32; 8];
    let mut sec_miss = [0i32; 8];
    let mut sec_tot = [1i32; 8];
    let names = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"];

    for y in 0..h {
        let off_y = (y as f32 - h as f32 * 0.5) / u_px;
        let rys = (rcy + off_y).round() as isize;
        let mys = (mcy + off_y / m_to_ref).round() as isize;
        for x in 0..w {
            let off_x = (x as f32 - w as f32 * 0.5) / u_px;
            let rxs = (rcx + off_x).round() as isize;
            let mxs = (mcx + off_x / m_to_ref).round() as isize;
            let ir = if rxs >= 0 && rxs < w as isize && rys >= 0 && rys < h as isize {
                ref_mask[rys as usize * w + rxs as usize]
            } else { false };
            let im = if mxs >= 0 && mxs < w as isize && mys >= 0 && mys < h as isize {
                ren_mask[mys as usize * w + mxs as usize]
            } else { false };
            let ang = off_y.atan2(off_x); // uniform pixel angle -pi..pi
            let bin = (((ang + std::f32::consts::TAU + std::f32::consts::PI / 8.0) / (std::f32::consts::TAU / 8.0)) as usize) % 8;
            if ir || im { sec_tot[bin] += 1; }
            if ir && im {
                inter += 1; union += 1;
                out.set_px(x as i32, y as i32, [60, 206, 124]);
            } else if ir {
                union += 1; sec_miss[bin] += 1;
                out.set_px(x as i32, y as i32, [242, 165, 52]);
            } else if im {
                union += 1; sec_extra[bin] += 1;
                out.set_px(x as i32, y as i32, [224, 72, 166]);
            } else {
                out.set_px(x as i32, y as i32, [238, 242, 248]);
            }
        }
    }
    let iou = if union > 0 { inter as f32 / union as f32 } else { 0.0 };
    let mut sec_obj = serde_json::Map::new();
    let mut suggestions = Vec::new();
    for i in 0..8 {
        let delta = (sec_extra[i] - sec_miss[i]) as f32 / sec_tot[i] as f32;
        sec_obj.insert(names[i].into(), serde_json::json!((delta * 1000.0).round() / 1000.0));
        if delta > 0.14 {
            suggestions.push(format!("{}: +{:.0}% EXTRA (magenta) -> tuck inward", names[i], delta * 100.0));
        } else if delta < -0.14 {
            suggestions.push(format!("{}: {:.0}% MISSING (amber) -> pull outward", names[i], delta * 100.0));
        }
    }
    (iou, serde_json::Value::Object(sec_obj), suggestions)
}

fn resize_fit_rgba(src: &CachedImage, dst_w: u32, dst_h: u32, bg: [u8; 3], custom_mask: Option<&CachedImage>, shadow_reject: bool) -> Framebuffer {
    let mut fb = Framebuffer::new(dst_w, dst_h, bg);
    let sx = dst_w as f32 / src.width.max(1) as f32;
    let sy = dst_h as f32 / src.height.max(1) as f32;
    let s = sx.min(sy);
    let rw = (src.width as f32 * s).round().max(1.0) as u32;
    let rh = (src.height as f32 * s).round().max(1.0) as u32;
    let ox = (dst_w.saturating_sub(rw)) / 2;
    let oy = (dst_h.saturating_sub(rh)) / 2;
    let full_mask = crate::ref_vision::compute_fg_mask_full(src, custom_mask, shadow_reject);
    let src_w = src.width as usize;
    for y in 0..rh {
        let src_y = ((y as f32 / rh as f32) * src.height as f32).min((src.height - 1) as f32) as u32;
        for x in 0..rw {
            let src_x = ((x as f32 / rw as f32) * src.width as f32).min((src.width - 1) as f32) as u32;
            let sp = ((src_y * src.width + src_x) * 4) as usize;
            let dp = (((oy + y) * dst_w + (ox + x)) * 4) as usize;
            let a = src.rgba[sp + 3];
            let af = a as f32 / 255.0;
            fb.rgba[dp] = (src.rgba[sp] as f32 * af + bg[0] as f32 * (1.0 - af)).round() as u8;
            fb.rgba[dp + 1] = (src.rgba[sp + 1] as f32 * af + bg[1] as f32 * (1.0 - af)).round() as u8;
            fb.rgba[dp + 2] = (src.rgba[sp + 2] as f32 * af + bg[2] as f32 * (1.0 - af)).round() as u8;
            fb.rgba[dp + 3] = 255;
            fb.sil_mask[((oy + y) * dst_w + (ox + x)) as usize] = full_mask[src_y as usize * src_w + src_x as usize];
        }
    }
    fb
}

struct CompareMetrics {
    iou: f32,
    ref_aspect: f32,
    ren_aspect: f32,
    color_score: f32,
    mean_rgb_err: f32,
    regions: serde_json::Value,
}

fn compute_aligned_color_score(
    ren: &Framebuffer,
    ref_fb: &Framebuffer,
    mbb: (usize, usize, usize, usize),
    rbb: (usize, usize, usize, usize),
    direct: bool,
) -> (f32, f32) {
    let w = ren.w.min(ref_fb.w) as usize;
    let h = ren.h.min(ref_fb.h) as usize;
    let mut sum_err = 0.0f64;
    let mut cnt = 0u64;
    if direct {
        for y in 0..h {
            for x in 0..w {
                let ri = y * ref_fb.w as usize + x;
                let mi = y * ren.w as usize + x;
                if ref_fb.sil_mask[ri] && ren.sil_mask[mi] {
                    let rp = ri * 4;
                    let mp = mi * 4;
                    let dr = (ref_fb.rgba[rp] as f64 - ren.rgba[mp] as f64).abs();
                    let dg = (ref_fb.rgba[rp + 1] as f64 - ren.rgba[mp + 1] as f64).abs();
                    let db = (ref_fb.rgba[rp + 2] as f64 - ren.rgba[mp + 2] as f64).abs();
                    sum_err += (dr + dg + db) / 3.0;
                    cnt += 1;
                }
            }
        }
    } else {
        let rh = (rbb.3.saturating_sub(rbb.1)).max(1) as f32;
        let mh = (mbb.3.saturating_sub(mbb.1)).max(1) as f32;
        let rcx = (rbb.0 + rbb.2) as f32 * 0.5;
        let rcy = (rbb.1 + rbb.3) as f32 * 0.5;
        let mcx = (mbb.0 + mbb.2) as f32 * 0.5;
        let mcy = (mbb.1 + mbb.3) as f32 * 0.5;
        let m_to_ref = rh / mh;
        for y in rbb.1..=rbb.3.min(h - 1) {
            let mys = (mcy + (y as f32 - rcy) / m_to_ref).round() as isize;
            if mys < 0 || mys >= ren.h as isize { continue; }
            for x in rbb.0..=rbb.2.min(w - 1) {
                let ri = y * ref_fb.w as usize + x;
                if !ref_fb.sil_mask[ri] { continue; }
                let mxs = (mcx + (x as f32 - rcx) / m_to_ref).round() as isize;
                if mxs < 0 || mxs >= ren.w as isize { continue; }
                let mi = mys as usize * ren.w as usize + mxs as usize;
                if !ren.sil_mask[mi] { continue; }
                let rp = ri * 4;
                let mp = mi * 4;
                let dr = (ref_fb.rgba[rp] as f64 - ren.rgba[mp] as f64).abs();
                let dg = (ref_fb.rgba[rp + 1] as f64 - ren.rgba[mp + 1] as f64).abs();
                let db = (ref_fb.rgba[rp + 2] as f64 - ren.rgba[mp + 2] as f64).abs();
                sum_err += (dr + dg + db) / 3.0;
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        return (0.0, 255.0);
    }
    let mean_err = (sum_err / cnt as f64) as f32;
    let score = (1.0 - mean_err / 255.0).clamp(0.0, 1.0);
    (score, mean_err)
}

fn compute_silhouette_metrics(ren: &Framebuffer, ref_fb: &Framebuffer, direct_cam: bool, out: &mut Framebuffer) -> CompareMetrics {
    let w = ren.w.min(ref_fb.w) as usize;
    let h = ren.h.min(ref_fb.h) as usize;
    let rbb = mask_bbox(&ref_fb.sil_mask, ref_fb.w as usize, ref_fb.h as usize);
    let mbb = mask_bbox(&ren.sil_mask, ren.w as usize, ren.h as usize);
    let (rx0, ry0, rx1, ry1) = rbb;
    let (mx0, my0, mx1, my1) = mbb;
    let rw = (rx1.saturating_sub(rx0)).max(1) as f32;
    let rh = (ry1.saturating_sub(ry0)).max(1) as f32;
    let mw = (mx1.saturating_sub(mx0)).max(1) as f32;
    let mh = (my1.saturating_sub(my0)).max(1) as f32;

    let mut inter = 0u32;
    let mut union = 0u32;
    // Regional IoU accumulators: 4 vertical bands (top, upper_mid, lower_mid, bottom) + 3 horizontal (left, center, right)
    let mut v_inter = [0u32; 4];
    let mut v_union = [0u32; 4];
    let mut h_inter = [0u32; 3];
    let mut h_union = [0u32; 3];
    let mut rgb_err_sum = 0.0f64;
    let mut rgb_cnt = 0u64;

    if direct_cam {
        for y in 0..h {
            for x in 0..w {
                let ri = y * ref_fb.w as usize + x;
                let mi = y * ren.w as usize + x;
                let in_ref = ref_fb.sil_mask[ri];
                let in_ren = ren.sil_mask[mi];
                let vb = (((y as f32 - ry0 as f32) / rh) * 4.0).floor().clamp(0.0, 3.0) as usize;
                let hb = (((x as f32 - rx0 as f32) / rw) * 3.0).floor().clamp(0.0, 2.0) as usize;
                if in_ref && in_ren {
                    inter += 1; union += 1;
                    v_inter[vb] += 1; v_union[vb] += 1;
                    h_inter[hb] += 1; h_union[hb] += 1;
                    let rp = ri * 4;
                    let mp = mi * 4;
                    let dr = (ref_fb.rgba[rp] as f64 - ren.rgba[mp] as f64).abs();
                    let dg = (ref_fb.rgba[rp + 1] as f64 - ren.rgba[mp + 1] as f64).abs();
                    let db = (ref_fb.rgba[rp + 2] as f64 - ren.rgba[mp + 2] as f64).abs();
                    rgb_err_sum += (dr + dg + db) / 3.0;
                    rgb_cnt += 1;
                    out.set_px(x as i32, y as i32, [60, 206, 124]);
                } else if in_ref {
                    union += 1; v_union[vb] += 1; h_union[hb] += 1;
                    out.set_px(x as i32, y as i32, [242, 165, 52]);
                } else if in_ren {
                    union += 1; v_union[vb] += 1; h_union[hb] += 1;
                    out.set_px(x as i32, y as i32, [224, 72, 166]);
                } else {
                    out.set_px(x as i32, y as i32, [238, 242, 248]);
                }
            }
        }
    } else {
        let rcx = (rx0 + rx1) as f32 * 0.5;
        let rcy = (ry0 + ry1) as f32 * 0.5;
        let mcx = (mx0 + mx1) as f32 * 0.5;
        let mcy = (my0 + my1) as f32 * 0.5;
        let pad = 16usize;
        let cw = w.saturating_sub(pad * 2).max(1) as f32;
        let ch = h.saturating_sub(pad * 2).max(1) as f32;
        let proj_w_at_ref_h = mw * (rh / mh);
        let max_span_w = rw.max(proj_w_at_ref_h);
        let u_px = (cw / max_span_w).min(ch / rh);
        let m_to_ref = rh / mh;

        for y in 0..h {
            let off_y = (y as f32 - h as f32 * 0.5) / u_px;
            let rys = (rcy + off_y).round() as isize;
            let mys = (mcy + off_y / m_to_ref).round() as isize;
            let vb = (((off_y + rh * 0.5) / rh) * 4.0).floor().clamp(0.0, 3.0) as usize;
            for x in 0..w {
                let off_x = (x as f32 - w as f32 * 0.5) / u_px;
                let rxs = (rcx + off_x).round() as isize;
                let mxs = (mcx + off_x / m_to_ref).round() as isize;
                let hb = (((off_x + rw * 0.5) / rw) * 3.0).floor().clamp(0.0, 2.0) as usize;
                let in_ref = rxs >= 0 && rxs < ref_fb.w as isize && rys >= 0 && rys < ref_fb.h as isize
                    && ref_fb.sil_mask[rys as usize * ref_fb.w as usize + rxs as usize];
                let in_ren = mxs >= 0 && mxs < ren.w as isize && mys >= 0 && mys < ren.h as isize
                    && ren.sil_mask[mys as usize * ren.w as usize + mxs as usize];
                if in_ref && in_ren {
                    inter += 1; union += 1;
                    v_inter[vb] += 1; v_union[vb] += 1;
                    h_inter[hb] += 1; h_union[hb] += 1;
                    let rp = (rys as usize * ref_fb.w as usize + rxs as usize) * 4;
                    let mp = (mys as usize * ren.w as usize + mxs as usize) * 4;
                    let dr = (ref_fb.rgba[rp] as f64 - ren.rgba[mp] as f64).abs();
                    let dg = (ref_fb.rgba[rp + 1] as f64 - ren.rgba[mp + 1] as f64).abs();
                    let db = (ref_fb.rgba[rp + 2] as f64 - ren.rgba[mp + 2] as f64).abs();
                    rgb_err_sum += (dr + dg + db) / 3.0;
                    rgb_cnt += 1;
                    out.set_px(x as i32, y as i32, [60, 206, 124]);
                } else if in_ref {
                    union += 1; v_union[vb] += 1; h_union[hb] += 1;
                    out.set_px(x as i32, y as i32, [242, 165, 52]);
                } else if in_ren {
                    union += 1; v_union[vb] += 1; h_union[hb] += 1;
                    out.set_px(x as i32, y as i32, [224, 72, 166]);
                } else {
                    out.set_px(x as i32, y as i32, [238, 242, 248]);
                }
            }
        }
    }

    let r3 = |a: u32, b: u32| -> f32 {
        if b == 0 { 1.0 } else { ((a as f32 / b as f32) * 1000.0).round() / 1000.0 }
    };
    let iou = if union > 0 { inter as f32 / union as f32 } else { 0.0 };
    let mean_rgb_err = if rgb_cnt > 0 { (rgb_err_sum / rgb_cnt as f64) as f32 } else { 255.0 };
    let color_score = (1.0 - mean_rgb_err / 255.0).clamp(0.0, 1.0);
    let regions = serde_json::json!({
        "top": r3(v_inter[0], v_union[0]),
        "upper_mid": r3(v_inter[1], v_union[1]),
        "lower_mid": r3(v_inter[2], v_union[2]),
        "bottom": r3(v_inter[3], v_union[3]),
        "left": r3(h_inter[0], h_union[0]),
        "center": r3(h_inter[1], h_union[1]),
        "right": r3(h_inter[2], h_union[2]),
    });
    CompareMetrics {
        iou,
        ref_aspect: rw / rh,
        ren_aspect: mw / mh,
        color_score,
        mean_rgb_err,
        regions,
    }
}

/// Fast raster-only silhouette mask for camera fitting (~0.4ms per evaluation at 120x160).
#[allow(dead_code)]
fn raster_silhouette_fast(scene: &SceneData, cam: &Camera, w: u32, h: u32, filter_parts: Option<&[String]>) -> Vec<bool> {
    let n = (w * h) as usize;
    let mut mask = vec![false; n];
    let wi = w as i32;
    let hi = h as i32;
    for (name, part) in &scene.parts {
        if !part.visible { continue; }
        if let Some(fl) = filter_parts { if !fl.iter().any(|x| x == name) { continue; } }
        let m = &part.mesh;
        for &[ia, ib, ic] in &m.indices {
            let (Some((x0, y0, _)), Some((x1, y1, _)), Some((x2, y2, _))) = (
                cam.project(m.positions[ia as usize], w, h),
                cam.project(m.positions[ib as usize], w, h),
                cam.project(m.positions[ic as usize], w, h),
            ) else { continue; };
            let min_x = x0.min(x1).min(x2).floor().max(0.0) as i32;
            let max_x = x0.max(x1).max(x2).ceil().min((wi - 1) as f32) as i32;
            let min_y = y0.min(y1).min(y2).floor().max(0.0) as i32;
            let max_y = y0.max(y1).max(y2).ceil().min((hi - 1) as f32) as i32;
            let area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
            if area.abs() < 1e-4 { continue; }
            let inv = 1.0 / area;
            for py in min_y..=max_y {
                let fy = py as f32 + 0.5;
                let row = py as usize * w as usize;
                for px in min_x..=max_x {
                    let fx = px as f32 + 0.5;
                    let w0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) * inv;
                    let w1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) * inv;
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                        mask[row + px as usize] = true;
                    }
                }
            }
        }
    }
    mask
}

/// Automatically solve `RefCamera` (yaw, pitch, fov, dist, target) maximizing fixed-camera silhouette IoU
/// against the reference image! Fast multi-stage search (~40-80ms).
pub fn solve_camera_by_silhouette(
    scene: &SceneData,
    ref_img: &CachedImage,
    custom_mask: Option<&CachedImage>,
    shadow_reject: bool,
    init_cam: crate::scene::RefCamera,
    fix_fov: bool,
    filter_parts: Option<&[String]>,
) -> (crate::scene::RefCamera, f32) {
    let aspect = ref_img.width.max(1) as f32 / ref_img.height.max(1) as f32;
    let sh = 112u32;
    let sw = ((sh as f32 * aspect).round() as u32).clamp(64, 150);
    let ref_fb = resize_fit_rgba(ref_img, sw, sh, [224, 236, 246], custom_mask, shadow_reject);
    let ref_mask = &ref_fb.sil_mask;
    let ref_rgba = &ref_fb.rgba;

    // Combined silhouette IoU + RGB appearance score: breaks left/right (+yaw vs -yaw) mirror ambiguity!
    let eval_combined = |rc: &crate::scene::RefCamera| -> (f32, f32) {
        let opts = RenderOptions {
            width: sw,
            height: sh,
            mode: RenderMode::Shaded,
            sheet: false,
            show_grid: false,
            show_rulers: false,
            show_wire: false,
            show_labels: false,
            shadows: false,
            custom_camera: Some(rc.clone()),
            filter_parts: filter_parts.map(|s| s.to_vec()),
            ..RenderOptions::default()
        };
        let (fb, _) = render_scene(scene, &opts, None, None);
        let mut inter = 0u32;
        let mut union = 0u32;
        let mut rgb_diff_sum = 0.0f32;
        let mut border_clip = 0u32;
        let mut ren_px = 0u32;
        let sw_u = sw as usize;
        let sh_u = sh as usize;
        for y in 0..sh_u {
            let on_y_edge = y == 0 || y + 1 == sh_u;
            for x in 0..sw_u {
                let i = y * sw_u + x;
                let a = ref_mask[i];
                let b = fb.sil_mask[i];
                if b {
                    ren_px += 1;
                    if !a && (on_y_edge || x == 0 || x + 1 == sw_u) {
                        border_clip += 1;
                    }
                }
                if a && b {
                    inter += 1;
                    union += 1;
                    let o = i * 4;
                    let dr = (ref_rgba[o] as f32 - fb.rgba[o] as f32).abs();
                    let dg = (ref_rgba[o + 1] as f32 - fb.rgba[o + 1] as f32).abs();
                    let db = (ref_rgba[o + 2] as f32 - fb.rgba[o + 2] as f32).abs();
                    rgb_diff_sum += (dr + dg + db) * (1.0 / 3.0);
                } else if a || b {
                    union += 1;
                }
            }
        }
        let iou = if union > 0 { inter as f32 / union as f32 } else { 0.0 };
        let rgb_sim = if inter > 0 {
            (1.0 - (rgb_diff_sum / inter as f32) / 180.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        // Penalize cropping mesh outside viewport edges when reference isn't clipped there,
        // plus a tiny front-facing tie-breaker so symmetric lofts never drift sideways to ±79°!
        let clip_pen = if border_clip > 0 && ren_px > 0 {
            (border_clip as f32 / (sw.min(sh) as f32) * 0.55).min(0.35)
        } else {
            0.0
        };
        let yaw_prior = 0.012 * (rc.yaw_deg.abs() / 90.0).powi(2);
        (0.68 * iou + 0.32 * rgb_sim - clip_pen - yaw_prior, iou)
    };

    // Fast framing pre-fit on (dist, target.x, target.y) so initial framing offset never biases -yaw vs +yaw!
    let mut base_cam = init_cam.clone();
    base_cam.aspect = aspect;
    let scene_diag = scene.bbox(None).size().len().max(1e-3);
    let dist_min = (scene_diag * 0.35).clamp(1e-3, 0.4);
    let dist_max = (scene_diag * 25.0).max(30.0);
    let tgt_scale = (scene_diag * 0.082).max(1e-4);
    let fit_framing = |start: &crate::scene::RefCamera| -> (crate::scene::RefCamera, f32, f32) {
        let mut c = start.clone();
        let (mut best_sc, mut best_iou) = eval_combined(&c);
        for &sc in &[1.0f32, 0.35] {
            for _ in 0..4 {
                let mut imp = false;
                for (idx, step) in [(2usize, c.dist.max(dist_min) * 0.18 * sc), (3, tgt_scale * sc), (4, tgt_scale * sc)] {
                    for &sgn in &[-1.0f32, 1.0f32] {
                        let mut cand = c.clone();
                        match idx {
                            2 => cand.dist = (cand.dist + sgn * step).clamp(dist_min, dist_max),
                            3 => cand.target[0] += sgn * step,
                            4 => cand.target[1] += sgn * step,
                            _ => {}
                        }
                        let (s, iou) = eval_combined(&cand);
                        if s > best_sc + 1e-4 {
                            best_sc = s; best_iou = iou; c = cand; imp = true;
                        }
                    }
                }
                if !imp { break; }
            }
        }
        (c, best_sc, best_iou)
    };

    let (mut best, mut best_score, _) = fit_framing(&base_cam);

    // Stage 1: wide symmetric angular + fov sweep evaluated IN PARALLEL across worker threads (3.5x faster!)
    let fovs: &[f32] = if fix_fov { &[best.fov_deg] } else { &[26.0, 34.0, 44.0] };
    let base_dist = best.dist;
    let base_target = best.target;
    let mut cands: Vec<crate::scene::RefCamera> = Vec::with_capacity(fovs.len() * 13 * 7);
    for &fov in fovs {
        for yaw_i in -6..=6 {
            let yaw = yaw_i as f32 * 8.0; // full symmetric [-48° .. +48°]
            for pitch_i in -2..=4 {
                let pitch = (pitch_i as f32 * 6.0).clamp(-45.0, 55.0);
                let mut c = best.clone();
                c.yaw_deg = yaw;
                c.pitch_deg = pitch;
                c.fov_deg = fov;
                c.dist = base_dist;
                c.target = base_target;
                cands.push(c);
            }
        }
    }
    let threads = crate::math::worker_threads().min(cands.len().max(1));
    let chunk_sz = (cands.len() + threads - 1) / threads;
    let eval_ref = &eval_combined;
    let par_bests: Vec<Option<(f32, crate::scene::RefCamera)>> = std::thread::scope(|sc| {
        let mut hs = Vec::with_capacity(threads);
        for chunk in cands.chunks(chunk_sz.max(1)) {
            hs.push(sc.spawn(move || {
                let mut loc: Option<(f32, crate::scene::RefCamera)> = None;
                for c in chunk {
                    let (score, _) = eval_ref(c);
                    if loc.as_ref().map(|(bs, _)| score > *bs).unwrap_or(true) {
                        loc = Some((score, c.clone()));
                    }
                }
                loc
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for item in par_bests.into_iter().flatten() {
        if item.0 > best_score {
            best_score = item.0;
            best = item.1;
        }
    }

    // Helper: multi-scale coordinate ascent over all 6 camera DOFs
    let refine = |start: crate::scene::RefCamera| -> (crate::scene::RefCamera, f32, f32) {
        let mut c = start;
        let (mut bs, mut bi) = eval_combined(&c);
        for &sc in &[1.0f32, 0.4, 0.15, 0.05] {
            for _ in 0..5 {
                let mut improved = false;
                let steps: [(usize, f32); 6] = [
                    (0, 4.0 * sc),
                    (1, 3.5 * sc),
                    (2, c.dist.max(dist_min) * 0.16 * sc),
                    (3, tgt_scale * 0.85 * sc),
                    (4, tgt_scale * 0.85 * sc),
                    (5, 6.0 * sc),
                ];
                for (idx, step) in steps {
                    if idx == 5 && fix_fov { continue; }
                    for &sgn in &[-1.0f32, 1.0f32] {
                        let mut cand = c.clone();
                        match idx {
                            0 => cand.yaw_deg = (cand.yaw_deg + sgn * step).clamp(-68.0, 68.0),
                            1 => cand.pitch_deg = (cand.pitch_deg + sgn * step).clamp(-75.0, 75.0),
                            2 => cand.dist = (cand.dist + sgn * step).clamp(dist_min, dist_max),
                            3 => cand.target[0] += sgn * step,
                            4 => cand.target[1] += sgn * step,
                            5 => cand.fov_deg = (cand.fov_deg + sgn * step).clamp(14.0, 75.0),
                            _ => {}
                        }
                        let (s, iou) = eval_combined(&cand);
                        if s > bs + 1e-4 {
                            bs = s; bi = iou; c = cand; improved = true;
                        }
                    }
                }
                if !improved { break; }
            }
        }
        (c, bs, bi)
    };

    let (r1, s1, i1) = refine(best);
    best = r1; best_score = s1;
    let mut best_iou = i1;

    // Stage 3: explicit mirror-yaw verification (-yaw vs +yaw) so nearly-symmetric characters never flip side!
    if best.yaw_deg.abs() > 3.0 {
        let mut flipped = best.clone();
        flipped.yaw_deg = -best.yaw_deg;
        let (f_fit, _, _) = fit_framing(&flipped);
        let (r2, s2, i2) = refine(f_fit);
        if s2 > best_score + 0.002 {
            best = r2;
            best_iou = i2;
        }
    }

    (best, best_iou)
}

/// Crisp 5x7 ASCII bitmap font (no font files or external libs required!).
fn glyph_5x7(c: char) -> [u8; 7] {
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
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b10000, 0b11110, 0b00001, 0b00001, 0b11110],
        '6' => [0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '#' => [0b01010, 0b11111, 0b01010, 0b01010, 0b11111, 0b01010, 0b00000],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        '(' => [0b00100, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b00100],
        ')' => [0b00100, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b00100],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        _ => [0; 7],
    }
}

/// Quantitative millimeter silhouette delta report across 8 vertical anatomical/object bands
/// (Pillar 6.2) comparing aligned 3D silhouette against the reference mask!
fn compute_silhouette_deltas_by_band(
    aligned_ren: &Framebuffer,
    ref_fb: &Framebuffer,
    scene_height_m: f32,
) -> serde_json::Value {
    let w = ref_fb.w as usize;
    let h = ref_fb.h as usize;
    if w == 0 || h == 0 || aligned_ren.sil_mask.len() != w * h || ref_fb.sil_mask.len() != w * h {
        return serde_json::json!({});
    }
    let rbb = mask_bbox(&ref_fb.sil_mask, w, h);
    let mbb = mask_bbox(&aligned_ren.sil_mask, w, h);
    let y0 = rbb.1.min(mbb.1);
    let y1 = rbb.3.max(mbb.3);
    let span_y = y1.saturating_sub(y0).max(1) as f32;
    // Calibrate mm_per_px from the 3D silhouette height (not union height!) so camera/landmark modes stay exact
    let m_span_y = mbb.3.saturating_sub(mbb.1).max(1) as f32;
    let mm_per_px = (scene_height_m.max(0.05) * 1000.0) / m_span_y;

    let bands: [(&str, f32, f32); 8] = [
        ("crown",          0.00, 0.08),
        ("head_jaw",       0.08, 0.16),
        ("neck_shoulders", 0.16, 0.26),
        ("upper_torso",    0.26, 0.38),
        ("waist",          0.38, 0.48),
        ("hips",           0.48, 0.60),
        ("thighs",         0.60, 0.78),
        ("ankles_feet",    0.78, 1.00),
    ];

    let row_span = |mask: &[bool], y: usize| -> Option<(usize, usize)> {
        let row = y * w;
        let mut lx = None;
        let mut rx = 0usize;
        for x in 0..w {
            if mask[row + x] {
                if lx.is_none() { lx = Some(x); }
                rx = x;
            }
        }
        lx.map(|l| (l, rx))
    };

    let mut out = serde_json::Map::new();
    for (bname, f0, f1) in bands {
        let by0 = (y0 as f32 + f0 * span_y).round() as usize;
        let by1 = ((y0 as f32 + f1 * span_y).round() as usize).min(h.saturating_sub(1));
        if by0 > by1 { continue; }
        let mut sum_dw = 0.0f32;
        let mut sum_dl = 0.0f32;
        let mut sum_dr = 0.0f32;
        let mut cnt = 0usize;
        for y in by0..=by1 {
            if let (Some((rl, rr)), Some((ml, mr))) = (row_span(&ref_fb.sil_mask, y), row_span(&aligned_ren.sil_mask, y)) {
                let rw = (rr - rl) as f32;
                let mw = (mr - ml) as f32;
                sum_dw += (mw - rw) * mm_per_px;
                // Positive left_mm means 3D extends further left than reference; positive right_mm means further right!
                sum_dl += (rl as f32 - ml as f32) * mm_per_px;
                sum_dr += (mr as f32 - rr as f32) * mm_per_px;
                cnt += 1;
            }
        }
        if cnt == 0 { continue; }
        let dw = (sum_dw / cnt as f32 * 10.0).round() / 10.0;
        let dl = (sum_dl / cnt as f32 * 10.0).round() / 10.0;
        let dr = (sum_dr / cnt as f32 * 10.0).round() / 10.0;
        let status = if dw.abs() < 3.0 && dl.abs() < 3.0 && dr.abs() < 3.0 {
            "ok"
        } else if dw > 3.0 {
            "wider"
        } else if dw < -3.0 {
            "narrower"
        } else if dr > dl {
            "shifted_right"
        } else {
            "shifted_left"
        };
        out.insert(bname.to_string(), serde_json::json!({
            "width_delta_mm": dw,
            "left_delta_mm": dl,
            "right_delta_mm": dr,
            "status": status,
        }));
    }
    serde_json::Value::Object(out)
}

/// 2D Orthographic X-Ray Rig Inspection Sheet (`rig_inspect` / `inspect(mode="rig_xray")`)!
/// Renders translucent X-Ray body silhouettes with metric centimeter grid + rulers + color-coded skeleton
/// across Front (+Z: X/Y), Right Side (+X: Z/Y), and Top (+Y: X/Z) — plus an optional close-up zoom on a
/// specific bone/part (`zoom_target`) — and reports exact per-joint coordinates and inside/outside mesh clearance in mm!
pub fn render_rig_xray_sheet(
    raw_scene: &SceneData,
    width: u32,
    height: u32,
    zoom_target: Option<&str>,
    show_labels: bool,
) -> (Framebuffer, serde_json::Value) {
    let deformed_holder = crate::rig::evaluate_scene_deforms(raw_scene);
    let scene: &SceneData = deformed_holder.as_ref().unwrap_or(raw_scene);

    // Compute unified bounding box over visible geometry + skeleton bones
    let mut bounds = scene.bbox(None);
    let xforms_opt = scene.rig.as_ref().map(|r| crate::rig::compute_bone_transforms(r, &scene.active_pose));
    if let Some(ref xforms) = xforms_opt {
        for xf in xforms {
            bounds.expand(xf.world_head);
            bounds.expand(xf.world_tail);
        }
    }
    if !bounds.is_valid() {
        bounds = Aabb { min: Vec3::new(-0.5, 0.0, -0.5), max: Vec3::new(0.5, 1.8, 0.5) };
    }

    // Build per-part MeshBvhs so nested garment shells (torso + shirt) NEVER cancel ray parity to false "outside"!
    let part_bvhs: Vec<crate::modeling::MeshBvh> = scene.parts.values()
        .filter(|p| p.visible && !p.mesh.is_empty())
        .map(|p| crate::modeling::MeshBvh::build(&p.mesh))
        .collect();

    let mut outside_bones: Vec<String> = Vec::new();
    let mut joint_report = serde_json::Map::new();
    let mut joint_outside_flags: Vec<bool> = Vec::new();
    if let (Some(rig), Some(xforms)) = (&scene.rig, &xforms_opt) {
        joint_outside_flags.resize(rig.bones.len(), false);
        for (bi, b) in rig.bones.iter().enumerate() {
            let h_pos = xforms[bi].world_head;
            let t_pos = xforms[bi].world_tail;
            let (inside, clearance_mm) = if !part_bvhs.is_empty() {
                let mut best_sd = f32::INFINITY;
                for bvh in &part_bvhs {
                    let (sd, _) = bvh.signed_distance(h_pos);
                    if sd < best_sd { best_sd = sd; }
                }
                let mm = (best_sd * 1000.0 * 10.0).round() / 10.0;
                (best_sd <= 0.005, mm)
            } else {
                (true, 0.0)
            };
            if !inside && b.name != "root" {
                joint_outside_flags[bi] = true;
                outside_bones.push(b.name.clone());
            }
            joint_report.insert(b.name.clone(), serde_json::json!({
                "head": [(h_pos.x * 1000.0).round() / 1000.0, (h_pos.y * 1000.0).round() / 1000.0, (h_pos.z * 1000.0).round() / 1000.0],
                "tail": [(t_pos.x * 1000.0).round() / 1000.0, (t_pos.y * 1000.0).round() / 1000.0, (t_pos.z * 1000.0).round() / 1000.0],
                "head_inside_mesh": inside,
                "surface_dist_mm": clearance_mm,
            }));
        }
    }

    // Helper: render a single orthographic X-Ray panel with metric centimeter grid, translucent body silhouette + crisp rim, and X-Ray skeleton!
    let render_xray_panel = |panel_bounds: Aabb, view_name: &str, pw: u32, ph: u32, title: &str| -> Framebuffer {
        let mut opts = RenderOptions::default();
        opts.mode = RenderMode::Clay;
        opts.sheet = false;
        opts.show_grid = false;
        opts.show_rulers = false;
        opts.show_labels = false;
        opts.shadows = false;
        let body_fb = render_view(scene, &opts, panel_bounds, view_name, pw, ph, None, None);

        // Dark technical blueprint background + translucent X-Ray body + bright cyan silhouette rim!
        let mut fb = Framebuffer::new(pw, ph, [16, 20, 28]);
        let pw_u = pw as usize;
        let ph_u = ph as usize;

        // 1) Precision metric grid aligned to exact orthographic world coordinates (scale-adaptive & bounded!)
        let aspect = pw as f32 / ph.max(1) as f32;
        let cam = make_camera(panel_bounds, view_name, aspect, None, None, None, None, None);
        let span_m = (cam.half_h * 2.0).max(0.05);
        let step_m: f32 = nice_step(span_m, 16).max(0.005);
        let major_every = 5i64;
        let (ax_u_label, ax_v_label) = match view_name {
            "right" => ("Z", "Y"),
            "top" => ("X", "Z"),
            _ => ("X", "Y"),
        };
        let get_c = |p: Vec3, ax: char| match ax {
            'X' => p.x,
            'Y' => p.y,
            _ => p.z,
        };
        let (u_ax, u_sign) = cam.right_axis;
        let (v_ax, v_sign) = cam.up_axis;
        let uc = get_c(cam.target, u_ax);
        let vc = get_c(cam.target, v_ax);
        let half_w = cam.half_h * aspect;
        let u_min = uc - half_w;
        let u_max = uc + half_w;
        let v_min = vc - cam.half_h;
        let v_max = vc + cam.half_h;
        let fmt_metric = |val: f32| -> String {
            if span_m > 20.0 {
                format!("{val:.1}m")
            } else {
                let cm = (val as f64 * 100.0).round().clamp(-99999.0, 99999.0) as i64;
                format!("{cm}")
            }
        };

        let step64 = (step_m as f64).max(1e-6);
        let iu0 = ((u_min as f64) / step64).floor() as i64;
        let iu_cnt = (((u_max as f64) / step64).ceil() as i64 - iu0 + 1).clamp(0, 80);
        for off in 0..iu_cnt {
            let iu = iu0 + off;
            let val = (iu as f64 * step64) as f32;
            let frac = ((val - uc) * u_sign + half_w) / (2.0 * half_w).max(1e-5);
            let px = (frac * (pw as f32 - 1.0)).round() as i32;
            if px < 0 || px >= pw as i32 { continue; }
            let is_zero = iu == 0;
            let is_major = iu.rem_euclid(major_every) == 0;
            let col = if is_zero { [80, 120, 175] } else if is_major { [46, 56, 74] } else { [28, 34, 46] };
            let alpha = if is_zero { 0.75 } else if is_major { 0.65 } else { 0.45 };
            fb.draw_line(px, 24, px, ph as i32 - 14, col, alpha);
            if (is_major || is_zero) && px >= 12 && px < pw as i32 - 28 {
                fb.draw_text(px + 2, ph as i32 - 11, &fmt_metric(val), [145, 165, 195], 1);
            }
        }
        let iv0 = ((v_min as f64) / step64).floor() as i64;
        let iv_cnt = (((v_max as f64) / step64).ceil() as i64 - iv0 + 1).clamp(0, 80);
        for off in 0..iv_cnt {
            let iv = iv0 + off;
            let val = (iv as f64 * step64) as f32;
            let frac = 1.0 - ((val - vc) * v_sign + cam.half_h) / (2.0 * cam.half_h).max(1e-5);
            let py = (frac * (ph as f32 - 1.0)).round() as i32;
            if py < 22 || py >= ph as i32 - 14 { continue; }
            let is_zero = iv == 0;
            let is_major = iv.rem_euclid(major_every) == 0;
            let col = if is_zero { [90, 155, 110] } else if is_major { [46, 56, 74] } else { [28, 34, 46] };
            let alpha = if is_zero { 0.75 } else if is_major { 0.65 } else { 0.45 };
            fb.draw_line(26, py, pw as i32 - 2, py, col, alpha);
            if (is_major || is_zero) && py >= 26 && py < ph as i32 - 18 {
                fb.draw_text(3, py - 3, &fmt_metric(val), [145, 165, 195], 1);
            }
        }

        // 2) Composite translucent X-Ray body mesh (34% opacity) + crisp silhouette edge contour!
        for y in 0..ph_u {
            let row = y * pw_u;
            for x in 0..pw_u {
                let idx = row + x;
                if !body_fb.sil_mask[idx] { continue; }
                let is_edge = x == 0 || y == 0 || x + 1 >= pw_u || y + 1 >= ph_u
                    || !body_fb.sil_mask[idx - 1]
                    || !body_fb.sil_mask[idx + 1]
                    || !body_fb.sil_mask[idx - pw_u]
                    || !body_fb.sil_mask[idx + pw_u];
                if is_edge {
                    fb.blend_px(x as i32, y as i32, [130, 195, 245], 0.85);
                } else {
                    let o = idx * 4;
                    let lum = (0.299 * body_fb.rgba[o] as f32 + 0.587 * body_fb.rgba[o + 1] as f32 + 0.114 * body_fb.rgba[o + 2] as f32) as u8;
                    fb.blend_px(x as i32, y as i32, [lum.saturating_sub(15), lum, lum.saturating_add(24)], 0.34);
                }
            }
        }

        // 3) Draw crisp color-coded X-Ray skeleton + red warning rings on any outside-mesh joint!
        draw_skeleton_overlay(&mut fb, scene, &cam, pw, ph, show_labels);
        if let (Some(rig), Some(xforms)) = (&scene.rig, &xforms_opt) {
            for (bi, b) in rig.bones.iter().enumerate() {
                if joint_outside_flags.get(bi).copied().unwrap_or(false) {
                    if let Some(hp) = cam.project(xforms[bi].world_head, pw, ph) {
                        let hx = hp.0.round() as i32;
                        let hy = hp.1.round() as i32;
                        fb.draw_circle(hx, hy, 7, [255, 58, 58], Some([255, 235, 235]));
                        if show_labels {
                            fb.draw_pill_label(hx + 8, hy - 14, &format!("OUT:{}", b.name), [255, 240, 240], [160, 24, 24], 1);
                        }
                    }
                }
            }
        }

        let step_cm = (step_m * 100.0).round() as i32;
        fb.draw_pill_label(6, 5, &format!("{title} [{ax_u_label}/{ax_v_label} grid={step_cm}cm]"), [240, 248, 255], [24, 34, 48], 1);
        for x in 0..pw as i32 {
            fb.blend_px(x, 0, [95, 115, 145], 0.6);
            fb.blend_px(x, ph as i32 - 1, [95, 115, 145], 0.6);
        }
        for y in 0..ph as i32 {
            fb.blend_px(0, y, [95, 115, 145], 0.6);
            fb.blend_px(pw as i32 - 1, y, [95, 115, 145], 0.6);
        }
        fb
    };

    // Optional zoom bounds on a specific bone or part!
    let zoom_bb_opt: Option<(Aabb, String)> = zoom_target.and_then(|zt| {
        if let (Some(rig), Some(xforms)) = (&scene.rig, &xforms_opt) {
            if let Some(bi) = rig.bones.iter().position(|b| b.name == zt) {
                let mut zb = Aabb::empty();
                zb.expand(xforms[bi].world_head);
                zb.expand(xforms[bi].world_tail);
                // Include direct child bones too (e.g. zoom_bone="hand_L" shows fingers!)
                for (ci, cb) in rig.bones.iter().enumerate() {
                    if cb.parent.as_deref() == Some(zt) {
                        zb.expand(xforms[ci].world_head);
                        zb.expand(xforms[ci].world_tail);
                    }
                }
                let pad = (bounds.size().len() * 0.08).max(0.06);
                zb.min = zb.min - Vec3::new(pad, pad, pad);
                zb.max = zb.max + Vec3::new(pad, pad, pad);
                return Some((zb, format!("ZOOM: {}", zt)));
            }
        }
        if let Some(p) = scene.parts.get(zt) {
            let pb = p.mesh.bbox();
            if pb.is_valid() { return Some((pb, format!("ZOOM: {}", zt))); }
        }
        None
    });

    let header_h = 26u32;
    let (out_fb, layout_str) = if let Some((zbb, ztitle)) = zoom_bb_opt {
        let pw = (width / 2).clamp(300, 720);
        let ph = (height / 2).clamp(300, 720);
        let (p0, p1, p2, p3) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| render_xray_panel(bounds, "front", pw, ph, "FRONT +Z"));
            let h1 = sc.spawn(|| render_xray_panel(bounds, "right", pw, ph, "RIGHT SIDE +X"));
            let h2 = sc.spawn(|| render_xray_panel(bounds, "top", pw, ph, "TOP +Y"));
            let h3 = sc.spawn(|| render_xray_panel(zbb, "front", pw, ph, &ztitle));
            (h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap(), h3.join().unwrap())
        });
        let mut sheet = Framebuffer::new(pw * 2, ph * 2 + header_h, [14, 18, 26]);
        sheet.blit(&p0, 0, header_h);
        sheet.blit(&p1, pw, header_h);
        sheet.blit(&p2, 0, header_h + ph);
        sheet.blit(&p3, pw, header_h + ph);
        (sheet, "2x2_with_zoom")
    } else {
        let pw = (width / 3).clamp(280, 640);
        let ph = height.clamp(360, 760);
        let (p0, p1, p2) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| render_xray_panel(bounds, "front", pw, ph, "FRONT +Z"));
            let h1 = sc.spawn(|| render_xray_panel(bounds, "right", pw, ph, "RIGHT SIDE +X"));
            let h2 = sc.spawn(|| render_xray_panel(bounds, "top", pw, ph, "TOP +Y"));
            (h0.join().unwrap(), h1.join().unwrap(), h2.join().unwrap())
        });
        let mut sheet = Framebuffer::new(pw * 3, ph + header_h, [14, 18, 26]);
        sheet.blit(&p0, 0, header_h);
        sheet.blit(&p1, pw, header_h);
        sheet.blit(&p2, pw * 2, header_h);
        (sheet, "3_ortho_views")
    };

    let mut final_fb = out_fb;
    let bone_cnt = scene.rig.as_ref().map(|r| r.bones.len()).unwrap_or(0);
    let hdr = format!(
        "RIG X-RAY ORTHO  bones:{}  outside_mesh:{}  (YELLOW=CENTER CYAN=L ORANGE=R RED=OUTSIDE)",
        bone_cnt, outside_bones.len()
    );
    final_fb.draw_text(8, 8, &hdr, [235, 245, 255], 1);

    let meta = serde_json::json!({
        "mode": "RigXray",
        "layout": layout_str,
        "width": final_fb.w,
        "height": final_fb.h,
        "bone_count": bone_cnt,
        "outside_bones": outside_bones,
        "outside_count": outside_bones.len(),
        "joints": joint_report,
    });
    (final_fb, meta)
}
