use crate::math::{Aabb, Vec3};
use crate::mesh::Mesh;
use crate::sculpt::{LatticeCage, SurfaceHandle, compute_surface_handles};
use crate::sdf::SdfStack;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::Arc;

/// Embedded PBR image texture stored compactly as base64 PNG/JPEG in `.karv.json`
/// and cached as decoded RGBA8 inside an `Arc` so scene clones (undo/redo/snapshots) are O(1)!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmbeddedTexture {
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub mime_type: String,
    #[serde(default)]
    pub data_b64: String,
    #[serde(skip)]
    pub rgba: Arc<Vec<u8>>,
}

impl EmbeddedTexture {
    pub fn from_encoded_bytes(bytes: &[u8], mime_hint: &str) -> Result<Self, String> {
        let (w, h, rgba) = crate::io::decode_image_bytes(bytes, mime_hint)?;
        let mime = if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
            "image/png".to_string()
        } else if bytes.starts_with(&[0xFF, 0xD8]) {
            "image/jpeg".to_string()
        } else if !mime_hint.is_empty() {
            mime_hint.to_string()
        } else {
            "image/png".to_string()
        };
        Ok(Self {
            width: w,
            height: h,
            mime_type: mime,
            data_b64: crate::io::base64_encode(bytes),
            rgba: Arc::new(rgba),
        })
    }

    pub fn ensure_decoded(&mut self) {
        let need = (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(4);
        if self.rgba.len() == need && need > 0 {
            return;
        }
        if self.data_b64.is_empty() {
            return;
        }
        if let Ok(bytes) = crate::io::base64_decode(&self.data_b64) {
            if let Ok((w, h, rgba)) = crate::io::decode_image_bytes(&bytes, &self.mime_type) {
                self.width = w;
                self.height = h;
                self.rgba = Arc::new(rgba);
            }
        }
    }

    pub fn encoded_bytes(&self) -> Option<Vec<u8>> {
        if !self.data_b64.is_empty() {
            if let Ok(b) = crate::io::base64_decode(&self.data_b64) {
                return Some(b);
            }
        }
        if !self.rgba.is_empty() && self.width > 0 && self.height > 0 {
            return crate::io::encode_png_bytes(self.width, self.height, &self.rgba).ok();
        }
        None
    }

    /// Bilinear RGBA sample `[0..1]` with glTF repeat wrapping (`u, v` in `[0, 1]`, top-left origin).
    #[inline]
    pub fn sample_bilinear(&self, u: f32, v: f32) -> [f32; 4] {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 || self.rgba.len() < w * h * 4 || !u.is_finite() || !v.is_finite() {
            return [1.0, 1.0, 1.0, 1.0];
        }
        let uf = u.rem_euclid(1.0) * w as f32 - 0.5;
        let vf = v.rem_euclid(1.0) * h as f32 - 0.5;
        let x0 = (uf.floor() as isize).rem_euclid(w as isize) as usize;
        let y0 = (vf.floor() as isize).rem_euclid(h as isize) as usize;
        let x1 = (x0 + 1) % w;
        let y1 = (y0 + 1) % h;
        let tx = uf - uf.floor();
        let ty = vf - vf.floor();
        let px = &self.rgba;
        let i00 = (y0 * w + x0) * 4;
        let i10 = (y0 * w + x1) * 4;
        let i01 = (y1 * w + x0) * 4;
        let i11 = (y1 * w + x1) * 4;
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        const INV255: f32 = 1.0 / 255.0;
        [
            (px[i00] as f32 * w00 + px[i10] as f32 * w10 + px[i01] as f32 * w01 + px[i11] as f32 * w11) * INV255,
            (px[i00 + 1] as f32 * w00 + px[i10 + 1] as f32 * w10 + px[i01 + 1] as f32 * w01 + px[i11 + 1] as f32 * w11) * INV255,
            (px[i00 + 2] as f32 * w00 + px[i10 + 2] as f32 * w10 + px[i01 + 2] as f32 * w01 + px[i11 + 2] as f32 * w11) * INV255,
            (px[i00 + 3] as f32 * w00 + px[i10 + 3] as f32 * w10 + px[i01 + 3] as f32 * w01 + px[i11 + 3] as f32 * w11) * INV255,
        ]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Material {
    #[serde(default = "default_mat_preset")]
    pub preset: String,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default)]
    pub emissive: [f32; 3],
    #[serde(default)]
    pub emissive_strength: f32,
    #[serde(default = "default_opacity")]
    pub opacity: f32,
    #[serde(default = "default_ior")]
    pub ior: f32,
    #[serde(default)]
    pub clearcoat: f32,
    #[serde(default = "default_cc_rough")]
    pub clearcoat_roughness: f32,
    #[serde(default)]
    pub subsurface: f32,
    #[serde(default = "default_sss_color")]
    pub subsurface_color: [f32; 3],
    #[serde(default)]
    pub sheen: f32,
    /// Specular anisotropy in [-1..1] (0 = isotropic; >0 elongates highlight perpendicular to UV tangent: hair, silk, brushed metal)
    #[serde(default)]
    pub anisotropy: f32,
    /// Anisotropy tangent rotation in degrees (0..360)
    #[serde(default)]
    pub anisotropy_rotation: f32,
    /// Procedural 3D micro-detail normal/bump map: ""|"none"|"skin_pores"|"fabric_weave"|"leather_grain"|"wood_grain"|"brushed_metal"|"concrete"|"rock"|"carbon_fiber"|"asphalt"|"brick"|"water_ripples"|"scales"
    #[serde(default)]
    pub bump_type: String,
    #[serde(default = "default_bump_scale")]
    pub bump_scale: f32,
    #[serde(default)]
    pub bump_strength: f32,
    /// Procedural micro-roughness breakup (0..0.5) so real-world surfaces never look uniformly plastic
    #[serde(default)]
    pub roughness_var: f32,
    #[serde(default = "default_true")]
    pub double_sided: bool,
    /// Optional embedded texture keys in `SceneData.textures` (preserved across import/render/export!)
    #[serde(default)]
    pub albedo_tex: Option<String>,
    #[serde(default)]
    pub mr_tex: Option<String>,
    #[serde(default)]
    pub normal_tex: Option<String>,
    #[serde(default = "default_one")]
    pub normal_scale: f32,
    #[serde(default)]
    pub emissive_tex: Option<String>,
    /// glTF 2.0 alpha mode: "OPAQUE" | "MASK" | "BLEND"
    #[serde(default = "default_alpha_mode")]
    pub alpha_mode: String,
    #[serde(default = "default_alpha_cutoff")]
    pub alpha_cutoff: f32,
}

fn default_mat_preset() -> String { "default".into() }
fn default_roughness() -> f32 { 0.72 }
fn default_cc_rough() -> f32 { 0.08 }
fn default_sss_color() -> [f32; 3] { [0.92, 0.34, 0.22] }
fn default_bump_scale() -> f32 { 18.0 }
fn default_opacity() -> f32 { 1.0 }
fn default_one() -> f32 { 1.0 }
fn default_ior() -> f32 { 1.5 }
fn default_true() -> bool { true }
fn default_alpha_mode() -> String { "OPAQUE".into() }
fn default_alpha_cutoff() -> f32 { 0.5 }

impl Default for Material {
    fn default() -> Self {
        Self {
            preset: "default".into(),
            metallic: 0.02,
            roughness: 0.72,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            opacity: 1.0,
            ior: 1.5,
            clearcoat: 0.0,
            clearcoat_roughness: 0.08,
            subsurface: 0.0,
            subsurface_color: default_sss_color(),
            sheen: 0.0,
            anisotropy: 0.0,
            anisotropy_rotation: 0.0,
            bump_type: String::new(),
            bump_scale: 18.0,
            bump_strength: 0.0,
            roughness_var: 0.0,
            double_sided: true,
            albedo_tex: None,
            mr_tex: None,
            normal_tex: None,
            normal_scale: 1.0,
            emissive_tex: None,
            alpha_mode: "OPAQUE".into(),
            alpha_cutoff: 0.5,
        }
    }
}

impl Material {
    pub fn is_valid_preset(name: &str) -> bool {
        matches!(
            name.trim().to_ascii_lowercase().as_str(),
            "default" | "matte" | "clay" | "chalk" | "metal" | "iron" | "brushed_metal" | "brushed_steel"
            | "steel" | "silver" | "aluminum" | "chrome" | "mirror" | "gold" | "brass" | "bronze" | "copper"
            | "car_paint" | "metallic_paint" | "carbon_fiber" | "fabric" | "cloth" | "cotton" | "denim" | "canvas"
            | "fur" | "wool" | "fleece" | "velvet" | "silk" | "satin" | "leather" | "skin" | "realistic_skin" | "hair"
            | "wax" | "marble" | "jade" | "plastic" | "vinyl" | "painted" | "porcelain" | "ceramic" | "rubber" | "tire" | "wood" | "bark"
            | "stone" | "rock" | "dirt" | "concrete" | "asphalt" | "wet_asphalt" | "brick"
            | "foliage" | "grass" | "leaf" | "glass" | "lens" | "water" | "gem" | "crystal"
            | "eye" | "glossy" | "emissive" | "glow" | "neon"
        )
    }

    pub fn preset_default_color(name: &str) -> Option<[f32; 3]> {
        match name.trim().to_ascii_lowercase().as_str() {
            "gold" => Some([0.96, 0.78, 0.30]),
            "brass" => Some([0.85, 0.70, 0.34]),
            "bronze" => Some([0.74, 0.48, 0.25]),
            "copper" => Some([0.90, 0.50, 0.34]),
            "chrome" | "mirror" | "silver" => Some([0.88, 0.90, 0.93]),
            "steel" | "aluminum" | "brushed_metal" | "brushed_steel" => Some([0.74, 0.77, 0.81]),
            "iron" | "metal" => Some([0.56, 0.58, 0.62]),
            "wood" | "bark" => Some([0.55, 0.36, 0.22]),
            "leather" => Some([0.38, 0.24, 0.15]),
            "brick" => Some([0.66, 0.28, 0.21]),
            "stone" | "rock" | "concrete" => Some([0.52, 0.53, 0.55]),
            "asphalt" | "wet_asphalt" | "tire" | "rubber" => Some([0.16, 0.17, 0.19]),
            "water" => Some([0.18, 0.54, 0.74]),
            "glass" | "lens" => Some([0.86, 0.94, 0.98]),
            "gem" | "crystal" => Some([0.28, 0.80, 0.92]),
            "carbon_fiber" | "carbon" => Some([0.11, 0.12, 0.14]),
            "foliage" | "grass" | "leaf" => Some([0.34, 0.64, 0.26]),
            "skin" | "realistic_skin" => Some([0.92, 0.74, 0.62]),
            "wax" => Some([0.94, 0.89, 0.78]),
            "marble" => Some([0.92, 0.91, 0.89]),
            "jade" => Some([0.26, 0.68, 0.44]),
            "silk" | "satin" => Some([0.78, 0.74, 0.88]),
            _ => None,
        }
    }

    pub fn from_preset(name: &str) -> Self {
        let mut m = Self::default();
        let key = name.trim().to_ascii_lowercase();
        m.preset = if key.is_empty() { "default".into() } else { key.clone() };
        match key.as_str() {
            "matte" | "clay" | "chalk" => {
                m.metallic = 0.0; m.roughness = 0.90;
            }
            "metal" | "iron" => {
                m.metallic = 0.92; m.roughness = 0.28;
            }
            "brushed_metal" | "brushed_steel" => {
                m.metallic = 0.92; m.roughness = 0.30; m.anisotropy = 0.62; m.bump_type = "brushed_metal".into(); m.bump_scale = 36.0; m.bump_strength = 0.22; m.roughness_var = 0.08;
            }
            "steel" | "silver" | "aluminum" => {
                m.metallic = 0.95; m.roughness = 0.22;
            }
            "chrome" | "mirror" => {
                m.metallic = 1.0; m.roughness = 0.05; m.clearcoat = 0.35; m.clearcoat_roughness = 0.03;
            }
            "gold" => {
                m.metallic = 0.96; m.roughness = 0.20;
            }
            "brass" | "bronze" | "copper" => {
                m.metallic = 0.90; m.roughness = 0.30;
            }
            "car_paint" => {
                m.metallic = 0.45; m.roughness = 0.22; m.clearcoat = 1.0; m.clearcoat_roughness = 0.04;
            }
            "metallic_paint" => {
                m.metallic = 0.72; m.roughness = 0.26; m.clearcoat = 0.95; m.clearcoat_roughness = 0.05;
            }
            "carbon_fiber" => {
                m.metallic = 0.22; m.roughness = 0.28; m.clearcoat = 0.85; m.clearcoat_roughness = 0.06;
                m.bump_type = "carbon_fiber".into(); m.bump_scale = 42.0; m.bump_strength = 0.34;
            }
            "fabric" | "cloth" | "cotton" | "denim" | "canvas" => {
                m.metallic = 0.0; m.roughness = 0.88; m.sheen = 0.48;
                m.bump_type = "fabric_weave".into(); m.bump_scale = 48.0; m.bump_strength = 0.24; m.roughness_var = 0.08;
            }
            "fur" | "wool" | "fleece" | "velvet" => {
                m.metallic = 0.0; m.roughness = 0.94; m.sheen = 0.72; m.subsurface = 0.18; m.subsurface_color = [0.72, 0.72, 0.72];
            }
            "silk" | "satin" => {
                m.metallic = 0.05; m.roughness = 0.36; m.sheen = 0.55; m.anisotropy = 0.55;
            }
            "leather" => {
                m.metallic = 0.0; m.roughness = 0.52; m.sheen = 0.15; m.clearcoat = 0.12;
                m.bump_type = "leather_grain".into(); m.bump_scale = 34.0; m.bump_strength = 0.26; m.roughness_var = 0.08;
            }
            "skin" => {
                m.metallic = 0.0; m.roughness = 0.54; m.subsurface = 0.55; m.subsurface_color = [0.95, 0.30, 0.18];
            }
            "realistic_skin" => {
                m.metallic = 0.0; m.roughness = 0.44; m.subsurface = 0.65; m.subsurface_color = [0.96, 0.28, 0.16];
                m.clearcoat = 0.12; m.clearcoat_roughness = 0.28;
                m.bump_type = "skin_pores".into(); m.bump_scale = 65.0; m.bump_strength = 0.14; m.roughness_var = 0.08;
            }
            "wax" => {
                m.metallic = 0.0; m.roughness = 0.42; m.subsurface = 0.78; m.subsurface_color = [0.96, 0.58, 0.22];
                m.clearcoat = 0.15; m.clearcoat_roughness = 0.24;
            }
            "marble" => {
                m.metallic = 0.0; m.roughness = 0.22; m.subsurface = 0.32; m.subsurface_color = [0.85, 0.72, 0.60];
                m.clearcoat = 0.45; m.clearcoat_roughness = 0.08;
            }
            "jade" => {
                m.metallic = 0.0; m.roughness = 0.18; m.subsurface = 0.68; m.subsurface_color = [0.18, 0.92, 0.45];
                m.clearcoat = 0.55; m.clearcoat_roughness = 0.06;
            }
            "hair" => {
                m.metallic = 0.0; m.roughness = 0.38; m.sheen = 0.32; m.anisotropy = 0.68;
            }
            "plastic" | "vinyl" | "painted" => {
                m.metallic = 0.0; m.roughness = 0.32; m.clearcoat = 0.28;
            }
            "porcelain" | "ceramic" => {
                m.metallic = 0.0; m.roughness = 0.14; m.clearcoat = 0.82; m.clearcoat_roughness = 0.05;
            }
            "rubber" => {
                m.metallic = 0.0; m.roughness = 0.78;
            }
            "tire" => {
                m.metallic = 0.0; m.roughness = 0.84; m.bump_type = "asphalt".into(); m.bump_scale = 52.0; m.bump_strength = 0.18; m.roughness_var = 0.10;
            }
            "wood" | "bark" => {
                m.metallic = 0.0; m.roughness = 0.68;
                m.bump_type = "wood_grain".into(); m.bump_scale = 18.0; m.bump_strength = 0.30; m.roughness_var = 0.10;
            }
            "stone" | "rock" | "dirt" => {
                m.metallic = 0.0; m.roughness = 0.86;
                m.bump_type = "rock".into(); m.bump_scale = 14.0; m.bump_strength = 0.38; m.roughness_var = 0.12;
            }
            "concrete" => {
                m.metallic = 0.0; m.roughness = 0.86; m.bump_type = "concrete".into(); m.bump_scale = 16.0; m.bump_strength = 0.38; m.roughness_var = 0.14;
            }
            "asphalt" => {
                m.metallic = 0.0; m.roughness = 0.88; m.bump_type = "asphalt".into(); m.bump_scale = 28.0; m.bump_strength = 0.46; m.roughness_var = 0.15;
            }
            "wet_asphalt" => {
                m.metallic = 0.0; m.roughness = 0.22; m.clearcoat = 0.78; m.clearcoat_roughness = 0.06;
                m.bump_type = "asphalt".into(); m.bump_scale = 28.0; m.bump_strength = 0.34; m.roughness_var = 0.24;
            }
            "brick" => {
                m.metallic = 0.0; m.roughness = 0.84; m.bump_type = "brick".into(); m.bump_scale = 12.0; m.bump_strength = 0.45; m.roughness_var = 0.10;
            }
            "foliage" | "grass" | "leaf" => {
                m.metallic = 0.0; m.roughness = 0.64; m.subsurface = 0.35; m.sheen = 0.15;
            }
            "glass" | "lens" => {
                m.metallic = 0.05; m.roughness = 0.05; m.opacity = 0.40; m.ior = 1.52; m.clearcoat = 0.90; m.clearcoat_roughness = 0.02;
            }
            "water" => {
                m.metallic = 0.02; m.roughness = 0.04; m.opacity = 0.36; m.ior = 1.333; m.clearcoat = 0.95; m.clearcoat_roughness = 0.02;
                m.bump_type = "water_ripples".into(); m.bump_scale = 14.0; m.bump_strength = 0.22;
            }
            "gem" | "crystal" => {
                m.metallic = 0.12; m.roughness = 0.06; m.opacity = 0.74; m.ior = 1.72; m.clearcoat = 0.92; m.clearcoat_roughness = 0.02;
            }
            "eye" | "glossy" => {
                m.metallic = 0.0; m.roughness = 0.10; m.clearcoat = 0.95; m.clearcoat_roughness = 0.03;
            }
            "emissive" | "glow" | "neon" => {
                m.metallic = 0.0; m.roughness = 0.35; m.emissive = [1.0, 1.0, 1.0]; m.emissive_strength = 1.8;
            }
            _ => {}
        }
        m
    }

    /// Returns true when this material should use Pre-Integrated Solid SSS (skin, wax, marble, jade,
    /// porcelain, fur/wool, or explicit solid meshes) rather than thin-walled backlit foliage transmission.
    pub fn uses_solid_sss(&self) -> bool {
        if self.subsurface <= 0.01 {
            return false;
        }
        let preset_lc = self.preset.trim().to_ascii_lowercase();
        let is_foliage_thin = self.alpha_mode == "MASK"
            || matches!(preset_lc.as_str(), "foliage" | "grass" | "leaf");
        if is_foliage_thin {
            return false;
        }
        let is_solid_preset = matches!(
            preset_lc.as_str(),
            "skin" | "realistic_skin" | "wax" | "marble" | "jade" | "porcelain" | "ceramic" | "fur" | "wool" | "fleece" | "velvet"
        );
        let custom_sss_col = (self.subsurface_color[0] - 0.92).abs() > 0.005
            || (self.subsurface_color[1] - 0.34).abs() > 0.005
            || (self.subsurface_color[2] - 0.22).abs() > 0.005;
        is_solid_preset || custom_sss_col || !self.double_sided
    }

    pub fn signature_key(&self) -> String {
        format!(
            "{}|{:.3}|{:.3}|{:.3},{:.3},{:.3}|{:.3}|{:.3}|{:.3}|{:.2}|{:.2}|{:.2}|{:.2},{:.2},{:.2}|{:.2}|{:.2}|{:.1}|{}|{:.2}|{:.2}|{:.2}|{}|{}|{}|{}|{:.2}|{}|{}|{:.3}",
            self.preset,
            self.metallic,
            self.roughness,
            self.emissive[0], self.emissive[1], self.emissive[2],
            self.emissive_strength,
            self.opacity,
            self.ior,
            self.clearcoat,
            self.clearcoat_roughness,
            self.subsurface,
            self.subsurface_color[0], self.subsurface_color[1], self.subsurface_color[2],
            self.sheen,
            self.anisotropy,
            self.anisotropy_rotation,
            self.bump_type,
            self.bump_scale,
            self.bump_strength,
            self.roughness_var,
            self.double_sided as u8,
            self.albedo_tex.as_deref().unwrap_or(""),
            self.mr_tex.as_deref().unwrap_or(""),
            self.normal_tex.as_deref().unwrap_or(""),
            self.normal_scale,
            self.emissive_tex.as_deref().unwrap_or(""),
            self.alpha_mode,
            self.alpha_cutoff,
        )
    }

    pub fn has_textures(&self) -> bool {
        self.albedo_tex.is_some()
            || self.mr_tex.is_some()
            || self.normal_tex.is_some()
            || self.emissive_tex.is_some()
    }

    pub fn clear_textures(&mut self) {
        if self.emissive_tex.is_some() {
            // glTF emissiveFactor is a multiplier for emissiveTexture; clearing it must not flood the mesh solid white!
            self.emissive = [0.0, 0.0, 0.0];
            self.emissive_strength = 0.0;
        }
        if self.alpha_mode == "MASK" {
            self.alpha_mode = "OPAQUE".into();
        }
        self.albedo_tex = None;
        self.mr_tex = None;
        self.normal_tex = None;
        self.emissive_tex = None;
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bone {
    pub name: String,
    #[serde(default)]
    pub parent: Option<String>,
    pub head: [f32; 3],
    pub tail: [f32; 3],
    #[serde(default)]
    pub roll_deg: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BonePose {
    #[serde(default)]
    pub rot_deg: [f32; 3],
    /// Optional exact SLERP'd unit quaternion `[x, y, z, w]` used by animation sampling (overrides `rot_deg` when present)
    #[serde(skip)]
    pub rot_quat: Option<[f32; 4]>,
    #[serde(default)]
    pub pos: [f32; 3],
    #[serde(default = "default_one3")]
    pub scale: [f32; 3],
}

impl Default for BonePose {
    fn default() -> Self {
        Self {
            rot_deg: [0.0; 3],
            rot_quat: None,
            pos: [0.0; 3],
            scale: [1.0; 3],
        }
    }
}

fn default_one3() -> [f32; 3] { [1.0, 1.0, 1.0] }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RigSocket {
    pub name: String,
    pub bone: String,
    /// Local offset from `bone.head` in rest-pose meters (exported directly as glTF child node `translation`)
    #[serde(default)]
    pub offset: [f32; 3],
    /// Local XYZ Euler rotation in degrees relative to `bone` (exported as glTF child node `rotation`)
    #[serde(default)]
    pub rot_deg: [f32; 3],
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RigData {
    pub bones: Vec<Bone>,
    /// Rigid binding: part_name -> bone_name (zero-weight rigid attachment for props, hair, goggles, boots)
    #[serde(default)]
    pub part_bindings: BTreeMap<String, String>,
    /// Optional metadata: parts that are intentionally floating (e.g. floating aviator hat)
    #[serde(default)]
    pub floating_parts: Vec<String>,
    /// Named attachment sockets parented to bones (weapons, shields, hats, torches — exported as glTF child nodes!)
    #[serde(default)]
    pub sockets: Vec<RigSocket>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Keyframe {
    pub time: f32,
    pub bone: String,
    #[serde(default)]
    pub rot_deg: [f32; 3],
    #[serde(default)]
    pub pos: Option<[f32; 3]>,
    #[serde(default)]
    pub scale: Option<[f32; 3]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AnimClip {
    pub name: String,
    pub duration: f32,
    #[serde(default = "default_fps")]
    pub fps: f32,
    #[serde(default = "default_true")]
    pub looping: bool,
    #[serde(default)]
    pub keyframes: Vec<Keyframe>,
}

fn default_fps() -> f32 { 24.0 }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UvRecipe {
    pub mode: String,
    #[serde(default = "default_one")]
    pub tile_size: f32,
    #[serde(default = "default_one")]
    pub scale_u: f32,
    #[serde(default = "default_one")]
    pub scale_v: f32,
    #[serde(default)]
    pub offset_u: f32,
    #[serde(default)]
    pub offset_v: f32,
    #[serde(default)]
    pub rotate_deg: f32,
    #[serde(default)]
    pub flip_u: bool,
    #[serde(default)]
    pub flip_v: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part {
    pub name: String,
    pub mesh: Mesh,
    pub visible: bool,
    #[serde(default)]
    pub locked: bool,
    #[serde(default)]
    pub tag: String,
    #[serde(default)]
    pub group: String,
    #[serde(default)]
    pub parent: String,
    #[serde(default)]
    pub material: Material,
    #[serde(default)]
    pub uv_recipe: Option<UvRecipe>,
    #[serde(default)]
    pub sdf: Option<SdfStack>,
    #[serde(default)]
    pub lattice: Option<LatticeCage>,
    #[serde(default)]
    pub handles: Vec<SurfaceHandle>,
}

impl Part {
    pub fn new(name: impl Into<String>, mesh: Mesh, tag: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            mesh,
            visible: true,
            locked: false,
            tag: tag.into(),
            group: String::new(),
            parent: String::new(),
            material: Material::default(),
            uv_recipe: None,
            sdf: None,
            lattice: None,
            handles: Vec::new(),
        }
    }

    pub fn refresh_handles(&mut self, count: usize) {
        self.handles = compute_surface_handles(&mut self.mesh, count);
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RefTrace {
    pub name: String,
    pub points: Vec<[f32; 2]>,
    #[serde(default)]
    pub closed: bool,
    #[serde(default = "default_trace_color")]
    pub color: String,
    #[serde(default)]
    pub verified: bool,
}

fn default_trace_color() -> String {
    "#00e5ff".into()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RefCamera {
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    #[serde(default = "default_fov")]
    pub fov_deg: f32,
    pub dist: f32,
    pub target: [f32; 3],
    #[serde(default)]
    pub ortho: bool,
    #[serde(default = "default_cam_aspect")]
    pub aspect: f32,
    #[serde(default)]
    pub ortho_half_h: f32,
}

fn default_fov() -> f32 { 34.0 }
fn default_cam_aspect() -> f32 { 0.75 }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneLight {
    pub name: String,
    /// "area" (rect softbox), "disk", "point" (sphere), "sun" (directional)
    #[serde(default = "default_light_kind")]
    pub kind: String,
    pub pos: [f32; 3],
    #[serde(default)]
    pub target: [f32; 3],
    #[serde(default = "default_one3")]
    pub color: [f32; 3],
    #[serde(default = "default_light_intensity")]
    pub intensity: f32,
    /// Width (area), diameter (disk/point), or angular radius in degrees (sun)
    #[serde(default = "default_light_size")]
    pub size: f32,
    /// Height for rect area lights (defaults to `size` when <= 0)
    #[serde(default)]
    pub height: f32,
    /// Whether glossy/camera rays can intersect the light emitter surface directly
    #[serde(default = "default_true")]
    pub visible: bool,
}

fn default_light_kind() -> String { "area".into() }
fn default_light_intensity() -> f32 { 12.0 }
fn default_light_size() -> f32 { 1.5 }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RenderEnvironment {
    #[serde(default)]
    pub env_top: Option<[f32; 3]>,
    #[serde(default)]
    pub env_bot: Option<[f32; 3]>,
    #[serde(default = "default_env_strength")]
    pub env_strength: f32,
    #[serde(default)]
    pub floor_enabled: Option<bool>,
    #[serde(default)]
    pub floor_y: Option<f32>,
    #[serde(default)]
    pub floor_color: Option<[f32; 3]>,
    #[serde(default)]
    pub floor_roughness: Option<f32>,
    #[serde(default)]
    pub floor_metallic: Option<f32>,
    #[serde(default = "default_env_strength")]
    pub exposure: f32,
    #[serde(default)]
    pub aperture: f32,
    #[serde(default)]
    pub focus_dist: f32,
}

fn default_env_strength() -> f32 { 1.0 }

impl Default for RenderEnvironment {
    fn default() -> Self {
        Self {
            env_top: None,
            env_bot: None,
            env_strength: 1.0,
            floor_enabled: None,
            floor_y: None,
            floor_color: None,
            floor_roughness: None,
            floor_metallic: None,
            exposure: 1.0,
            aperture: 0.0,
            focus_dist: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneData {
    pub name: String,
    pub parts: BTreeMap<String, Part>,
    #[serde(default)]
    pub lights: Vec<SceneLight>,
    #[serde(default)]
    pub environment: RenderEnvironment,
    #[serde(default = "default_ref_height")]
    pub ref_world_height: f32,
    #[serde(default)]
    pub ref_calib_crop: Option<[f32; 4]>,
    #[serde(default)]
    pub ref_center_x: Option<f32>,
    #[serde(default)]
    pub ref_unit_height: f32,
    #[serde(default)]
    pub ref_camera: Option<RefCamera>,
    #[serde(default)]
    pub ref_traces: BTreeMap<String, RefTrace>,
    #[serde(default)]
    pub reference_path: Option<String>,
    #[serde(default)]
    pub script_prelude: String,
    #[serde(default)]
    pub rig: Option<RigData>,
    #[serde(default)]
    pub active_pose: BTreeMap<String, BonePose>,
    #[serde(default)]
    pub animations: BTreeMap<String, AnimClip>,
    #[serde(default)]
    pub textures: BTreeMap<String, EmbeddedTexture>,
    #[serde(default)]
    pub materials: BTreeMap<String, Material>,
    #[serde(default)]
    pub material_colors: BTreeMap<String, [f32; 3]>,
    #[serde(default)]
    pub material_tex: BTreeMap<String, String>,
    #[serde(default)]
    pub vars: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub approved_parts: BTreeMap<String, f32>,
    #[serde(default)]
    pub plan_stages: Vec<String>,
    #[serde(default)]
    pub current_stage: usize,
    #[serde(default)]
    pub history: Vec<String>,
    #[serde(default)]
    pub revision: u64,
}

fn default_ref_height() -> f32 {
    2.0
}

impl SceneData {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            parts: BTreeMap::new(),
            lights: Vec::new(),
            environment: RenderEnvironment::default(),
            ref_world_height: 2.0,
            ref_calib_crop: None,
            ref_center_x: None,
            ref_unit_height: 0.0,
            ref_camera: None,
            ref_traces: BTreeMap::new(),
            reference_path: None,
            script_prelude: String::new(),
            rig: None,
            active_pose: BTreeMap::new(),
            animations: BTreeMap::new(),
            textures: BTreeMap::new(),
            materials: BTreeMap::new(),
            material_colors: BTreeMap::new(),
            material_tex: BTreeMap::new(),
            vars: BTreeMap::new(),
            approved_parts: BTreeMap::new(),
            plan_stages: vec![
                "1_measure_and_palette".into(),
                "2_primary_silhouette".into(),
                "3_key_features".into(),
                "4_secondary_forms".into(),
                "5_details_and_attachments".into(),
                "6_paint_studio_ao_and_360_qa".into(),
            ],
            current_stage: 0,
            history: Vec::new(),
            revision: 0,
        }
    }

    pub fn decode_textures(&mut self) {
        for tex in self.textures.values_mut() {
            tex.ensure_decoded();
        }
    }

    pub fn total_verts(&self) -> usize {
        self.parts.values().filter(|p| p.visible).map(|p| p.mesh.positions.len()).sum()
    }

    pub fn total_tris(&self) -> usize {
        self.parts.values().filter(|p| p.visible).map(|p| p.mesh.indices.len()).sum()
    }

    pub fn bbox(&self, only_part: Option<&str>) -> Aabb {
        let mut b = Aabb::empty();
        for (name, p) in &self.parts {
            if !p.visible {
                continue;
            }
            if let Some(only) = only_part {
                if name != only {
                    continue;
                }
            }
            b = b.union(&p.mesh.bbox());
        }
        if !b.is_valid() {
            Aabb {
                min: Vec3::new(-0.5, 0.0, -0.5),
                max: Vec3::new(0.5, 1.0, 0.5),
            }
        } else {
            b
        }
    }

    pub fn compute_part_stats(&self, part: &Part) -> serde_json::Value {
        let bb = part.mesh.bbox();
        let sz = bb.size();
        let c = bb.center();
        let avg_col = if part.mesh.colors.is_empty() {
            [0.7, 0.7, 0.7]
        } else {
            let mut s = [0.0f32; 3];
            for col in &part.mesh.colors {
                s[0] += col[0];
                s[1] += col[1];
                s[2] += col[2];
            }
            let n = part.mesh.colors.len() as f32;
            [s[0] / n, s[1] / n, s[2] / n]
        };
        serde_json::json!({
            "name": part.name,
            "tag": part.tag,
            "visible": part.visible,
            "verts": part.mesh.positions.len(),
            "tris": part.mesh.indices.len(),
            "flat": part.mesh.flat_shading,
            "bbox_min": [round3(bb.min.x), round3(bb.min.y), round3(bb.min.z)],
            "bbox_max": [round3(bb.max.x), round3(bb.max.y), round3(bb.max.z)],
            "center": [round3(c.x), round3(c.y), round3(c.z)],
            "size": [round3(sz.x), round3(sz.y), round3(sz.z)],
            "volume": round4(part.mesh.signed_volume().abs()),
            "avg_hex": format!("#{:02x}{:02x}{:02x}",
                (avg_col[0].clamp(0.0, 1.0) * 255.0) as u8,
                (avg_col[1].clamp(0.0, 1.0) * 255.0) as u8,
                (avg_col[2].clamp(0.0, 1.0) * 255.0) as u8),
            "has_sdf": part.sdf.is_some(),
            "sdf_nodes": part.sdf.as_ref().map(|s| s.nodes.len()).unwrap_or(0),
            "has_lattice": part.lattice.is_some(),
            "lattice_dims": part.lattice.as_ref().map(|l| l.dims),
            "handles": part.handles.len(),
        })
    }

    pub fn summary_json(&self) -> serde_json::Value {
        let bb = self.bbox(None);
        let sz = bb.size();
        let empty_parts: Vec<&str> = self
            .parts
            .values()
            .filter(|p| p.mesh.is_empty())
            .map(|p| p.name.as_str())
            .collect();
        let mut group_counts: BTreeMap<String, usize> = BTreeMap::new();
        for p in self.parts.values() {
            let g = if p.group.is_empty() { "ungrouped".to_string() } else { p.group.clone() };
            *group_counts.entry(g).or_insert(0) += 1;
        }
        let anim_names: Vec<&str> = self.animations.keys().map(|s| s.as_str()).collect();
        serde_json::json!({
            "project": self.name,
            "revision": self.revision,
            "part_count": self.parts.len(),
            "total_verts": self.total_verts(),
            "total_tris": self.total_tris(),
            "bbox_min": [round3(bb.min.x), round3(bb.min.y), round3(bb.min.z)],
            "bbox_max": [round3(bb.max.x), round3(bb.max.y), round3(bb.max.z)],
            "size": [round3(sz.x), round3(sz.y), round3(sz.z)],
            "groups": group_counts,
            "has_rig": self.rig.is_some(),
            "bone_count": self.rig.as_ref().map(|r| r.bones.len()).unwrap_or(0),
            "sockets_count": self.rig.as_ref().map(|r| r.sockets.len()).unwrap_or(0),
            "active_pose_bones": self.active_pose.len(),
            "lights_count": self.lights.len(),
            "materials_count": self.materials.len(),
            "vars_count": self.vars.len(),
            "animations": anim_names,
            "has_ref_camera": self.ref_camera.is_some(),
            "empty_parts": empty_parts,
            "reference": self.reference_path,
        })
    }

    pub fn stats_json(&self) -> serde_json::Value {
        let mut v = self.summary_json();
        let parts: Vec<_> = self.parts.values().map(|p| self.compute_part_stats(p)).collect();
        if let Some(obj) = v.as_object_mut() {
            obj.insert("parts".to_string(), serde_json::json!(parts));
        }
        v
    }
}

#[derive(Clone, Debug)]
pub struct DiffBaseline {
    pub label: String,
    pub positions: BTreeMap<String, Vec<Vec3>>,
    pub indices: BTreeMap<String, Vec<[u32; 3]>>,
}

impl DiffBaseline {
    pub fn capture(scene: &SceneData, label: impl Into<String>) -> Self {
        let eval_holder = crate::rig::evaluate_scene_deforms(scene);
        let s = eval_holder.as_ref().unwrap_or(scene);
        let mut positions = BTreeMap::new();
        let mut indices = BTreeMap::new();
        for (k, p) in &s.parts {
            positions.insert(k.clone(), p.mesh.positions.clone());
            indices.insert(k.clone(), p.mesh.indices.clone());
        }
        Self {
            label: label.into(),
            positions,
            indices,
        }
    }

    pub fn compute_disp(&self, scene: &SceneData) -> (BTreeMap<String, Vec<f32>>, serde_json::Value) {
        let mut disp_map = BTreeMap::new();
        let mut max_d = 0.0f32;
        let mut sum_sq = 0.0f64;
        let mut changed_verts = 0usize;
        let mut added_parts = Vec::new();
        let mut removed_parts = Vec::new();
        let mut topo_changed_parts = Vec::new();
        let mut total_verts = 0usize;

        for (k, p) in &scene.parts {
            if let Some(old) = self.positions.get(k) {
                let mut dv = vec![0.0f32; p.mesh.positions.len()];
                if old.len() == p.mesh.positions.len() {
                    for i in 0..old.len() {
                        let d = p.mesh.positions[i].dist(old[i]);
                        dv[i] = d;
                        if d > 1e-4 {
                            changed_verts += 1;
                        }
                        if d > max_d {
                            max_d = d;
                        }
                        sum_sq += (d as f64) * (d as f64);
                    }
                    total_verts += old.len();
                } else {
                    // Topology changed (subdivide/bevel/boolean/decimate): compute EXACT nearest-surface distance
                    // to the baseline mesh via MeshBvh so unchanged surfaces report 0.0 instead of bogus magenta!
                    topo_changed_parts.push(k.clone());
                    let old_idx = self.indices.get(k).cloned().unwrap_or_default();
                    let mut old_mesh = Mesh::new();
                    old_mesh.positions = old.clone();
                    old_mesh.colors = vec![[0.8, 0.8, 0.8]; old.len()];
                    old_mesh.indices = old_idx;
                    old_mesh.compute_normals();
                    if !old_mesh.indices.is_empty() {
                        let bvh = crate::modeling::MeshBvh::build(&old_mesh);
                        for (i, &pos) in p.mesh.positions.iter().enumerate() {
                            let d = bvh.closest(pos).map(|(d2, _, _, _)| d2.sqrt()).unwrap_or(0.0);
                            dv[i] = d;
                            if d > 1e-4 {
                                changed_verts += 1;
                            }
                            if d > max_d {
                                max_d = d;
                            }
                            sum_sq += (d as f64) * (d as f64);
                        }
                        total_verts += p.mesh.positions.len();
                    }
                }
                disp_map.insert(k.clone(), dv);
            } else {
                // Brand new part
                let dv = vec![0.1f32; p.mesh.positions.len()];
                changed_verts += dv.len();
                max_d = max_d.max(0.1);
                disp_map.insert(k.clone(), dv);
                added_parts.push(k.clone());
            }
        }
        for k in self.positions.keys() {
            if !scene.parts.contains_key(k) {
                removed_parts.push(k.clone());
            }
        }
        let rms = if total_verts > 0 {
            (sum_sq / total_verts as f64).sqrt() as f32
        } else {
            0.0
        };
        let summary = serde_json::json!({
            "baseline": self.label,
            "changed_verts": changed_verts,
            "max_disp": round4(max_d),
            "rms_disp": round4(rms),
            "added_parts": added_parts,
            "removed_parts": removed_parts,
            "topology_changed_parts": topo_changed_parts,
        });
        (disp_map, summary)
    }
}

#[derive(Clone, Debug)]
pub struct CachedImage {
    #[allow(dead_code)]
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub fg_mask_sr: std::sync::Arc<std::sync::OnceLock<Vec<bool>>>,
    pub fg_mask_nosr: std::sync::Arc<std::sync::OnceLock<Vec<bool>>>,
    pub fg_bbox_full: std::sync::Arc<std::sync::OnceLock<[u32; 4]>>,
}

impl CachedImage {
    pub fn new(path: String, width: u32, height: u32, rgba: Vec<u8>) -> Self {
        Self {
            path,
            width,
            height,
            rgba,
            fg_mask_sr: std::sync::Arc::new(std::sync::OnceLock::new()),
            fg_mask_nosr: std::sync::Arc::new(std::sync::OnceLock::new()),
            fg_bbox_full: std::sync::Arc::new(std::sync::OnceLock::new()),
        }
    }
}

#[derive(Clone)]
pub struct StageCacheEntry {
    pub project_name: String,
    pub cache_key: String,
    pub scene: SceneData,
    pub tex_canvases: BTreeMap<String, Arc<crate::tex2d::TexCanvas>>,
}

#[derive(Clone, Debug)]
pub struct ActiveModuleState {
    pub group: String,
    pub prior_parts: HashSet<String>,
    pub touched_parts: HashSet<String>,
}

pub struct ProjectState {
    pub scene: SceneData,
    pub undo_stack: VecDeque<SceneData>,
    pub redo_stack: VecDeque<SceneData>,
    pub snapshots: BTreeMap<String, SceneData>,
    pub last_baseline: DiffBaseline,
    pub ref_image: Option<CachedImage>,
    pub tex_canvases: BTreeMap<String, Arc<crate::tex2d::TexCanvas>>,
    pub projects_dir: std::path::PathBuf,
    pub active_file: Option<std::path::PathBuf>,
    pub prefer_projects_dir: bool,
    pub strict_sandbox: bool,
    pub scene_epoch: u64,
    pub history_epoch: u64,
    pub suppress_undo: bool,
    pub script_params: BTreeMap<String, serde_json::Value>,
    pub script_dir: Option<std::path::PathBuf>,
    pub stage_cache: BTreeMap<String, StageCacheEntry>,
    pub stage_chain_hash: String,
    pub active_stage: Option<(String, String)>,
    pub active_module: Option<ActiveModuleState>,
}

const MAX_UNDO: usize = 32;

impl ProjectState {
    pub fn new(name: &str, projects_dir: std::path::PathBuf) -> Self {
        let scene = SceneData::new(name);
        let baseline = DiffBaseline::capture(&scene, "init");
        let _ = std::fs::create_dir_all(&projects_dir);
        let active_file = Some(projects_dir.join(format!("{}.karv.json", sanitize(name))));
        Self {
            scene,
            undo_stack: VecDeque::new(),
            redo_stack: VecDeque::new(),
            snapshots: BTreeMap::new(),
            last_baseline: baseline,
            ref_image: None,
            tex_canvases: BTreeMap::new(),
            projects_dir,
            active_file,
            prefer_projects_dir: false,
            strict_sandbox: false,
            scene_epoch: 0,
            history_epoch: 0,
            suppress_undo: false,
            script_params: BTreeMap::new(),
            script_dir: None,
            stage_cache: BTreeMap::new(),
            stage_chain_hash: String::new(),
            active_stage: None,
            active_module: None,
        }
    }

    pub fn push_undo(&mut self, label: &str) {
        if self.suppress_undo {
            self.scene.revision += 1;
            self.scene.history.push(label.to_string());
            if self.scene.history.len() > 256 {
                self.scene.history.remove(0);
            }
            return;
        }
        self.last_baseline = DiffBaseline::capture(&self.scene, label);
        let limit = if self.scene.total_tris() > 120_000 { 10 } else { MAX_UNDO };
        while self.undo_stack.len() >= limit {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(self.scene.clone());
        self.redo_stack.clear();
        self.scene.revision += 1;
        self.scene.history.push(label.to_string());
        if self.scene.history.len() > 256 {
            self.scene.history.remove(0);
        }
    }

    pub fn undo(&mut self) -> bool {
        if let Some(prev) = self.undo_stack.pop_back() {
            self.last_baseline = DiffBaseline::capture(&self.scene, "before_undo");
            self.redo_stack.push_back(std::mem::replace(&mut self.scene, prev));
            self.history_epoch = self.history_epoch.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn redo(&mut self) -> bool {
        if let Some(next) = self.redo_stack.pop_back() {
            self.last_baseline = DiffBaseline::capture(&self.scene, "before_redo");
            self.undo_stack.push_back(std::mem::replace(&mut self.scene, next));
            self.history_epoch = self.history_epoch.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn take_snapshot(&mut self, name: &str) {
        self.snapshots.insert(name.to_string(), self.scene.clone());
    }

    pub fn restore_snapshot(&mut self, name: &str) -> bool {
        if let Some(snap) = self.snapshots.get(name).cloned() {
            self.push_undo(&format!("restore:{name}"));
            self.scene = snap;
            self.history_epoch = self.history_epoch.wrapping_add(1);
            true
        } else {
            false
        }
    }
}

pub fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect()
}

#[inline]
pub fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}
#[inline]
pub fn round4(v: f32) -> f32 {
    (v * 10000.0).round() / 10000.0
}
