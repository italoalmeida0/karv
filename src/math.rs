use serde::{Deserialize, Serialize};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
    #[inline]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y
    }
    #[inline]
    pub fn len(self) -> f32 {
        self.dot(self).sqrt()
    }
    #[inline]
    pub fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-8 { self * (1.0 / l) } else { Self::new(0.0, 0.0) }
    }
}

impl Add for Vec2 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }
}
impl Sub for Vec2 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }
}
impl Mul<f32> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const ONE: Self = Self::new(1.0, 1.0, 1.0);
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    #[inline]
    pub fn from_arr(a: [f32; 3]) -> Self {
        Self::new(a[0], a[1], a[2])
    }
    #[inline]
    pub fn to_arr(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
    #[inline]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    pub fn len_sq(self) -> f32 {
        self.dot(self)
    }
    #[inline]
    pub fn len(self) -> f32 {
        self.len_sq().sqrt()
    }
    #[inline]
    pub fn dist(self, o: Self) -> f32 {
        (self - o).len()
    }
    #[inline]
    pub fn dist_sq(self, o: Self) -> f32 {
        (self - o).len_sq()
    }
    #[inline]
    pub fn norm(self) -> Self {
        let l = self.len();
        if l.is_finite() && l > 1e-18 {
            self * (1.0 / l)
        } else {
            Self::ZERO
        }
    }
    #[inline]
    pub fn norm_or(self, fallback: Self) -> Self {
        let l = self.len();
        if l.is_finite() && l > 1e-18 {
            self * (1.0 / l)
        } else {
            fallback
        }
    }
    #[inline]
    pub fn min(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }
    #[inline]
    pub fn max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }
    #[inline]
    pub fn abs(self) -> Self {
        Self::new(self.x.abs(), self.y.abs(), self.z.abs())
    }
    #[inline]
    #[allow(dead_code)]
    pub fn clamp(self, lo: f32, hi: f32) -> Self {
        Self::new(self.x.clamp(lo, hi), self.y.clamp(lo, hi), self.z.clamp(lo, hi))
    }
    #[inline]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        self + (o - self) * t
    }
    #[inline]
    pub fn mul_comp(self, o: Self) -> Self {
        Self::new(self.x * o.x, self.y * o.y, self.z * o.z)
    }
    #[inline]
    pub fn div_comp(self, o: Self) -> Self {
        Self::new(self.x / o.x, self.y / o.y, self.z / o.z)
    }
    #[inline]
    pub fn rotate_euler_deg(self, deg: Vec3) -> Self {
        let (sx, cx) = deg.x.to_radians().sin_cos();
        let (sy, cy) = deg.y.to_radians().sin_cos();
        let (sz, cz) = deg.z.to_radians().sin_cos();
        // Order: X, then Y, then Z
        let v1 = Vec3::new(self.x, self.y * cx - self.z * sx, self.y * sx + self.z * cx);
        let v2 = Vec3::new(v1.x * cy + v1.z * sy, v1.y, -v1.x * sy + v1.z * cy);
        Vec3::new(v2.x * cz - v2.y * sz, v2.x * sz + v2.y * cz, v2.z)
    }
    #[inline]
    pub fn inv_rotate_euler_deg(self, deg: Vec3) -> Self {
        let (sx, cx) = (-deg.x).to_radians().sin_cos();
        let (sy, cy) = (-deg.y).to_radians().sin_cos();
        let (sz, cz) = (-deg.z).to_radians().sin_cos();
        let v1 = Vec3::new(self.x * cz - self.y * sz, self.x * sz + self.y * cz, self.z);
        let v2 = Vec3::new(v1.x * cy + v1.z * sy, v1.y, -v1.x * sy + v1.z * cy);
        Vec3::new(v2.x, v2.y * cx - v2.z * sx, v2.y * sx + v2.z * cx)
    }
    #[inline]
    pub fn rotate_axis_angle(self, axis: Vec3, rad: f32) -> Self {
        let k = axis.norm();
        let (s, c) = rad.sin_cos();
        self * c + k.cross(self) * s + k * (k.dot(self) * (1.0 - c))
    }
    #[inline]
    pub fn mirror_axis(self, axis: char) -> Self {
        match axis {
            'x' | 'X' => Self::new(-self.x, self.y, self.z),
            'y' | 'Y' => Self::new(self.x, -self.y, self.z),
            'z' | 'Z' => Self::new(self.x, self.y, -self.z),
            _ => self,
        }
    }
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        self.x += o.x;
        self.y += o.y;
        self.z += o.z;
    }
}
impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, o: Self) {
        self.x -= o.x;
        self.y -= o.y;
        self.z -= o.z;
    }
}
impl Mul<f32> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Div<f32> for Vec3 {
    type Output = Self;
    #[inline]
    fn div(self, s: f32) -> Self {
        Self::new(self.x / s, self.y / s, self.z / s)
    }
}
impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
            max: Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
        }
    }
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x && self.min.y <= self.max.y && self.min.z <= self.max.z
    }
    #[inline]
    pub fn expand(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }
    #[inline]
    pub fn union(&self, o: &Self) -> Self {
        if !self.is_valid() {
            return *o;
        }
        if !o.is_valid() {
            return *self;
        }
        Self {
            min: self.min.min(o.min),
            max: self.max.max(o.max),
        }
    }
    #[inline]
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
    #[inline]
    pub fn size(&self) -> Vec3 {
        if self.is_valid() {
            self.max - self.min
        } else {
            Vec3::ZERO
        }
    }
    #[inline]
    pub fn diag(&self) -> f32 {
        self.size().len()
    }
    #[inline]
    pub fn pad(&self, p: f32) -> Self {
        let v = Vec3::new(p, p, p);
        Self {
            min: self.min - v,
            max: self.max + v,
        }
    }
    #[inline]
    #[allow(dead_code)]
    pub fn contains(&self, p: Vec3) -> bool {
        p.x >= self.min.x
            && p.x <= self.max.x
            && p.y >= self.min.y
            && p.y <= self.max.y
            && p.z >= self.min.z
            && p.z <= self.max.z
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Mat4 {
    /// Column-major 4x4 matrix: m[col][row]
    pub m: [[f32; 4]; 4],
}

impl Mat4 {
    #[allow(dead_code)]
    pub fn identity() -> Self {
        Self {
            m: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }
    pub fn mul_mat(&self, b: &Self) -> Self {
        let mut r = [[0.0f32; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                r[col][row] = self.m[0][row] * b.m[col][0]
                    + self.m[1][row] * b.m[col][1]
                    + self.m[2][row] * b.m[col][2]
                    + self.m[3][row] * b.m[col][3];
            }
        }
        Self { m: r }
    }
    #[inline]
    pub fn transform_point(&self, p: Vec3) -> (Vec3, f32) {
        let x = self.m[0][0] * p.x + self.m[1][0] * p.y + self.m[2][0] * p.z + self.m[3][0];
        let y = self.m[0][1] * p.x + self.m[1][1] * p.y + self.m[2][1] * p.z + self.m[3][1];
        let z = self.m[0][2] * p.x + self.m[1][2] * p.y + self.m[2][2] * p.z + self.m[3][2];
        let w = self.m[0][3] * p.x + self.m[1][3] * p.y + self.m[2][3] * p.z + self.m[3][3];
        (Vec3::new(x, y, z), w)
    }
    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = (target - eye).norm_or(Vec3::new(0.0, 0.0, -1.0));
        let s = f.cross(up).norm_or(Vec3::X);
        let u = s.cross(f);
        Self {
            m: [
                [s.x, u.x, -f.x, 0.0],
                [s.y, u.y, -f.y, 0.0],
                [s.z, u.z, -f.z, 0.0],
                [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
            ],
        }
    }
    pub fn ortho(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Self {
        let rl = right - left;
        let tb = top - bottom;
        let fn_ = far - near;
        Self {
            m: [
                [2.0 / rl, 0.0, 0.0, 0.0],
                [0.0, 2.0 / tb, 0.0, 0.0],
                [0.0, 0.0, -2.0 / fn_, 0.0],
                [-(right + left) / rl, -(top + bottom) / tb, -(far + near) / fn_, 1.0],
            ],
        }
    }
    pub fn perspective(fov_y_deg: f32, aspect: f32, near: f32, far: f32) -> Self {
        let f = 1.0 / (fov_y_deg.to_radians() * 0.5).tan();
        let fn_ = far - near;
        Self {
            m: [
                [f / aspect, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, -(far + near) / fn_, -1.0],
                [0.0, 0.0, -(2.0 * far * near) / fn_, 0.0],
            ],
        }
    }
}

/// Polynomial smooth minimum (iq smin)
#[inline]
#[allow(dead_code)]
pub fn smin(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// Smooth minimum with blend factor h in [0, 1] (0 => a, 1 => b)
#[inline]
pub fn smin_blend(a: f32, b: f32, k: f32) -> (f32, f32) {
    if k <= 1e-6 {
        return if a <= b { (a, 0.0) } else { (b, 1.0) };
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    let d = b * (1.0 - h) + a * h - k * h * (1.0 - h);
    (d, 1.0 - h)
}

#[inline]
#[allow(dead_code)]
pub fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k)
}

#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-8)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Strict color parser: returns `Err` on unknown color names or malformed hex (instead of silent default!).
pub fn parse_color_strict(s: &str) -> Result<[f32; 3], String> {
    let low = s.trim().to_ascii_lowercase();
    if low.is_empty() {
        return Err("empty color string; expected #RRGGBB, #RGB, [r,g,b], or named color (red, blue, gold, ...)".into());
    }
    let hex = match low.as_str() {
        "red" => "#e04f4f",
        "green" => "#5aa650",
        "blue" => "#4a89dc",
        "white" => "#f4f2ec",
        "black" => "#22242a",
        "gray" | "grey" => "#8b8f98",
        "orange" => "#e68535",
        "yellow" => "#f0c84b",
        "brown" => "#7a4e32",
        "skin" => "#f0c4a8",
        "cyan" => "#78cad2",
        "gold" => "#d6ae4b",
        "silver" => "#c8ced6",
        "navy" => "#2f3847",
        "cream" => "#efe6cf",
        "pink" => "#e88fa0",
        "purple" | "violet" => "#8e64b8",
        "olive" => "#87ab4b",
        "teal" => "#389994",
        "beige" | "tan" => "#d4b895",
        "magenta" => "#d94ca8",
        _ => low.as_str(),
    };
    let h = hex.strip_prefix('#').unwrap_or(hex);
    if h.is_ascii() && h.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&h[0..2], 16),
            u8::from_str_radix(&h[2..4], 16),
            u8::from_str_radix(&h[4..6], 16),
        ) {
            return Ok([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]);
        }
    }
    if h.is_ascii() && h.len() == 3 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&h[0..1], 16),
            u8::from_str_radix(&h[1..2], 16),
            u8::from_str_radix(&h[2..3], 16),
        ) {
            return Ok([
                (r * 17) as f32 / 255.0,
                (g * 17) as f32 / 255.0,
                (b * 17) as f32 / 255.0,
            ]);
        }
    }
    if h.is_ascii() && h.len() == 8 {
        if let (Ok(r), Ok(g), Ok(b), Ok(_a)) = (
            u8::from_str_radix(&h[0..2], 16),
            u8::from_str_radix(&h[2..4], 16),
            u8::from_str_radix(&h[4..6], 16),
            u8::from_str_radix(&h[6..8], 16),
        ) {
            return Ok([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]);
        }
    }
    if h.is_ascii() && h.len() == 4 {
        if let (Ok(r), Ok(g), Ok(b), Ok(_a)) = (
            u8::from_str_radix(&h[0..1], 16),
            u8::from_str_radix(&h[1..2], 16),
            u8::from_str_radix(&h[2..3], 16),
            u8::from_str_radix(&h[3..4], 16),
        ) {
            return Ok([
                (r * 17) as f32 / 255.0,
                (g * 17) as f32 / 255.0,
                (b * 17) as f32 / 255.0,
            ]);
        }
    }
    if low.starts_with("rgb(") || low.starts_with("rgba(") || low.starts_with("hsl(") || low.starts_with("hsla(") {
        if let Some([r, g, b, _]) = crate::tex2d::parse_color_str(&low) {
            return Ok([r, g, b]);
        }
    }
    Err(format!(
        "invalid color '{s}'; use #RRGGBB (e.g. #e04f4f), #RGB, #RRGGBBAA, rgb(...), hsl(...), [r,g,b], or an English color name (red, green, blue, white, black, gray, orange, yellow, brown, skin, cyan, gold, silver, navy, cream, pink, purple, olive)"
    ))
}

/// Parse `#RRGGBB`, `RRGGBB`, or simple color names into sRGB [0..1] (with fallback for internal callers).
pub fn parse_color(s: &str) -> [f32; 3] {
    parse_color_strict(s).unwrap_or([0.78, 0.72, 0.66])
}

#[inline]
#[allow(dead_code)]
pub fn color_to_u8(c: [f32; 3]) -> [u8; 3] {
    [
        (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}

#[inline]
pub fn lerp_color(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Deterministic fast 3D value noise in [-1, 1]
#[inline]
fn hash3(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let mut n = (ix as u32)
        .wrapping_mul(374761393)
        .wrapping_add((iy as u32).wrapping_mul(668265263))
        .wrapping_add((iz as u32).wrapping_mul(2147483647))
        .wrapping_add(seed.wrapping_mul(1597334677));
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    n ^= n >> 16;
    (n as f32) / 2147483648.0 - 1.0
}

pub fn noise3(p: Vec3, seed: u32) -> f32 {
    if !p.is_finite() {
        return 0.0;
    }
    let flx = p.x.floor();
    let fly = p.y.floor();
    let flz = p.z.floor();
    let fx = (p.x - flx).clamp(0.0, 1.0);
    let fy = (p.y - fly).clamp(0.0, 1.0);
    let fz = (p.z - flz).clamp(0.0, 1.0);
    let ix = (flx as f64).rem_euclid(2147483648.0) as i32;
    let iy = (fly as f64).rem_euclid(2147483648.0) as i32;
    let iz = (flz as f64).rem_euclid(2147483648.0) as i32;
    let ix1 = ix.wrapping_add(1);
    let iy1 = iy.wrapping_add(1);
    let iz1 = iz.wrapping_add(1);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let n000 = hash3(ix, iy, iz, seed);
    let n100 = hash3(ix1, iy, iz, seed);
    let n010 = hash3(ix, iy1, iz, seed);
    let n110 = hash3(ix1, iy1, iz, seed);
    let n001 = hash3(ix, iy, iz1, seed);
    let n101 = hash3(ix1, iy, iz1, seed);
    let n011 = hash3(ix, iy1, iz1, seed);
    let n111 = hash3(ix1, iy1, iz1, seed);

    let nx00 = n000 + (n100 - n000) * ux;
    let nx10 = n010 + (n110 - n010) * ux;
    let nx01 = n001 + (n101 - n001) * ux;
    let nx11 = n011 + (n111 - n011) * ux;
    let nxy0 = nx00 + (nx10 - nx00) * uy;
    let nxy1 = nx01 + (nx11 - nx01) * uy;
    nxy0 + (nxy1 - nxy0) * uz
}

pub fn fbm3(p: Vec3, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for i in 0..octaves.max(1) {
        sum += amp * noise3(p * freq, seed.wrapping_add(i * 101));
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    sum / norm
}

/// Catmull-Rom spline evaluation
pub fn catmull_rom_vec3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    (p1 * 2.0
        + (p2 - p0) * t
        + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2
        + (-p0 + p1 * 3.0 - p2 * 3.0 + p3) * t3)
        * 0.5
}

pub fn catmull_rom_f32(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * (2.0 * p1
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

/// Closest point on segment ab to p, returning (closest_pt, t in [0,1])
#[inline]
pub fn closest_on_segment(p: Vec3, a: Vec3, b: Vec3) -> (Vec3, f32) {
    let ab = b - a;
    let len_sq = ab.len_sq();
    if len_sq < 1e-10 {
        return (a, 0.0);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (a + ab * t, t)
}

/// Build an orthonormal basis around tangent direction t
pub fn basis_from_tangent(t: Vec3) -> (Vec3, Vec3) {
    let t = t.norm_or(Vec3::Y);
    let helper = if t.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let right = helper.cross(t).norm_or(Vec3::X);
    let up = t.cross(right).norm_or(Vec3::Z);
    (right, up)
}

/// Configurable thread count (defaults to all available CPU cores for maximum throughput; override via KARV_THREADS).
pub fn worker_threads() -> usize {
    if let Ok(v) = std::env::var("KARV_THREADS") {
        if let Ok(n) = v.parse::<usize>() {
            return n.clamp(1, 64);
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 64)
}
