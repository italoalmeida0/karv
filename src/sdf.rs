use crate::math::{Aabb, Vec3, closest_on_segment, fbm3, lerp_color, smin_blend};
use crate::mesh::Mesh;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum SdfShape {
    Sphere {
        center: [f32; 3],
        radius: f32,
    },
    Ellipsoid {
        center: [f32; 3],
        radii: [f32; 3],
        #[serde(default)]
        rotate_deg: [f32; 3],
    },
    Capsule {
        a: [f32; 3],
        b: [f32; 3],
        r_a: f32,
        #[serde(default)]
        r_b: f32,
    },
    RoundBox {
        center: [f32; 3],
        half: [f32; 3],
        #[serde(default)]
        bevel: f32,
        #[serde(default)]
        rotate_deg: [f32; 3],
    },
    Cylinder {
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
        #[serde(default)]
        bevel: f32,
    },
    Torus {
        center: [f32; 3],
        major: f32,
        minor: f32,
        #[serde(default)]
        rotate_deg: [f32; 3],
    },
    /// Multi-point tapered clay tube (great for organic sculpted hair locks, limbs, eyebrows, folds!)
    Tube {
        points: Vec<[f32; 4]>, // [x, y, z, radius]
    },
    Plane {
        point: [f32; 3],
        normal: [f32; 3],
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SdfBoolOp {
    Union,
    SmoothUnion,
    Subtract,
    SmoothSubtract,
    Intersect,
    SmoothIntersect,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SdfNode {
    pub id: String,
    pub op: SdfBoolOp,
    #[serde(default)]
    pub blend: f32,
    #[serde(default)]
    pub mirror_x: bool,
    #[serde(default)]
    pub color: [f32; 3],
    #[serde(default)]
    pub noise_amp: f32,
    #[serde(default = "default_noise_freq")]
    pub noise_freq: f32,
    #[serde(default)]
    pub noise_seed: u32,
    pub prim: SdfShape,
}

fn default_noise_freq() -> f32 {
    6.0
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SdfStack {
    pub nodes: Vec<SdfNode>,
}

impl SdfShape {
    pub fn eval(&self, p: Vec3) -> f32 {
        match *self {
            SdfShape::Sphere { center, radius } => p.dist(Vec3::from_arr(center)) - radius,
            SdfShape::Ellipsoid {
                center,
                radii,
                rotate_deg,
            } => {
                let q = (p - Vec3::from_arr(center)).inv_rotate_euler_deg(Vec3::from_arr(rotate_deg));
                let r = Vec3::from_arr(radii).max(Vec3::new(1e-4, 1e-4, 1e-4));
                let k0 = Vec3::new(q.x / r.x, q.y / r.y, q.z / r.z).len();
                let k1 = Vec3::new(q.x / (r.x * r.x), q.y / (r.y * r.y), q.z / (r.z * r.z)).len();
                if k1 > 1e-6 {
                    k0 * (k0 - 1.0) / k1
                } else {
                    -r.x.min(r.y).min(r.z)
                }
            }
            SdfShape::Capsule { a, b, r_a, r_b } => {
                let va = Vec3::from_arr(a);
                let vb = Vec3::from_arr(b);
                let rb = if r_b > 0.0 { r_b } else { r_a };
                let (cp, t) = closest_on_segment(p, va, vb);
                let r = r_a + (rb - r_a) * t;
                p.dist(cp) - r
            }
            SdfShape::RoundBox {
                center,
                half,
                bevel,
                rotate_deg,
            } => {
                let q = (p - Vec3::from_arr(center)).inv_rotate_euler_deg(Vec3::from_arr(rotate_deg));
                let h = (Vec3::from_arr(half) - Vec3::new(bevel, bevel, bevel))
                    .max(Vec3::new(1e-4, 1e-4, 1e-4));
                let d = q.abs() - h;
                d.max(Vec3::ZERO).len() + d.x.max(d.y.max(d.z)).min(0.0) - bevel
            }
            SdfShape::Cylinder { a, b, radius, bevel } => {
                let va = Vec3::from_arr(a);
                let vb = Vec3::from_arr(b);
                let ba = vb - va;
                let pa = p - va;
                let baba = ba.dot(ba).max(1e-8);
                let paba = pa.dot(ba);
                let x = (pa * baba - ba * paba).len() - radius * baba;
                let y = (paba - baba * 0.5).abs() - baba * 0.5;
                let x2 = x * x;
                let y2 = y * y * baba;
                let d = if x.max(y) < 0.0 {
                    -x2.min(y2)
                } else {
                    (if x > 0.0 { x2 } else { 0.0 }) + (if y > 0.0 { y2 } else { 0.0 })
                };
                d.signum() * d.abs().sqrt() / baba - bevel
            }
            SdfShape::Torus {
                center,
                major,
                minor,
                rotate_deg,
            } => {
                let q = (p - Vec3::from_arr(center)).inv_rotate_euler_deg(Vec3::from_arr(rotate_deg));
                let qx = (q.x * q.x + q.z * q.z).sqrt() - major;
                (qx * qx + q.y * q.y).sqrt() - minor
            }
            SdfShape::Tube { ref points } => {
                if points.is_empty() {
                    return 10.0;
                }
                if points.len() == 1 {
                    let v = points[0];
                    return p.dist(Vec3::new(v[0], v[1], v[2])) - v[3];
                }
                let mut best = f32::INFINITY;
                for w in points.windows(2) {
                    let a = Vec3::new(w[0][0], w[0][1], w[0][2]);
                    let b = Vec3::new(w[1][0], w[1][1], w[1][2]);
                    let (cp, t) = closest_on_segment(p, a, b);
                    let r = w[0][3] + (w[1][3] - w[0][3]) * t;
                    let d = p.dist(cp) - r;
                    if d < best {
                        best = d;
                    }
                }
                best
            }
            SdfShape::Plane { point, normal } => {
                let n = Vec3::from_arr(normal).norm_or(Vec3::Y);
                (p - Vec3::from_arr(point)).dot(n)
            }
        }
    }

    pub fn bounds(&self) -> Option<Aabb> {
        let mut b = Aabb::empty();
        match *self {
            SdfShape::Sphere { center, radius } => {
                let c = Vec3::from_arr(center);
                b.expand(c - Vec3::new(radius, radius, radius));
                b.expand(c + Vec3::new(radius, radius, radius));
                Some(b)
            }
            SdfShape::Ellipsoid {
                center,
                radii,
                rotate_deg: _,
            } => {
                let c = Vec3::from_arr(center);
                let r = Vec3::from_arr(radii).len();
                let rv = Vec3::new(r, r, r);
                b.expand(c - rv);
                b.expand(c + rv);
                Some(b)
            }
            SdfShape::Capsule { a, b: bb, r_a, r_b } => {
                let r = r_a.max(r_b);
                let rv = Vec3::new(r, r, r);
                let va = Vec3::from_arr(a);
                let vb = Vec3::from_arr(bb);
                b.expand(va - rv);
                b.expand(va + rv);
                b.expand(vb - rv);
                b.expand(vb + rv);
                Some(b)
            }
            SdfShape::RoundBox {
                center,
                half,
                bevel,
                rotate_deg: _,
            } => {
                let c = Vec3::from_arr(center);
                let r = Vec3::from_arr(half).len() + bevel;
                let rv = Vec3::new(r, r, r);
                b.expand(c - rv);
                b.expand(c + rv);
                Some(b)
            }
            SdfShape::Cylinder { a, b: bb, radius, bevel } => {
                let r = radius + bevel;
                let rv = Vec3::new(r, r, r);
                let va = Vec3::from_arr(a);
                let vb = Vec3::from_arr(bb);
                b.expand(va - rv);
                b.expand(va + rv);
                b.expand(vb - rv);
                b.expand(vb + rv);
                Some(b)
            }
            SdfShape::Torus {
                center,
                major,
                minor,
                rotate_deg: _,
            } => {
                let c = Vec3::from_arr(center);
                let r = major + minor;
                let rv = Vec3::new(r, r, r);
                b.expand(c - rv);
                b.expand(c + rv);
                Some(b)
            }
            SdfShape::Tube { ref points } => {
                if points.is_empty() {
                    return None;
                }
                for &[x, y, z, r] in points {
                    let c = Vec3::new(x, y, z);
                    let rv = Vec3::new(r, r, r);
                    b.expand(c - rv);
                    b.expand(c + rv);
                }
                Some(b)
            }
            SdfShape::Plane { .. } => None,
        }
    }
}

impl SdfStack {
    pub fn eval(&self, p: Vec3) -> (f32, [f32; 3]) {
        let mut d = 1e6f32;
        let mut col = [0.78f32, 0.72, 0.66];
        for (i, node) in self.nodes.iter().enumerate() {
            let q = if node.mirror_x {
                Vec3::new(p.x.abs(), p.y, p.z)
            } else {
                p
            };
            let mut dn = node.prim.eval(q);
            if node.noise_amp.abs() > 1e-6 {
                dn += fbm3(q * node.noise_freq, 3, node.noise_seed) * node.noise_amp;
            }
            if i == 0 && matches!(node.op, SdfBoolOp::Union | SdfBoolOp::SmoothUnion) {
                d = dn;
                col = node.color;
                continue;
            }
            match node.op {
                SdfBoolOp::Union => {
                    if dn < d {
                        d = dn;
                        col = node.color;
                    }
                }
                SdfBoolOp::SmoothUnion => {
                    let (nd, h) = smin_blend(d, dn, node.blend.max(0.001));
                    d = nd;
                    col = lerp_color(col, node.color, h);
                }
                SdfBoolOp::Subtract => {
                    if -dn > d {
                        d = -dn;
                        col = node.color;
                    }
                }
                SdfBoolOp::SmoothSubtract => {
                    let (nd, h) = smin_blend(-d, dn, node.blend.max(0.001));
                    d = -nd;
                    col = lerp_color(col, node.color, h * 0.65);
                }
                SdfBoolOp::Intersect => {
                    if dn > d {
                        d = dn;
                        col = node.color;
                    }
                }
                SdfBoolOp::SmoothIntersect => {
                    let (nd, h) = smin_blend(-d, -dn, node.blend.max(0.001));
                    d = -nd;
                    col = lerp_color(col, node.color, h);
                }
            }
        }
        (d, col)
    }

    pub fn eval_dist(&self, p: Vec3) -> f32 {
        self.eval(p).0
    }

    pub fn grad(&self, p: Vec3, eps: f32) -> Vec3 {
        let e = Vec3::new(eps, -eps, 0.0);
        let a = self.eval_dist(Vec3::new(p.x + e.x, p.y - e.x, p.z - e.x));
        let b = self.eval_dist(Vec3::new(p.x - e.x, p.y - e.x, p.z + e.x));
        let c = self.eval_dist(Vec3::new(p.x - e.x, p.y + e.x, p.z - e.x));
        let d = self.eval_dist(Vec3::new(p.x + e.x, p.y + e.x, p.z + e.x));
        Vec3::new(a - b - c + d, -a - b + c + d, -a + b - c + d).norm_or(Vec3::Y)
    }

    pub fn auto_bounds(&self) -> Aabb {
        let mut total = Aabb::empty();
        let multi = self.nodes.len() > 1;
        for node in &self.nodes {
            if matches!(node.op, SdfBoolOp::Subtract | SdfBoolOp::SmoothSubtract) {
                continue;
            }
            if let Some(mut nb) = node.prim.bounds() {
                // Only add smooth-union blend margin when multiple nodes actually blend (smin bulge <= 0.25*k),
                // preventing default blend=0.04m from bloating millimeter/centimeter single-node bounds!
                let blend_pad = if multi && matches!(node.op, SdfBoolOp::SmoothUnion) {
                    (node.blend.max(0.0) * 0.35).min(nb.size().len() * 0.5)
                } else {
                    0.0
                };
                let pad = blend_pad + node.noise_amp.abs();
                if node.mirror_x {
                    let min_x = nb.min.x.min(-nb.max.x);
                    let max_x = nb.max.x.max(-nb.min.x);
                    nb.min.x = min_x;
                    nb.max.x = max_x;
                }
                total = total.union(&nb.pad(pad));
            }
        }
        if !total.is_valid() {
            Aabb {
                min: Vec3::new(-1.0, -1.0, -1.0),
                max: Vec3::new(1.0, 1.0, 1.0),
            }
        } else {
            total
        }
    }

    /// Surface Nets mesher: fast, clean manifold topology with exact SDF gradient projection!
    /// Much better vertex placement and organic flow than raw Marching Cubes.
    pub fn mesh_surface_nets(&self, bounds: Aabb, res: usize, project_iters: u32) -> Mesh {
        let size = bounds.size();
        let max_dim = size.x.max(size.y).max(size.z).max(1e-6);
        let voxel = max_dim / res.clamp(12, 192) as f32;
        let pad_b = bounds.pad(voxel * 2.5);
        let sz = pad_b.size();

        let nx = ((sz.x / voxel).ceil() as usize + 1).clamp(4, 208);
        let ny = ((sz.y / voxel).ceil() as usize + 1).clamp(4, 208);
        let nz = ((sz.z / voxel).ceil() as usize + 1).clamp(4, 208);
        let step = Vec3::new(
            sz.x / (nx - 1) as f32,
            sz.y / (ny - 1) as f32,
            sz.z / (nz - 1) as f32,
        );
        let origin = pad_b.min;

        let idx3 = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };

        // Evaluate SDF grid in parallel across Z slices (bounded threads)
        let total = nx * ny * nz;
        let mut grid = vec![0.0f32; total];
        let threads = crate::math::worker_threads().min(nz);
        let chunk = (nz + threads - 1) / threads;
        let slice_stride = nx * ny;
        std::thread::scope(|sc| {
            let mut rest = grid.as_mut_slice();
            for t in 0..threads {
                let z0 = t * chunk;
                if z0 >= nz {
                    break;
                }
                let z1 = (z0 + chunk).min(nz);
                let len = (z1 - z0) * slice_stride;
                let (part, tail) = rest.split_at_mut(len);
                rest = tail;
                sc.spawn(move || {
                    for z in z0..z1 {
                        let pz = origin.z + z as f32 * step.z;
                        for y in 0..ny {
                            let py = origin.y + y as f32 * step.y;
                            let row = ((z - z0) * ny + y) * nx;
                            for x in 0..nx {
                                let px = origin.x + x as f32 * step.x;
                                part[row + x] = self.eval_dist(Vec3::new(px, py, pz));
                            }
                        }
                    }
                });
            }
        });

        // Enforce positive outer grid skin so Surface Nets NEVER clips open against grid boundaries
        let skin_eps = (voxel * 0.05).max(1e-7);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if x == 0 || x + 1 == nx || y == 0 || y + 1 == ny || z == 0 || z + 1 == nz {
                        let i = idx3(x, y, z);
                        if grid[i] <= 0.0 {
                            grid[i] = skin_eps;
                        }
                    }
                }
            }
        }
        // 1-pass isolated 6-neighbor voxel spike filter
        {
            let mut flips: Vec<(usize, f32)> = Vec::new();
            for z in 1..nz.saturating_sub(1) {
                for y in 1..ny.saturating_sub(1) {
                    for x in 1..nx.saturating_sub(1) {
                        let i = idx3(x, y, z);
                        let s = grid[i] < 0.0;
                        let n0 = grid[idx3(x - 1, y, z)];
                        let n1 = grid[idx3(x + 1, y, z)];
                        let n2 = grid[idx3(x, y - 1, z)];
                        let n3 = grid[idx3(x, y + 1, z)];
                        let n4 = grid[idx3(x, y, z - 1)];
                        let n5 = grid[idx3(x, y, z + 1)];
                        if (n0 < 0.0) != s && (n1 < 0.0) != s && (n2 < 0.0) != s
                            && (n3 < 0.0) != s && (n4 < 0.0) != s && (n5 < 0.0) != s
                        {
                            flips.push((i, (n0 + n1 + n2 + n3 + n4 + n5) * (1.0 / 6.0)));
                        }
                    }
                }
            }
            for (i, nv) in flips {
                grid[i] = nv;
            }
        }
        // Multi-pass 2D checkerboard saddle-face breaker: eliminates Surface Nets valence-4 non-manifold edges!
        for _pass in 0..4 {
            let mut changed = false;
            let fix_quad = |g: &mut [f32], i00: usize, i10: usize, i01: usize, i11: usize| -> bool {
                let (v00, v10, v01, v11) = (g[i00], g[i10], g[i01], g[i11]);
                let s00 = v00 < 0.0;
                if s00 == (v11 < 0.0) && (v10 < 0.0) == (v01 < 0.0) && s00 != (v10 < 0.0) {
                    let (ia, ib) = if s00 { (i00, i11) } else { (i10, i01) };
                    let pick = if g[ia].abs() <= g[ib].abs() { ia } else { ib };
                    g[pick] = (voxel * 0.005).max(1e-7);
                    true
                } else {
                    false
                }
            };
            for z in 1..nz.saturating_sub(1) {
                for y in 1..ny.saturating_sub(1) {
                    for x in 1..nx.saturating_sub(1) {
                        if x + 1 < nx - 1 && y + 1 < ny - 1 && fix_quad(&mut grid, idx3(x, y, z), idx3(x + 1, y, z), idx3(x, y + 1, z), idx3(x + 1, y + 1, z)) {
                            changed = true;
                        }
                        if x + 1 < nx - 1 && z + 1 < nz - 1 && fix_quad(&mut grid, idx3(x, y, z), idx3(x + 1, y, z), idx3(x, y, z + 1), idx3(x + 1, y, z + 1)) {
                            changed = true;
                        }
                        if y + 1 < ny - 1 && z + 1 < nz - 1 && fix_quad(&mut grid, idx3(x, y, z), idx3(x, y + 1, z), idx3(x, y, z + 1), idx3(x, y + 1, z + 1)) {
                            changed = true;
                        }
                    }
                }
            }
            if !changed { break; }
        }

        // Cell edges (12 edges of unit cube)
        const CORNERS: [[usize; 3]; 8] = [
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
            [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
        ];
        const EDGES: [[usize; 2]; 12] = [
            [0, 1], [2, 3], [4, 5], [6, 7],
            [0, 2], [1, 3], [4, 6], [5, 7],
            [0, 4], [1, 5], [2, 6], [3, 7],
        ];

        let cx = nx - 1;
        let cy = ny - 1;
        let cz = nz - 1;
        let mut cell_vert = vec![u32::MAX; cx * cy * cz];
        let cidx = |x: usize, y: usize, z: usize| -> usize { (z * cy + y) * cx + x };

        let mut mesh = Mesh::new();
        for z in 0..cz {
            for y in 0..cy {
                for x in 0..cx {
                    let mut vals = [0.0f32; 8];
                    let mut mask = 0u8;
                    for k in 0..8 {
                        let v = grid[idx3(x + CORNERS[k][0], y + CORNERS[k][1], z + CORNERS[k][2])];
                        vals[k] = v;
                        if v < 0.0 {
                            mask |= 1 << k;
                        }
                    }
                    if mask == 0 || mask == 0xFF {
                        continue;
                    }
                    let mut sum = Vec3::ZERO;
                    let mut count = 0.0f32;
                    for &[a, b] in &EDGES {
                        let va = vals[a];
                        let vb = vals[b];
                        if (va < 0.0) == (vb < 0.0) {
                            continue;
                        }
                        let t = (va / (va - vb)).clamp(0.0, 1.0);
                        let pa = Vec3::new(
                            (x + CORNERS[a][0]) as f32,
                            (y + CORNERS[a][1]) as f32,
                            (z + CORNERS[a][2]) as f32,
                        );
                        let pb = Vec3::new(
                            (x + CORNERS[b][0]) as f32,
                            (y + CORNERS[b][1]) as f32,
                            (z + CORNERS[b][2]) as f32,
                        );
                        sum += pa.lerp(pb, t);
                        count += 1.0;
                    }
                    if count == 0.0 {
                        continue;
                    }
                    let avg = sum * (1.0 / count);
                    let mut wp = origin + avg.mul_comp(step);
                    // Project vertex onto exact SDF zero-isosurface using Newton steps!
                    let geps = voxel * 0.25;
                    for _ in 0..project_iters.min(5) {
                        let d = self.eval_dist(wp);
                        if d.abs() < voxel * 1e-3 {
                            break;
                        }
                        let g = self.grad(wp, geps);
                        wp -= g * d.clamp(-voxel * 0.6, voxel * 0.6);
                    }
                    let (_, col) = self.eval(wp);
                    let vid = mesh.add_vert(wp, col);
                    cell_vert[cidx(x, y, z)] = vid;
                }
            }
        }

        // Emit quads for each sign-changing interior grid edge (along X, Y, Z)
        // X-edge at (x, y, z) -> (x+1, y, z), shared by 4 cells around y, z
        for z in 1..cz {
            for y in 1..cy {
                for x in 0..cx {
                    let v0 = grid[idx3(x, y, z)] < 0.0;
                    let v1 = grid[idx3(x + 1, y, z)] < 0.0;
                    if v0 == v1 {
                        continue;
                    }
                    let a = cell_vert[cidx(x, y - 1, z - 1)];
                    let b = cell_vert[cidx(x, y, z - 1)];
                    let c = cell_vert[cidx(x, y, z)];
                    let d = cell_vert[cidx(x, y - 1, z)];
                    if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
                        continue;
                    }
                    if v0 {
                        mesh.add_quad(a, b, c, d);
                    } else {
                        mesh.add_quad(a, d, c, b);
                    }
                }
            }
        }
        // Y-edge
        for z in 1..cz {
            for y in 0..cy {
                for x in 1..cx {
                    let v0 = grid[idx3(x, y, z)] < 0.0;
                    let v1 = grid[idx3(x, y + 1, z)] < 0.0;
                    if v0 == v1 {
                        continue;
                    }
                    let a = cell_vert[cidx(x - 1, y, z - 1)];
                    let b = cell_vert[cidx(x - 1, y, z)];
                    let c = cell_vert[cidx(x, y, z)];
                    let d = cell_vert[cidx(x, y, z - 1)];
                    if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
                        continue;
                    }
                    if v0 {
                        mesh.add_quad(a, b, c, d);
                    } else {
                        mesh.add_quad(a, d, c, b);
                    }
                }
            }
        }
        // Z-edge
        for z in 0..cz {
            for y in 1..cy {
                for x in 1..cx {
                    let v0 = grid[idx3(x, y, z)] < 0.0;
                    let v1 = grid[idx3(x, y, z + 1)] < 0.0;
                    if v0 == v1 {
                        continue;
                    }
                    let a = cell_vert[cidx(x - 1, y - 1, z)];
                    let b = cell_vert[cidx(x, y - 1, z)];
                    let c = cell_vert[cidx(x, y, z)];
                    let d = cell_vert[cidx(x - 1, y, z)];
                    if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
                        continue;
                    }
                    if v0 {
                        mesh.add_quad(a, b, c, d);
                    } else {
                        mesh.add_quad(a, d, c, b);
                    }
                }
            }
        }

        mesh.fix_winding();
        mesh.clean_degenerate_manifold();
        mesh.compute_normals();
        mesh
    }
}
