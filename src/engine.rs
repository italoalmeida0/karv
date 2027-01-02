use crate::io::{base64_encode, encode_png_bytes, export_glb, export_obj, export_stl, load_image_rgba, load_project, save_project};
use crate::math::{Vec3, parse_color, parse_color_strict};
use crate::mesh::{StrandPoint, make_card, make_cylinder_caps, make_extrude, make_gem, make_hollow_frame, make_icosphere, make_loft_rings, make_param_loft, make_strand_ext, make_subdiv_box, make_torus};
use crate::py_sandbox;
use crate::ref_tools::{ref_contour, ref_grid_render, ref_measure, ref_palette, ref_pick};
use crate::ref_vision::{
    RefCalibration, fit_part_to_ref, ref_analyze_render, ref_measure_feature, ref_ruler_render,
    ref_trace_render, ref_trace_seed_points, ref_trace_to_3d_data,
};
use crate::render::{RenderMode, RenderOptions, render_scene};
use crate::scene::{Part, ProjectState, SceneLight, sanitize};
use crate::sculpt::{BrushMask, Falloff, LatticeCage, PaintParams, bake_vertex_ao, brush_crease_stroke, brush_flatten, brush_grab, brush_inflate, brush_noise, brush_pinch, brush_smooth, conform_to_target, deform_modifier, make_wrapped_band, paint_faces_textured, paint_normal, paint_sphere, symmetrize_mesh};
use crate::sdf::{SdfBoolOp, SdfNode, SdfShape, SdfStack};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Instant;

pub struct ExecResult {
    pub json: Value,
    pub png_bytes: Option<Vec<u8>>,
}

fn f3(v: Option<&Value>, def: [f32; 3]) -> [f32; 3] {
    let Some(arr) = v.and_then(|x| x.as_array()) else { return def };
    if arr.len() < 3 { return def; }
    [
        arr[0].as_f64().unwrap_or(def[0] as f64) as f32,
        arr[1].as_f64().unwrap_or(def[1] as f64) as f32,
        arr[2].as_f64().unwrap_or(def[2] as f64) as f32,
    ]
}

fn f1(v: Option<&Value>, def: f32) -> f32 {
    v.and_then(|x| x.as_f64()).unwrap_or(def as f64) as f32
}

fn b1(v: Option<&Value>, def: bool) -> bool {
    v.and_then(|x| x.as_bool()).unwrap_or(def)
}

fn u1(v: Option<&Value>, def: u64) -> u64 {
    v.and_then(|x| x.as_u64()).unwrap_or(def)
}

fn s1<'a>(v: Option<&'a Value>, def: &'a str) -> &'a str {
    v.and_then(|x| x.as_str()).unwrap_or(def)
}

fn color_arg_strict(v: Option<&Value>, def: [f32; 3], field: &str) -> Result<[f32; 3], String> {
    let Some(val) = v else { return Ok(def); };
    if val.is_null() { return Ok(def); }
    if let Some(s) = val.as_str() {
        return parse_color_strict(s);
    }
    if let Some(arr) = val.as_array() {
        if arr.len() < 3 || arr.len() > 4 {
            return Err(format!("invalid {field}: expected [r,g,b] array of length 3, got length {}", arr.len()));
        }
        let r = arr[0].as_f64().ok_or_else(|| format!("invalid {field}[0]: expected number"))? as f32;
        let g = arr[1].as_f64().ok_or_else(|| format!("invalid {field}[1]: expected number"))? as f32;
        let b = arr[2].as_f64().ok_or_else(|| format!("invalid {field}[2]: expected number"))? as f32;
        if !r.is_finite() || !g.is_finite() || !b.is_finite() {
            return Err(format!("invalid {field}: color components must be finite numbers"));
        }
        if r < 0.0 || g < 0.0 || b < 0.0 || r > 255.0 || g > 255.0 || b > 255.0 {
            return Err(format!("invalid {field}: RGB values [{r}, {g}, {b}] out of range (expected 0..1 or 0..255)"));
        }
        let mx = r.max(g).max(b);
        if mx > 1.0 {
            // If max > 1.0, must be valid 0..255 scale (not mixed normalized float like [2.0, 0.5, 0.5])
            let has_frac_small = [r, g, b].iter().any(|&c| c > 0.0 && c < 1.0);
            if has_frac_small {
                return Err(format!("invalid {field}: mixed out-of-range RGB [{r}, {g}, {b}] (expected all 0..1 or all 0..255)"));
            }
            return Ok([r / 255.0, g / 255.0, b / 255.0]);
        }
        return Ok([r, g, b]);
    }
    Err(format!("invalid {field}: expected #RRGGBB string, color name, or [r,g,b] array"))
}

fn pos_usize_arg(v: Option<&Value>, def: usize, field: &str) -> Result<usize, String> {
    let Some(val) = v else { return Ok(def); };
    if val.is_null() { return Ok(def); }
    let Some(n) = val.as_i64().or_else(|| val.as_f64().map(|f| f.round() as i64)) else {
        return Err(format!("invalid {field}: expected positive integer, got {val}"));
    };
    if n <= 0 {
        return Err(format!("invalid {field}: {n} must be > 0"));
    }
    Ok(n as usize)
}

fn is_valid_view(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "" | "hero" | "3/4" | "front" | "back" | "left" | "right" | "top" | "bottom" | "angle" | "side" | "custom" | "ref"
    )
}

fn parse_axis_strict(v: Option<&Value>, def: char, field: &str) -> Result<char, String> {
    let Some(val) = v else { return Ok(def); };
    if val.is_null() { return Ok(def); }
    let Some(s) = val.as_str() else {
        return Err(format!("invalid {field}: expected 'x', 'y', or 'z'"));
    };
    match s.trim().to_ascii_lowercase().as_str() {
        "x" => Ok('x'),
        "y" => Ok('y'),
        "z" => Ok('z'),
        other => Err(format!("invalid {field} '{other}': expected 'x', 'y', or 'z'")),
    }
}

fn parse_signed_axis_strict(v: Option<&Value>, def: (char, f32), field: &str) -> Result<(char, f32), String> {
    let Some(val) = v else { return Ok(def); };
    if val.is_null() { return Ok(def); }
    let Some(s) = val.as_str() else {
        return Err(format!("invalid {field}: expected 'x', '-x', 'y', '-y', 'z', or '-z'"));
    };
    match s.trim().to_ascii_lowercase().as_str() {
        "x" | "+x" => Ok(('x', 1.0)),
        "-x" => Ok(('x', -1.0)),
        "y" | "+y" => Ok(('y', 1.0)),
        "-y" => Ok(('y', -1.0)),
        "z" | "+z" => Ok(('z', 1.0)),
        "-z" => Ok(('z', -1.0)),
        other => Err(format!("invalid {field} '{other}': expected 'x', '-x', 'y', '-y', 'z', or '-z'")),
    }
}

fn finite_f1(v: Option<&Value>, def: f32, field: &str) -> Result<f32, String> {
    let Some(val) = v else { return Ok(def); };
    if val.is_null() { return Ok(def); }
    let f = val.as_f64().ok_or_else(|| format!("invalid {field}: expected finite number, got {val}"))? as f32;
    if !f.is_finite() {
        return Err(format!("invalid {field}: must be finite"));
    }
    Ok(f)
}

fn nonneg_u32_arg(v: Option<&Value>, def: u32, field: &str) -> Result<u32, String> {
    let Some(val) = v else { return Ok(def); };
    if val.is_null() { return Ok(def); }
    let f = val.as_f64().ok_or_else(|| format!("invalid {field}: expected non-negative integer, got {val}"))?;
    if !f.is_finite() || f < 0.0 || f > 1_000_000.0 {
        return Err(format!("invalid {field}: must be a non-negative integer (got {val})"));
    }
    Ok(f.round() as u32)
}

fn is_valid_boolean_op(s: &str) -> bool {
    matches!(s.trim().to_ascii_lowercase().as_str(), "union" | "add" | "subtract" | "diff" | "difference" | "intersect" | "intersection")
}

fn is_valid_uv_mode(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "box" | "world_box" | "world" | "triplanar" | "atlas" | "smart" | "unique" | "slope" | "roof"
        | "head_cyl" | "face" | "anatomical" | "lscm" | "conformal" | "zone_atlas" | "zones"
        | "spherical" | "sphere" | "cylindrical" | "cylinder"
        | "planar" | "planar_x" | "planar_y" | "planar_z" | "top" | "ground" | "floor" | "front" | "side"
    )
}

fn is_valid_rig_preset(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "humanoid" | "biped" | "chibi" | "stylized" | "quadruped" | "animal" | "dog" | "cat" | "horse"
        | "humanoid_fingers" | "chibi_fingers" | "biped_fingers"
    )
}

fn is_valid_clay_shape(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "sphere" | "ball" | "ellipsoid" | "oval" | "capsule" | "limb" | "box" | "rbox" | "round_box"
        | "cylinder" | "cyl" | "torus" | "ring" | "tube" | "strand" | "plane" | "cut_plane"
    )
}

fn is_valid_clay_op(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "union" | "add" | "smooth_union" | "sunion" | "smin"
        | "sub" | "subtract" | "cut" | "keep_above" | "keep_below"
        | "ssub" | "smooth_sub" | "smooth_subtract" | "carve"
        | "isect" | "intersect" | "clip" | "sisect" | "smooth_intersect"
    )
}

fn is_valid_bump_type(s: &str) -> bool {
    s.trim().is_empty() || s.trim().eq_ignore_ascii_case("none") || is_valid_detail_type(s)
}

fn f3_strict(v: Option<&Value>, def: [f32; 3], field: &str, allow_scalar: bool) -> Result<[f32; 3], String> {
    let Some(val) = v else { return Ok(def); };
    if val.is_null() { return Ok(def); }
    if allow_scalar {
        if let Some(s) = val.as_f64() {
            let f = s as f32;
            if !f.is_finite() { return Err(format!("invalid {field}: must be finite")); }
            return Ok([f, f, f]);
        }
    }
    let Some(arr) = val.as_array() else {
        return Err(format!("invalid {field}: expected [x, y, z] array, got {val}"));
    };
    if arr.len() != 3 {
        return Err(format!("invalid {field}: expected 3 elements [x, y, z], got {}", arr.len()));
    }
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let f = arr[i].as_f64().ok_or_else(|| format!("invalid {field}[{i}]: expected number, got {}", arr[i]))? as f32;
        if !f.is_finite() { return Err(format!("invalid {field}[{i}]: must be finite")); }
        out[i] = f;
    }
    Ok(out)
}

fn check_nonzero_scale(s: Vec3) -> Result<(), String> {
    if s.x.abs() < 1e-6 || s.y.abs() < 1e-6 || s.z.abs() < 1e-6 {
        return Err(format!("invalid scale [{:.3}, {:.3}, {:.3}]: scale components must be non-zero", s.x, s.y, s.z));
    }
    Ok(())
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (curr[j] + 1).min(prev[j + 1] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

fn is_valid_lighting(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "" | "studio" | "outdoor" | "daylight" | "sun" | "sunset" | "golden" | "golden_hour"
        | "miami" | "night" | "neon" | "night_neon" | "dramatic" | "rim" | "dark"
    )
}

fn is_valid_render_mode(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "" | "shaded" | "toon" | "cel" | "anime" | "flat" | "unlit" | "albedo" | "basecolor"
        | "lookdev_strip" | "lookdev" | "albedo_vs_lit"
        | "rig_xray" | "xray" | "rig_ortho"
        | "wire" | "wireframe" | "clay" | "normal" | "normals"
        | "uv" | "uvs" | "checker"
        | "depth" | "z" | "zones" | "diff" | "studio" | "pbr" | "raytrace" | "cycles"
        | "pathtrace" | "pt" | "cycles_pt" | "cinema" | "cinematic" | "photoreal"
    )
}

fn is_valid_detail_type(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "rock" | "stone" | "bark" | "wood" | "wood_grain" | "concrete" | "asphalt" | "brick"
        | "scales" | "leather" | "leather_grain" | "fabric" | "fabric_weave" | "cloth"
        | "skin_pores" | "water" | "water_ripples" | "carbon_fiber" | "brushed_metal"
    )
}

/// Validate command keys against allowed parameters and emit "did you mean ...?" on typos!
fn validate_command_args(action: &str, cmd: &Value) -> Result<(), String> {
    let Some(obj) = cmd.as_object() else { return Ok(()); };
    const META_KEYS: &[&str] = &["cmd", "action", "render", "render_opts", "include_base64"];
    const RENDER_KEYS: &[&str] = &[
        "cmd", "action", "render", "render_opts", "out", "include_base64",
        "width", "height", "mode", "sheet", "view", "yaw", "pitch", "fov", "fov_deg",
        "target", "dist", "samples", "spp", "bounces", "max_bounces", "denoise",
        "temporal", "temporal_denoise", "exposure", "aperture", "focus_dist",
        "lighting", "shadows", "ssaa", "ao_rays", "grid", "rulers", "wire", "bbox",
        "handles", "lattice", "faces", "verts", "labels", "skeleton", "title",
        "only_part", "only", "zoom_part", "zoom_bone", "zoom_box", "region", "crop", "transparent_bg", "transparent", "outline_px", "outline", "outline_color", "slice", "ref_compare", "part_compare",
        "ref_crop", "use_ref_camera", "align", "overlay", "ref_marks", "render_marks",
        "mask", "ref_mask", "shadow_reject",
        "parts", "exclude_groups", "exclude_parts", "verbose",
    ];
    let is_render_cmd = matches!(
        action,
        "render" | "inspect" | "diff" | "ref_compare" | "part_compare"
            | "anim_sheet" | "anim_video" | "turntable"
    );
    let allow_render_keys = is_render_cmd || b1(cmd.get("render"), false);
    let allowed: Option<&[&str]> = match action {
        "add_part" | "create" | "loft" | "extrude" | "lathe" | "hollow_frame" | "gem" | "card" | "leaf_card" | "foliage_card" => Some(&[
            "name", "part", "kind", "shape", "color", "pos", "center", "rot", "rotate_deg", "rot_deg", "scale",
            "flat", "flat_front", "twist_deg", "tag", "group", "parent", "mirror_x", "radius", "subdiv", "half", "size", "segs",
            "bevel", "thickness", "depth", "sides", "rings", "dome_height", "r_bot", "r_top",
            "major", "minor", "seg_u", "seg_v", "segs_u", "segs_v", "width", "length", "height", "bend_deg", "bend",
            "arch", "cup", "taper_base", "taper_tip", "pivot", "axis", "from", "to", "a", "b",
            "points", "samples", "profile", "closed_profile", "cap_start", "cap_end",
            "cap_bottom", "cap_top", "closed", "up_hint", "polygon", "init_handles", "handle_count",
            "material", "tex", "reset_meta",
        ]),
        "tube" | "ribbon" | "spike" => Some(&[
            "name", "part", "color", "flat", "group", "mirror_x", "up_hint", "radius", "rx", "ry", "width",
            "points", "samples", "sides", "profile", "closed", "cap_start", "cap_end", "thickness",
            "twist_deg", "base", "pos", "tip", "mid", "bend", "r_base", "r_mid", "r_tip",
            "material", "tex", "reset_meta",
        ]),
        "sweep" => Some(&[
            "name", "part", "profile", "profile_preset", "preset", "width", "height",
            "path", "points", "samples", "smooth", "sag", "closed_path", "closed", "closed_profile",
            "scale_start", "scale_end", "twist_deg", "taper", "cap",
            "color", "flat", "group", "mirror_x", "overwrite",
            "material", "tex", "reset_meta",
        ]),
        "array_curve" | "curve_array" => Some(&[
            "part", "template", "path", "points", "count", "spacing", "smooth", "sag",
            "closed_path", "closed", "align_tangent", "up_axis", "roll_step_deg",
            "scale_range", "jitter_deg", "tint_colors", "colors", "color_jitter",
            "merge", "prefix", "to", "group", "seed",
        ]),
        "body" | "body_hull" | "silhouette_body" => Some(&[
            "name", "part", "plan", "top", "bottom", "power", "powers", "axis",
            "samples", "sides", "smooth", "cap", "color", "flat", "group", "mirror_x", "overwrite",
            "material", "tex", "reset_meta",
        ]),
        "align_part" | "align" | "snap_align" => Some(&[
            "part", "parts", "group", "target", "my", "anchor", "to", "target_anchor",
            "axes", "match_center", "offset", "move_rig",
        ]),
        "transform" | "move" => Some(&[
            "part", "parts", "group", "translate", "delta", "offset", "rotate_deg", "rot_deg", "rot", "scale", "local", "move_rig", "mask_zone", "mask_feather",
        ]),
        "group_transform" => Some(&[
            "group", "parts", "translate", "offset", "rotate_deg", "rot_deg", "rot", "scale", "pivot", "move_rig",
        ]),
        "subdivide" => Some(&[
            "part", "parts", "group", "levels", "smooth", "crease_angle_deg", "crease_deg",
        ]),
        "decimate" => Some(&["part", "parts", "group", "target_tris", "ratio"]),
        "make_lods" | "lods" => Some(&[
            "part", "parts", "group", "ratios", "levels", "out_dir", "dir", "prefix",
            "tex_max_sizes", "max_tex_sizes", "keep_in_scene", "keep", "export_glb",
        ]),
        "game_budget" | "budget" => Some(&["part", "parts", "group"]),
        "define_material" => Some(&[
            "name", "preset", "type", "color", "tex", "use_preset_color",
            "metallic", "roughness", "opacity", "ior", "clearcoat", "clearcoat_roughness",
            "subsurface", "subsurface_color", "sss_color", "anisotropy", "aniso",
            "anisotropy_rotation", "aniso_rot", "sheen", "emissive", "emissive_strength",
            "bump_type", "bump_scale", "bump_strength", "normal_scale", "roughness_var", "double_sided",
        ]),
        "set_material" | "material" | "mat" => Some(&[
            "part", "parts", "group", "preset", "type", "material", "tex", "color", "use_preset_color",
            "metallic", "roughness", "opacity", "ior", "clearcoat", "clearcoat_roughness",
            "subsurface", "subsurface_color", "sss_color", "anisotropy", "aniso",
            "anisotropy_rotation", "aniso_rot", "sheen", "emissive", "emissive_strength",
            "bump_type", "bump_scale", "bump_strength", "normal_scale", "roughness_var", "double_sided",
            "clear_textures",
        ]),
        "set_group" => Some(&["part", "parts", "group", "to"]),
        "bbox" => Some(&["part", "parts", "group"]),
        "part_info" => Some(&["part"]),
        "bone_pos" => Some(&["bone", "name", "posed"]),
        "socket_pos" => Some(&["socket", "name", "posed"]),
        "surface_point" => Some(&["target", "part", "point", "pos", "ray_from", "ray_dir", "dir"]),
        "attach_to_socket" => Some(&["part", "parts", "group", "socket", "anchor", "my", "offset", "rot_deg", "rotate_deg", "rot", "bind"]),
        "recolor" => Some(&["part", "parts", "group", "color"]),
        "boolean" | "csg" => Some(&[
            "part", "a", "other", "b", "target", "op", "to", "out_part", "res",
            "smooth_k", "blend", "keep_dense", "decimate_tris", "keep_other", "keep",
            "flat", "color", "group",
        ]),
        "bevel" => Some(&["part", "parts", "group", "width", "amount", "segments", "segs", "angle_deg", "angle", "clamp_overlap"]),
        "shell" | "solidify" => Some(&["part", "parts", "group", "thickness", "offset"]),
        "cut_mesh" | "tailor_cut" => Some(&[
            "part", "to", "group", "overwrite", "x_min", "x_max", "y_min", "y_max", "z_min", "z_max",
            "plane", "plane_point", "plane_normal",
            "sphere_center", "sphere_radius", "sphere_inside",
            "cyl_center", "cyl_radius", "cyl_axis", "cyl_inside",
            "invert", "offset", "thickness", "hem_radius", "hem_sides", "hem_color", "hem_part", "hem_merge",
        ]),
        "inset_extrude" | "inset" | "extrude_faces" => Some(&[
            "part", "faces", "dir", "normal_dir", "angle_deg", "angle", "center", "pos", "radius",
            "inset", "extrude", "depth", "individual",
        ]),
        "array" => Some(&[
            "part", "to", "count", "offset", "rotate_deg", "rot_deg", "rot",
            "radial_axis", "radial_center", "center", "radial_angle_deg", "angle_deg",
        ]),
        "displace_detail" => Some(&["part", "parts", "group", "detail_type", "kind", "scale", "strength", "seed", "mask_zone", "mask_feather"]),
        "zone_set" => Some(&["part", "zone", "name", "mode", "verts", "box_min", "box_max", "center", "pos", "radius", "x_range", "y_range", "z_range", "sym"]),
        "zone_from_bones" => Some(&["part", "min_weight", "clear_existing", "clear"]),
        "zone_list" => Some(&["part"]),
        "sculpt_curve" => Some(&[
            "part", "points", "pts", "mode", "width_m", "width", "depth_m", "depth", "height_m",
            "snap_to_surface", "snap", "taper_ends", "samples", "pinch", "sym", "mask_zone", "mask_feather",
        ]),
        "deform_arap" => Some(&["part", "handles", "iterations", "iters", "rigidity", "sym", "mask_zone", "mask_feather"]),
        "subdivide_zone" => Some(&["part", "zone", "zones", "box_min", "box_max", "center", "pos", "radius", "levels", "smooth"]),
        "fit_2d" => Some(&["part", "landmarks", "front_silhouette", "side_silhouette", "preserve_details", "strength", "sym", "mask_zone", "mask_feather"]),
        "tex_displace" => Some(&[
            "part", "canvas", "tex", "name", "channel", "strength_m", "strength", "mid_level",
            "adaptive_subdiv", "max_levels", "levels", "grad_threshold", "mask_zone", "mask_feather",
        ]),
        "inflate_2d_shape" => Some(&[
            "name", "part", "mask_canvas", "canvas", "tex", "points", "pts", "size", "width", "height",
            "thickness_m", "thickness", "profile", "res", "relief_m", "relief", "bend_curve", "curve",
            "color", "flat", "group", "material", "reset_meta",
        ]),
        "hair_groom" | "fur_groom" => Some(&[
            "name", "part", "scalp_part", "scalp", "target", "scalp_zone", "guides", "card_count", "count",
            "style", "segments", "segs", "gravity", "flyaways", "seed", "color", "root_color", "tip_color",
            "texture_canvas", "tex", "group", "material", "transfer_rig", "k", "smooth_iters", "reset_meta",
        ]),
        "cloth_fit" | "cloth_drape" => Some(&[
            "part", "target", "targets", "offset_mm", "offset", "stiffness", "drape_steps", "steps",
            "gravity", "pin_zone", "pin_top_pct", "transfer_rig", "k", "smooth_iters",
        ]),
        "rig_apply_pose_as_rest" | "pose_to_rest" => Some(&[]),
        "rig_inspect" | "rig_xray" => Some(&[
            "width", "height", "zoom_bone", "zoom_part", "zoom", "labels", "out", "include_base64",
        ]),
        "sculpt" | "grab" | "inflate" | "deflate" | "smooth" | "flatten" | "pinch" | "crease" | "stroke" | "noise" | "paint" | "deform" | "paint_fill" | "paint_faces" | "paint_region" => Some(&[
            "part", "parts", "group", "brush", "op", "pos", "center", "radius", "falloff", "sym",
            "mask_x", "mask_y", "mask_z", "mask_zone", "mask_feather", "delta", "amount", "strength", "global", "iters", "lambda",
            "taubin", "normal", "points", "from", "to", "depth", "pinch", "amp", "freq", "seed",
            "octaves", "color", "color2", "mix_mode", "mix", "jitter", "hue_jitter", "sat_jitter",
            "noise_freq", "per_face", "faces", "box_min", "box_max", "normal_dir", "min_dot", "max_dot",
            "kind", "modifier", "axis", "pivot", "angle_deg",
        ]),
        "clay_init" => Some(&["part", "group", "res"]),
        "clay_list" => Some(&["part"]),
        "clay_add" => Some(&[
            "part", "id", "shape", "op", "blend", "k", "mirror_x", "color", "noise_amp", "noise_freq",
            "noise_seed", "center", "pos", "radii", "scale", "rotate_deg", "rot_deg", "rot", "a", "b", "r_a", "r_b",
            "radius", "half", "size", "bevel", "major", "minor", "thickness", "tube", "points", "point",
            "normal", "height", "length", "build", "res", "project_iters", "flat", "decimate_tris", "group",
        ]),
        "rig_template" | "rig_init" => Some(&["preset", "kind", "auto_fit", "floor_y", "fingers", "hands", "fit_mode", "preserve_custom", "keep_sockets"]),
        "rig_add_bone" => Some(&["name", "parent", "head", "tail", "roll_deg"]),
        "rig_remove_bone" => Some(&["bone", "name"]),
        "rig_add_socket" => Some(&["name", "socket", "bone", "pos", "offset", "rot_deg", "rotate_deg", "rot"]),
        "rig_remove_socket" => Some(&["name", "socket"]),
        "rig_transform" => Some(&["translate", "offset", "rotate_deg", "rot_deg", "rot", "scale", "pivot"]),
        "rig_auto_bind" => Some(&["mode", "joint_blend", "joint_radius", "include_base", "overwrite", "only_unbound", "floating_parts"]),
        "rig_bind_part" => Some(&["part", "parts", "group", "bone", "socket", "snap", "anchor", "offset", "rot_deg", "rotate_deg", "rot"]),
        "rig_skin_part" => Some(&["part", "parts", "group", "bones", "mode", "joint_blend", "joint_radius"]),
        "rig_transfer_weights" => Some(&["part", "parts", "group", "source", "from", "sources", "source_group", "k", "neighbors", "smooth_iters", "smooth", "max_dist"]),
        "rig_set_weights" => Some(&["part", "bone", "weight", "verts", "center", "pos", "radius"]),
        "pose_set" => Some(&["bone", "clear", "pos", "poses", "rot", "rot_deg", "rotate_deg", "scale"]),
        "anim_create" => Some(&["name", "duration", "fps", "looping"]),
        "anim_delete" => Some(&["clip", "name"]),
        "anim_preset" => Some(&["preset", "kind", "name", "duration", "stride", "arm_swing", "bounce", "height", "lean", "fps"]),
        "anim_keyframe" => Some(&["clip", "name", "keyframes", "bone", "time", "rot_deg", "rotate_deg", "rot", "pos", "scale", "extend"]),
        "anim_get" => Some(&["clip", "name", "bone", "time_min", "time_max"]),
        "anim_delete_keyframe" => Some(&["clip", "name", "bone", "time", "time_min", "time_max"]),
        "anim_ik" => Some(&[
            "clip", "name", "target", "bone", "socket", "keys", "pos", "pole",
            "keep_end_orient", "end_rot_deg", "ease", "samples", "weight", "use_tail", "extend", "apply_pose",
        ]),
        "anim_sheet" => Some(&["clip", "name", "frames", "floor_y"]),
        "anim_video" | "turntable" => Some(&["clip", "name", "turntable", "frames", "fps", "speed", "qp", "path"]),
        "light_add" => Some(&["name", "kind", "type", "pos", "target", "color", "intensity", "size", "width", "height", "visible"]),
        "light_delete" => Some(&["name"]),
        "light_list" | "light_clear" => Some(&[]),
        "set_environment" => Some(&[
            "env_top", "env_bot", "env_strength", "floor_enabled", "floor_y",
            "floor_color", "floor_roughness", "floor_metallic", "exposure", "aperture", "focus_dist",
        ]),
        "anim_diagnose" => Some(&["clip", "name", "floor_y"]),
        "morph_save" => Some(&["part", "name", "base_snapshot", "target_part", "restore_base"]),
        "morph_set" => Some(&["part", "name", "weight", "weights"]),
        "morph_list" => Some(&["part"]),
        "clay_build" => Some(&["part", "res", "project_iters", "smooth_iters", "flat", "decimate_tris", "group", "material", "tex", "reset_meta"]),
        "clay_remove" => Some(&["part", "id"]),
        "duplicate" | "dup" => Some(&["part", "from", "to", "name", "offset", "translate", "rot", "rotate_deg", "rot_deg", "scale", "mirror_x", "mirror_y", "mirror_z", "color", "group", "overwrite"]),
        "merge" | "join" => Some(&["into", "part", "parts", "keep", "weld", "overwrite"]),
        "mirror" => Some(&["part", "axis"]),
        "mirror_part" => Some(&["part", "from", "to", "name", "axis", "color", "group", "overwrite"]),
        "symmetrize" => Some(&["part", "axis"]),
        "conform" | "shrinkwrap" | "wrap" => Some(&["part", "target", "mode", "dir", "offset", "surface_offset", "strength"]),
        "conform_group" => Some(&["parts", "target", "dir", "offset", "surface_offset", "layer_step"]),
        "place_on" | "snap_to_surface" => Some(&["part", "target", "point", "pos", "ray_from", "ray_dir", "dir", "offset", "surface_offset", "sink", "align_normal", "up_axis", "spin", "spin_deg", "scale"]),
        "scatter_on" => Some(&[
            "part", "template", "target", "prefix", "to", "group", "count", "min_dist", "normal_min_y", "normal_max_y",
            "y_range", "box_min", "box_max", "clean_old", "offset", "surface_offset", "sink", "align_normal", "up_axis", "up_blend",
            "scale_range", "yaw_jitter_deg", "pitch_range", "roll_range", "merge", "tint_colors", "colors", "color_jitter", "seed",
        ]),
        "shade" => Some(&["part", "parts", "group", "flat", "smooth", "mode", "normal_target", "normal_blend"]),
        "uv_unwrap" => Some(&[
            "part", "parts", "group", "mode", "scale", "uv_scale", "tile_size",
            "offset", "uv_offset", "rotate_deg", "rot_deg", "angle_deg", "uv_rotate_deg", "flip_u", "flip_v",
        ]),
        "uv_transform" => Some(&[
            "part", "parts", "group", "scale", "uv_scale",
            "offset", "uv_offset", "rotate_deg", "rot_deg", "angle_deg", "uv_rotate_deg", "flip_u", "flip_v",
        ]),
        "tex_new" => Some(&["name", "tex", "size", "width", "height", "tile", "bg", "color", "alpha", "bg_height", "height_val", "rough", "roughness", "metallic", "metal", "emissive"]),
        "tex_load" => Some(&["name", "tex", "path", "channel", "tile"]),
        "tex_from_part" => Some(&["name", "tex", "part", "tile"]),
        "tex_list" => Some(&[]),
        "tex_delete" => Some(&["name", "tex"]),
        "tex_transform" => Some(&["name", "tex", "translate", "tx", "ty", "x", "y", "rotate_deg", "rot_deg", "angle_deg", "angle", "rot", "scale", "sx", "sy"]),
        "tex_pop_transform" | "tex_reset_transform" | "tex_layer_begin" => Some(&["name", "tex"]),
        "tex_layer_end" => Some(&["name", "tex", "opacity", "alpha", "blend", "blur"]),
        "tex_clip" => Some(&["name", "tex", "points", "pts", "d", "path", "cx", "cy", "x", "y", "r", "radius", "rx", "ry", "w", "width", "h", "height", "corner_radius"]),
        "tex_unclip" => Some(&["name", "tex", "all"]),
        "tex_fill" | "tex_poly" | "tex_path" | "tex_rect" | "tex_round_rect"
        | "tex_circle" | "tex_ellipse" | "tex_arc" | "tex_line" | "tex_brush" | "tex_text" => Some(&[
            "name", "tex", "points", "pts", "d", "path", "rect", "x", "y", "w", "width", "h", "rect_height",
            "cx", "cy", "r", "radius", "rx", "ry", "angle_deg", "angle", "start_deg", "end_deg", "pie", "closed",
            "x0", "y0", "x1", "y1", "smooth", "len", "length", "text", "size", "align", "letter_spacing", "thickness",
            "color", "fill", "grad", "gradient", "alpha", "blend", "stroke", "stroke_width", "line_width",
            "cap", "join", "dash", "shadow", "blur", "stroke_only", "clip_next",
            "height", "pbr_height", "elevation", "height_grad", "height_blend", "height_alpha",
            "rough", "roughness", "rough_grad", "roughness_grad", "rough_alpha",
            "metallic", "metal", "metallic_grad", "metallic_alpha",
            "emissive", "emissive_strength", "emissive_alpha", "ao", "ao_alpha",
            "bevel", "bevel_steps", "bevel_edge_h", "bevel_highlight", "bevel_highlight_width", "tilt",
        ]),
        "tex_blade" => Some(&[
            "name", "tex", "x", "y", "len", "length", "width", "w", "angle_deg", "angle", "bend",
            "colors", "color", "color2", "tip_color", "height", "pbr_height", "elevation", "height_range", "rough", "roughness", "shadow", "alpha",
        ]),
        "tex_crack" => Some(&["name", "tex", "points", "pts", "width", "color", "depth", "rough", "roughness"]),
        "tex_scatter" => Some(&[
            "name", "tex", "kind", "shape", "count", "grid", "centers", "region", "colors", "color",
            "len", "width", "height", "rough", "angle", "alpha", "bend",
            "wind_freq", "wind_amp", "wind_base_deg", "shadow", "seed",
        ]),
        "tex_noise" => Some(&[
            "name", "tex", "kind", "noise", "channel", "freq", "octaves", "oct", "seed",
            "warp_amp", "warp_freq", "min", "min_val", "max", "max_val", "ramp", "colors",
            "blend", "alpha", "preserve_alpha", "cols", "rows", "mortar",
        ]),
        "tex_expr" => Some(&["name", "tex", "channel", "expr", "blend", "alpha", "preserve_alpha"]),
        "tex_filter" => Some(&[
            "name", "tex", "filter", "kind", "channel", "radius", "strength", "amount", "amp",
            "min", "black", "max", "white", "gamma", "hue", "sat", "light", "val", "color", "freq", "seed",
        ]),
        "tex_bake" => Some(&[
            "name", "tex", "normal_strength", "strength", "normal_format", "smooth_height",
            "ao_strength", "ao_radius", "ao_to_albedo", "micro_grain", "alpha_bleed", "recompute_normal",
        ]),
        "tex_bake_mesh" => Some(&[
            "name", "tex", "part", "parts", "group", "ao_rays", "rays", "ao_dist", "dist",
            "self_only", "write_ao", "curvature_channel", "curv_channel", "gradient_channel", "grad_channel",
            "bake_thickness", "thickness_dist", "thickness_channel", "thick_channel",
            "padding", "pad", "curvature_contrast", "contrast", "seed",
        ]),
        "tex_project" => Some(&[
            "name", "tex", "decal", "source", "from", "part", "parts", "group",
            "origin", "pos", "dir", "view", "up", "width", "height", "size",
            "max_angle_deg", "max_angle", "opacity", "alpha", "blend", "mirror_x",
            "project_height", "project_rough", "project_metallic", "project_emissive",
            "padding", "pad",
        ]),
        "tex_project_multiview" => Some(&[
            "name", "tex", "part", "parts", "group", "views", "blend_power", "opacity", "alpha", "padding", "pad",
        ]),
        "tex_zone_mask" => Some(&[
            "name", "tex", "part", "zone", "zones", "mask_name", "feather", "mask_feather", "blur_px", "blur", "padding", "pad", "channel",
        ]),
        "tex_inspect" => Some(&[
            "name", "tex", "view", "tile_2x2", "light", "lighting", "light_pos", "spec",
            "normal_strength", "normal_format", "size", "width", "out", "include_base64",
        ]),
        "tex_apply" => Some(&[
            "name", "tex", "part", "parts", "group", "normal_scale", "normal_strength",
            "roughness", "roughness_scale", "metallic", "metallic_scale", "emissive_strength", "alpha_mode", "tint", "keep_vertex_color",
            "uv_mode", "tile_size", "scale", "uv_scale", "offset", "uv_offset",
            "rotate_deg", "rot_deg", "angle_deg", "uv_rotate_deg", "flip_u", "flip_v",
        ]),
        "tex_export" => Some(&["name", "tex", "dir", "prefix", "path", "out", "map", "maps", "size", "normal_format"]),
        "tex_uv_guide" => Some(&["part", "size", "width", "background", "bg", "canvas", "tex", "show_zones", "zones", "out", "include_base64"]),
        "tex_fbm" => Some(&["u", "v", "x", "y", "freq", "octaves", "oct", "seed"]),
        "tex_voronoi" => Some(&["u", "v", "x", "y", "freq", "jitter", "seed"]),
        "paint_wear" | "cavity_wear" => Some(&["part", "parts", "group", "cavity_color", "cavity_strength", "edge_color", "edge_strength"]),
        "bake_ao" => Some(&["part", "parts", "group", "radius", "strength"]),
        "delete" | "remove" => Some(&["part", "parts", "group"]),
        "rename" => Some(&["part", "from", "to", "overwrite"]),
        "visible" => Some(&["part", "parts", "group", "visible"]),
        "lock_part" => Some(&["part", "parts", "group", "lock", "locked"]),
        "group_visible" | "solo_group" => Some(&["group", "visible", "solo"]),
        "lattice_init" => Some(&["part", "nx", "ny", "nz", "pad"]),
        "lattice_bake" | "lattice_clear" => Some(&["part"]),
        "handles_init" => Some(&["part", "count"]),
        "handle_move" => Some(&["part", "id", "delta", "along_normal", "radius", "falloff", "sym", "mask_x", "mask_y", "mask_z"]),
        "wrap_band" | "band" => Some(&["name", "part", "target", "y", "height", "thickness", "offset", "surface_offset", "sides", "tilt_x_deg", "color", "flat", "group", "material", "tex", "reset_meta"]),
        "export" => Some(&["path", "out", "format", "bake_pose"]),
        "import_mesh" | "import" | "load_mesh" | "import_glb" | "import_obj" | "import_stl" => Some(&[
            "path", "name", "prefix", "group", "replace", "merge_primitives",
            "normalize_height", "height", "scale", "ground", "center",
            "rotate_deg", "rot_deg", "rot", "import_rig", "import_animations",
            "import_textures", "bake_vertex_colors", "split_islands",
        ]),
        "mesh_diagnose" => Some(&["part", "parts", "group"]),
        "mesh_repair" => Some(&[
            "part", "parts", "group", "weld", "weld_eps", "remove_degenerate", "fix_normals",
            "fill_holes", "max_hole_edges", "ground", "recenter",
        ]),
        "split_islands" => Some(&["part", "min_tris", "prefix", "group", "delete_source", "weld_check"]),
        "bake_textures" => Some(&["part", "parts", "group", "clear_all_maps"]),
        "list_parts" | "parts" => Some(&["group", "prefix"]),
        "docs" => Some(&[
            "topic", "topics", "query", "queries", "command", "cmds", "commands", "filter",
            "regex", "limit", "include_related_schemas", "related",
        ]),
        "new" | "project_new" => Some(&["name", "clear_ref", "clear_prelude", "clear_cache", "keep_textures"]),
        "stats" | "status" => Some(&["full", "verbose", "include_parts"]),
        "batch" => Some(&["commands", "atomic", "include_results"]),
        "script" | "eval" | "py" => Some(&["code", "path", "paths", "params", "no_prelude", "rollback", "out"]),
        "stage" => Some(&["name", "key", "deps"]),
        "stage_end" => Some(&["name"]),
        "module_begin" => Some(&["name", "group"]),
        "module_end" => Some(&["name", "group", "auto_bind"]),
        "set_var" => Some(&["key", "name", "value", "vars"]),
        "get_var" => Some(&["key", "name", "default"]),
        "vars" => Some(&[]),
        "lattice_move" => Some(&["part", "id", "ijk", "delta", "sym_x", "moves"]),
        "move_verts" | "nudge_verts" => Some(&["part", "ids", "delta", "sym_x"]),
        "ref_set" | "reference" => Some(&["path"]),
        "ref_calibrate" | "calibrate" => Some(&["reset", "height", "world_height", "crop", "center_x", "unit_height", "unit_y"]),
        "ref_point" | "world_point" | "point" => Some(&["x", "y"]),
        "ref_ruler" | "ruler" | "caliper" => Some(&["spans", "p0", "p1", "label", "crop", "out", "width", "height", "unit_height", "bg"]),
        "ref_solve_camera" | "solve_camera" => Some(&[
            "reset", "fov_deg", "fov", "fix_fov", "ortho", "yaw", "pitch", "dist", "target",
            "ortho_half_h", "ground_ellipse", "ellipse_ratio", "pairs", "part_pairs", "apply",
            "fit_silhouette", "auto", "manual", "mask", "ref_mask", "shadow_reject", "exclude_groups", "exclude_parts", "parts",
        ]),
        "ref_unproject" | "unproject" => Some(&["part", "target", "depth", "plane_x", "plane_y", "plane_z", "z", "points", "x", "u", "y", "v"]),
        "ref_measure_feature" | "measure_feature" => Some(&["crop", "color", "tolerance", "slices"]),
        "ref_analyze" | "analyze" | "ref_normals" | "ref_depth" => Some(&["crop", "width", "height", "out"]),
        "ref_trace_seed" => Some(&["name", "crop", "color", "tolerance", "samples", "closed", "line_color", "width", "height", "bg", "out"]),
        "ref_trace_set" | "ref_trace" => Some(&["name", "points", "closed", "line_color", "color", "verified", "crop", "width", "height", "bg", "out"]),
        "ref_trace_edit" => Some(&["name", "move", "delete", "insert", "closed", "verified", "crop", "width", "height", "bg", "out"]),
        "ref_trace_clear" => Some(&["name"]),
        "ref_trace_view" => Some(&["names", "active", "crop", "width", "height", "bg", "out"]),
        "ref_trace_to_3d" => Some(&["name", "kind", "z_ratio", "z", "rings", "center_on_trace", "build", "part", "color", "flat", "depth", "bevel", "radius", "sides", "profile", "flat_front", "group", "material", "tex", "reset_meta"]),
        "fit_to_ref" | "fit_part_to_ref" => Some(&["part", "ref_crop", "crop", "color", "tolerance", "strength", "sym_x", "scale_z"]),
        "ref_contour" | "contour" => Some(&["crop", "color", "tolerance", "samples", "map_box"]),
        "ref_pick" | "pick_color" => Some(&["x", "y", "x1", "y1", "radius"]),
        "ref_palette" | "palette" => Some(&["count"]),
        "ref_measure" => Some(&["crop"]),
        "ref_grid" | "ref_crop" => Some(&["crop", "divisions", "width", "height", "palette", "out"]),
        "render" | "inspect" | "diff" | "ref_compare" | "part_compare" => Some(&["snapshot", "baseline"]),
        _ => None,
    };
    if let Some(cmd_keys) = allowed {
        for key in obj.keys() {
            if META_KEYS.contains(&key.as_str())
                || cmd_keys.contains(&key.as_str())
                || (allow_render_keys && RENDER_KEYS.contains(&key.as_str()))
            {
                continue;
            }
            let semantic_hint: Option<&str> = match key.as_str() {
                "tube" | "tube_radius" | "minor_radius" => Some("thickness"),
                "segments" | "subdivisions" => {
                    if cmd_keys.contains(&"segments") { Some("segments") }
                    else if cmd_keys.contains(&"sides") { Some("sides") }
                    else if cmd_keys.contains(&"segs") { Some("segs") }
                    else if cmd_keys.contains(&"subdiv") { Some("subdiv") }
                    else { None }
                }
                "diameter" => Some("radius"),
                "position" | "origin" | "location" => if cmd_keys.contains(&"pos") { Some("pos") } else if cmd_keys.contains(&"center") { Some("center") } else { None },
                "rotation" | "angles" => if cmd_keys.contains(&"rot_deg") { Some("rot_deg") } else if cmd_keys.contains(&"rotate_deg") { Some("rotate_deg") } else if cmd_keys.contains(&"rot") { Some("rot") } else { None },
                "align" => if cmd_keys.contains(&"my") { Some("my") } else { None },
                "out" => if cmd_keys.contains(&"path") { Some("path") } else { None },
                "single" => if allow_render_keys { Some("sheet") } else { None },
                _ => None,
            };
            if let Some(hint) = semantic_hint.filter(|h| cmd_keys.contains(h) || (allow_render_keys && RENDER_KEYS.contains(h))) {
                return Err(format!("unknown argument '{key}' for '{action}'; did you mean '{hint}'?"));
            }
            let best = if allow_render_keys {
                cmd_keys.iter().chain(RENDER_KEYS.iter())
                    .map(|&cand| (cand, levenshtein(key, cand)))
                    .min_by_key(|&(_, d)| d)
            } else {
                cmd_keys.iter()
                    .map(|&cand| (cand, levenshtein(key, cand)))
                    .min_by_key(|&(_, d)| d)
            };
            if let Some((cand, d)) = best {
                let max_len = key.len().max(cand.len());
                if d <= 2 && d * 2 < max_len {
                    return Err(format!("unknown argument '{key}' for '{action}'; did you mean '{cand}'?"));
                }
            }
            let valid_shown: Vec<&str> = if allow_render_keys {
                RENDER_KEYS.iter().chain(cmd_keys.iter()).copied().collect()
            } else {
                cmd_keys.to_vec()
            };
            return Err(format!("unknown argument '{key}' for '{action}' (valid: {:?})", valid_shown));
        }
    }
    Ok(())
}

fn parse_rot_deg(cmd: &Value) -> Result<Vec3, String> {
    let rv = cmd.get("rotate_deg").filter(|v| !v.is_null())
        .or_else(|| cmd.get("rot_deg").filter(|v| !v.is_null()))
        .or_else(|| cmd.get("rot").filter(|v| !v.is_null()));
    Ok(Vec3::from_arr(f3_strict(rv, [0.0, 0.0, 0.0], "rot_deg", false)?))
}

fn bbox_json_from_mesh(m: &crate::mesh::Mesh) -> Value {
    let bb = m.bbox();
    if !bb.is_valid() {
        return json!({ "min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0], "center": [0.0, 0.0, 0.0], "size": [0.0, 0.0, 0.0] });
    }
    let c = bb.center();
    let s = bb.size();
    json!({
        "min": [round3(bb.min.x), round3(bb.min.y), round3(bb.min.z)],
        "max": [round3(bb.max.x), round3(bb.max.y), round3(bb.max.z)],
        "center": [round3(c.x), round3(c.y), round3(c.z)],
        "size": [round3(s.x), round3(s.y), round3(s.z)],
    })
}

fn attach_bbox(resp: &mut Value, m: &crate::mesh::Mesh) {
    let bj = bbox_json_from_mesh(m);
    if let (Some(obj), Some(bobj)) = (resp.as_object_mut(), bj.as_object()) {
        for (k, v) in bobj {
            obj.insert(k.clone(), v.clone());
        }
    }
}

fn glob_match(pat: &str, text: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Automatically re-bake & re-register any dirty 2D `TexCanvas` that is already bound into `scene.textures`
/// so iterative `tex_expr`/`tex_project`/`tex_filter` tweaks are always live on the next render or export!
fn sync_dirty_applied_textures(state: &mut ProjectState) {
    let dirty_names: Vec<String> = state.tex_canvases.iter()
        .filter(|(cname, c)| c.dirty && state.scene.textures.contains_key(&format!("tex:{cname}:albedo")))
        .map(|(cname, _)| cname.clone())
        .collect();
    for cname in dirty_names {
        let alb_key = format!("tex:{cname}:albedo");
        if let Some(arc_c) = state.tex_canvases.get_mut(&cname) {
            let canvas = std::sync::Arc::make_mut(arc_c);
            if let Ok((_, _, _, k_em)) = canvas.register_into_scene(&mut state.scene) {
                let has_alpha = canvas.has_alpha;
                for p in state.scene.parts.values_mut() {
                    if p.material.albedo_tex.as_deref() == Some(alb_key.as_str()) {
                        if let Some(ref ke) = k_em {
                            p.material.emissive_tex = Some(ke.clone());
                            if p.material.emissive_strength <= 0.0 {
                                p.material.emissive_strength = 1.2;
                            }
                        }
                        if has_alpha && p.material.alpha_mode.eq_ignore_ascii_case("opaque") {
                            p.material.alpha_mode = "MASK".into();
                        }
                    }
                }
            }
        }
    }
}

/// Bind an authored `TexCanvas` OR an embedded `tex:<name>:*` scene texture onto a single part.
fn apply_tex_to_part_inline(
    state: &mut ProjectState,
    part_name: &str,
    tex_name: &str,
    uv_mode_opt: Option<&str>,
    keep_vc: bool,
) -> Result<(), String> {
    let (k_alb, k_nrm, k_orm, k_em, has_alpha) = if state.tex_canvases.contains_key(tex_name) {
        let canvas = std::sync::Arc::make_mut(state.tex_canvases.get_mut(tex_name).unwrap());
        let (ka, kn, ko, ke) = canvas.register_into_scene(&mut state.scene)?;
        (ka, kn, ko, ke, canvas.has_alpha)
    } else {
        let ka = format!("tex:{tex_name}:albedo");
        if !state.scene.textures.contains_key(&ka) {
            return Err(format!("texture '{tex_name}' not found in canvases or scene textures"));
        }
        let kn = format!("tex:{tex_name}:normal");
        let ko = format!("tex:{tex_name}:orm");
        let ke = format!("tex:{tex_name}:emissive");
        let ha = state.scene.textures.get(&ka).map(|t| t.rgba.iter().skip(3).step_by(4).any(|&a| a < 250)).unwrap_or(false);
        (
            ka,
            if state.scene.textures.contains_key(&kn) { kn } else { String::new() },
            if state.scene.textures.contains_key(&ko) { ko } else { String::new() },
            if state.scene.textures.contains_key(&ke) { Some(ke) } else { None },
            ha,
        )
    };
    let p = state.scene.parts.get_mut(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
    if let Some(um) = uv_mode_opt {
        let mut uo = crate::modeling::UvOptions::default();
        uo.mode = um.to_string();
        crate::modeling::uv_unwrap_mesh_ex(&mut p.mesh, &uo);
        p.uv_recipe = Some(crate::scene::UvRecipe {
            mode: uo.mode, tile_size: uo.tile_size, scale_u: uo.scale_u, scale_v: uo.scale_v,
            offset_u: uo.offset_u, offset_v: uo.offset_v, rotate_deg: uo.rotate_deg, flip_u: uo.flip_u, flip_v: uo.flip_v,
        });
    } else if p.mesh.uvs.len() != p.mesh.positions.len() {
        let mut uo = crate::modeling::UvOptions::default();
        uo.mode = "world_box".into();
        crate::modeling::uv_unwrap_mesh_ex(&mut p.mesh, &uo);
        p.uv_recipe = Some(crate::scene::UvRecipe {
            mode: uo.mode, tile_size: uo.tile_size, scale_u: uo.scale_u, scale_v: uo.scale_v,
            offset_u: uo.offset_u, offset_v: uo.offset_v, rotate_deg: uo.rotate_deg, flip_u: uo.flip_u, flip_v: uo.flip_v,
        });
    }
    if !keep_vc {
        for c in &mut p.mesh.colors { *c = [1.0, 1.0, 1.0]; }
        p.mesh.face_colors.clear();
    }
    p.material.albedo_tex = Some(k_alb);
    if !k_nrm.is_empty() { p.material.normal_tex = Some(k_nrm); }
    if !k_orm.is_empty() { p.material.mr_tex = Some(k_orm); }
    p.material.roughness = 1.0;
    p.material.metallic = 1.0;
    p.material.bump_type.clear();
    p.material.bump_strength = 0.0;
    if let Some(ke) = k_em {
        p.material.emissive_tex = Some(ke);
        if p.material.emissive_strength <= 0.0 { p.material.emissive_strength = 1.2; }
    }
    if has_alpha && p.material.alpha_mode.eq_ignore_ascii_case("opaque") {
        p.material.alpha_mode = "MASK".into();
        p.material.double_sided = true;
    }
    Ok(())
}

/// Apply an inline `material` spec (named palette entry, built-in preset, or inline dict) to a part.
fn apply_inline_material_and_tex(
    state: &mut ProjectState,
    part_name: &str,
    cmd: &Value,
    had_explicit_color: bool,
) -> Result<(), String> {
    if let Some(mv) = cmd.get("material").filter(|v| !v.is_null()) {
        if let Some(mname) = mv.as_str() {
            let trimmed = mname.trim();
            if let Some(pal_mat) = state.scene.materials.get(trimmed).cloned() {
                let pal_col = state.scene.material_colors.get(trimmed).copied();
                let pal_tex = state.scene.material_tex.get(trimmed).cloned();
                if let Some(p) = state.scene.parts.get_mut(part_name) {
                    p.material = pal_mat;
                    if !had_explicit_color {
                        if let Some(c) = pal_col {
                            p.mesh.set_color(c);
                        }
                    }
                }
                if let Some(tn) = pal_tex {
                    apply_tex_to_part_inline(state, part_name, &tn, None, had_explicit_color)?;
                }
            } else if crate::scene::Material::is_valid_preset(trimmed) {
                let pm = crate::scene::Material::from_preset(trimmed);
                if let Some(p) = state.scene.parts.get_mut(part_name) {
                    p.material = pm;
                    if !had_explicit_color {
                        if let Some(pc) = crate::scene::Material::preset_default_color(trimmed) {
                            p.mesh.set_color(pc);
                        }
                    }
                }
            } else {
                return Err(format!("unknown material '{trimmed}': define with define_material() or use a built-in preset"));
            }
        } else if let Some(mobj) = mv.as_object() {
            let mut mat_cmd = mobj.clone();
            mat_cmd.insert("cmd".into(), json!("set_material"));
            mat_cmd.insert("part".into(), json!(part_name));
            let prev_s = state.suppress_undo;
            state.suppress_undo = true;
            let res = execute(state, &Value::Object(mat_cmd));
            state.suppress_undo = prev_s;
            res?;
        } else {
            return Err("'material' must be a material/preset name string or parameter object".into());
        }
    }
    if let Some(tn) = cmd.get("tex").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
        apply_tex_to_part_inline(state, part_name, tn.trim(), None, had_explicit_color)?;
    }
    Ok(())
}

/// Pre-validate inline `material` and `tex` arguments BEFORE mutating scene state!
fn prevalidate_inline_material_and_tex(state: &ProjectState, cmd: &Value) -> Result<(), String> {
    if let Some(mv) = cmd.get("material").filter(|v| !v.is_null()) {
        if let Some(ms) = mv.as_str() {
            let trimmed = ms.trim();
            if !trimmed.is_empty()
                && !state.scene.materials.contains_key(trimmed)
                && !crate::scene::Material::is_valid_preset(trimmed)
            {
                return Err(format!("unknown material '{trimmed}': define with define_material() or use a built-in preset"));
            }
        } else if !mv.is_object() {
            return Err("'material' must be a material/preset name string or parameter object".into());
        }
    }
    if let Some(tn) = cmd.get("tex").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let scene_alb = format!("tex:{tn}:albedo");
        if !state.tex_canvases.contains_key(tn) && !state.scene.textures.contains_key(&scene_alb) {
            return Err(format!("texture '{tn}' not found in canvases or scene textures"));
        }
    }
    Ok(())
}

/// Record a newly created/updated part in the active `module_begin()` scope and auto-assign its group if empty.
#[inline]
fn track_active_module_part(state: &mut ProjectState, part: &mut Part) {
    if let Some(ref mut am) = state.active_module {
        if part.group.is_empty() {
            part.group = am.group.clone();
        }
        am.touched_parts.insert(part.name.clone());
    }
}

/// Insert a new part or cleanly rebuild an existing part while preserving material (+ 2D textures),
/// group, parent, visibility, `normal_target`, `uv_recipe`, and skinning (unless `reset_meta=true`)!
#[allow(clippy::too_many_arguments)]
fn insert_or_replace_part(
    state: &mut ProjectState,
    name: &str,
    mut mesh: crate::mesh::Mesh,
    tag: &str,
    cmd: &Value,
    had_explicit_color: bool,
    default_double_sided: bool,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    prevalidate_inline_material_and_tex(state, cmd)?;
    let reset_meta = b1(cmd.get("reset_meta"), false);
    let existing_snap = if !reset_meta {
        state.scene.parts.get(name).map(|ep| (
            ep.material.clone(),
            ep.group.clone(),
            ep.parent.clone(),
            ep.visible,
            ep.uv_recipe.clone(),
            ep.mesh.normal_target.clone(),
            ep.mesh.normal_blend,
            ep.sdf.clone(),
            !ep.mesh.morph_targets.is_empty(),
            !ep.mesh.zones.is_empty(),
            ep.mesh.positions.len(),
        ))
    } else {
        None
    };

    let skin_snap = snapshot_part_skin(state, name);
    restore_part_skin(&mut mesh, skin_snap);

    let explicit_group = cmd.get("group").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string());
    let explicit_parent = cmd.get("parent").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string());
    let explicit_flat_true = cmd.get("flat").and_then(|v| v.as_bool()) == Some(true);
    let has_builtin_uvs = !mesh.uvs.is_empty() && mesh.uvs.len() == mesh.positions.len();

    let mut p = Part::new(name, mesh, tag);
    if default_double_sided {
        p.material.double_sided = true;
    }

    if let Some((old_mat, old_grp, old_par, old_vis, old_uvr, old_nt, old_nb, old_sdf, had_morphs, had_zones, old_nv)) = existing_snap {
        p.material = old_mat;
        p.group = explicit_group.unwrap_or(old_grp);
        p.parent = explicit_parent.unwrap_or(old_par);
        p.visible = old_vis;
        p.uv_recipe = if has_builtin_uvs { None } else { old_uvr };
        if tag == "clay" {
            p.sdf = old_sdf;
        }
        if !explicit_flat_true && !old_nt.is_empty() && old_nb > 1e-4 {
            p.mesh.normal_target = old_nt;
            p.mesh.normal_blend = old_nb;
            p.mesh.flat_shading = false;
            p.mesh.compute_normals();
        }
        // Prevent preserved 2D albedo textures from being accidentally multiplied by default beige vertex color!
        if p.material.albedo_tex.is_some() && !had_explicit_color && cmd.get("material").is_none() {
            for c in &mut p.mesh.colors { *c = [1.0, 1.0, 1.0]; }
            p.mesh.face_colors.clear();
        }
        // Auto-reapply saved UV recipe if rebuilt primitive came out UV-less while still textured!
        if p.mesh.uvs.len() != p.mesh.positions.len() && !p.mesh.positions.is_empty() {
            if let Some(ref uvr) = p.uv_recipe {
                let uo = crate::modeling::UvOptions {
                    mode: uvr.mode.clone(), tile_size: uvr.tile_size, scale_u: uvr.scale_u, scale_v: uvr.scale_v,
                    offset_u: uvr.offset_u, offset_v: uvr.offset_v, rotate_deg: uvr.rotate_deg, flip_u: uvr.flip_u, flip_v: uvr.flip_v,
                };
                crate::modeling::uv_unwrap_mesh_ex(&mut p.mesh, &uo);
            } else if p.material.has_textures() {
                let mut uo = crate::modeling::UvOptions::default();
                uo.mode = "world_box".into();
                crate::modeling::uv_unwrap_mesh_ex(&mut p.mesh, &uo);
            }
        }
        if had_morphs && p.mesh.positions.len() != old_nv {
            warnings.push(format!("rebuilding '{name}' changed vertex count ({old_nv} -> {}); previous morph_targets were cleared", p.mesh.positions.len()));
        }
        if had_zones && p.mesh.zones.is_empty() {
            warnings.push(format!("rebuilding '{name}' cleared previous semantic zones; re-run zone_set/zone_from_bones if needed"));
        }
    } else {
        p.group = explicit_group.unwrap_or_default();
        p.parent = explicit_parent.unwrap_or_default();
    }

    track_active_module_part(state, &mut p);

    if b1(cmd.get("init_handles"), false) {
        p.refresh_handles(u1(cmd.get("handle_count"), 16) as usize);
    }

    let prev_part = state.scene.parts.get(name).cloned();
    let prev_approved = state.scene.approved_parts.get(name).copied();
    state.scene.approved_parts.remove(name);
    state.scene.parts.insert(name.to_string(), p);
    if let Err(e) = apply_inline_material_and_tex(state, name, cmd, had_explicit_color) {
        if let Some(old_p) = prev_part {
            state.scene.parts.insert(name.to_string(), old_p);
        } else {
            state.scene.parts.remove(name);
        }
        if let Some(a) = prev_approved {
            state.scene.approved_parts.insert(name.to_string(), a);
        }
        return Err(e);
    }
    Ok(())
}

type SkinSnap = (Vec<Vec3>, Vec<[u16; 4]>, Vec<[f32; 4]>, Option<usize>);

fn snapshot_part_skin(state: &ProjectState, part_name: &str) -> Option<SkinSnap> {
    let p = state.scene.parts.get(part_name)?;
    let rigid_bi = state.scene.rig.as_ref().and_then(|r| {
        let bn = r.part_bindings.get(part_name)?;
        r.bones.iter().position(|b| &b.name == bn)
    });
    if rigid_bi.is_none() && (p.mesh.skin_joints.is_empty() || p.mesh.skin_joints.len() != p.mesh.positions.len()) {
        return None;
    }
    Some((p.mesh.positions.clone(), p.mesh.skin_joints.clone(), p.mesh.skin_weights.clone(), rigid_bi))
}

fn restore_part_skin(mesh: &mut crate::mesh::Mesh, snap: Option<SkinSnap>) {
    if let Some((old_p, old_j, old_w, rigid_bi)) = snap {
        crate::rig::preserve_mesh_skin_weights(&old_p, &old_j, &old_w, mesh, rigid_bi);
    }
}

fn polygon_has_self_intersection(poly: &[[f32; 2]]) -> bool {
    let n = poly.len();
    if n < 4 { return false; }
    let orient = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> f32 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let seg_cross = |a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]| -> bool {
        let o1 = orient(a, b, c);
        let o2 = orient(a, b, d);
        let o3 = orient(c, d, a);
        let o4 = orient(c, d, b);
        (o1 * o2 < -1e-9) && (o3 * o4 < -1e-9)
    };
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 { continue; }
            let c = poly[j];
            let d = poly[(j + 1) % n];
            if seg_cross(a, b, c, d) {
                return true;
            }
        }
    }
    false
}

fn polygon_abs_area(poly: &[[f32; 2]]) -> f32 {
    let n = poly.len();
    if n < 3 { return 0.0; }
    let mut s = 0.0f32;
    for i in 0..n {
        let j = (i + 1) % n;
        s += poly[i][0] * poly[j][1] - poly[j][0] * poly[i][1];
    }
    0.5 * s.abs()
}

fn parse_mask(cmd: &Value) -> BrushMask {
    let sym = cmd.get("sym").and_then(|v| v.as_str()).and_then(|s| s.chars().next()).and_then(|c| {
        let lc = c.to_ascii_lowercase();
        if lc == 'x' || lc == 'y' || lc == 'z' { Some(lc) } else { None }
    });
    let range = |k: &str| -> Option<[f32; 2]> {
        let a = cmd.get(k)?.as_array()?;
        if a.len() < 2 { return None; }
        Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32])
    };
    BrushMask {
        x_range: range("mask_x"),
        y_range: range("mask_y"),
        z_range: range("mask_z"),
        sym,
        vert_weights: None,
    }
}

fn parse_zone_weights_opt(mesh: &crate::mesh::Mesh, cmd: &Value) -> Result<Option<Vec<f32>>, String> {
    let Some(zspec) = cmd.get("mask_zone").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let feather = nonneg_u32_arg(cmd.get("mask_feather"), 2, "mask_feather")?.min(16);
    Ok(Some(crate::aaa_modeling::build_zone_weight_mask(mesh, zspec, feather)?))
}

fn translate_mount_path(raw: &str) -> String {
    let norm = raw.replace('\\', "/");
    let rest_opt = norm.strip_prefix("/mnt/.virtiofs-root/shared/")
        .or_else(|| norm.strip_prefix("/mnt/"));
    if let Some(rest) = rest_opt {
        if rest.len() >= 2 && rest.as_bytes()[0].is_ascii_alphabetic() && rest.as_bytes()[1] == b'/' {
            let drv = (rest.as_bytes()[0] as char).to_ascii_uppercase();
            let tail = rest[2..].replace('/', "\\");
            return format!("{drv}:\\{tail}");
        }
    }
    raw.to_string()
}

fn cwd_is_writable() -> bool {
    let Ok(cwd) = std::env::current_dir() else { return false; };
    let s = cwd.to_string_lossy().to_ascii_lowercase();
    if s.contains("\\windows\\system32") || s.contains("\\windowsapps") || s.contains("\\program files") {
        return false;
    }
    true
}

/// Lexically normalize `.` and `..` path components without requiring the target file to exist.
fn normalize_lexical_path(p: &std::path::Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !matches!(out.components().next_back(), Some(Component::RootDir | Component::Prefix(_))) {
                    out.push(c);
                }
            }
            _ => out.push(c),
        }
    }
    out
}

fn path_contains_parent_dir(p: &std::path::Path) -> bool {
    p.components().any(|c| matches!(c, std::path::Component::ParentDir))
}

fn abs_base_dir(dir: &std::path::Path) -> PathBuf {
    if dir.is_absolute() {
        normalize_lexical_path(dir)
    } else if let Ok(cwd) = std::env::current_dir() {
        normalize_lexical_path(&cwd.join(dir))
    } else {
        normalize_lexical_path(dir)
    }
}

fn strip_win_verbatim(s: &str) -> &str {
    s.strip_prefix("//?/unc/")
        .or_else(|| s.strip_prefix("//?/"))
        .unwrap_or(s)
}

fn path_within_base(path: &std::path::Path, base: &std::path::Path) -> bool {
    let ps_raw = path.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    let bs_raw = base.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    let ps = strip_win_verbatim(&ps_raw);
    let bs_trim = strip_win_verbatim(&bs_raw).trim_end_matches('/');
    ps == bs_trim || ps.starts_with(&format!("{bs_trim}/"))
}

/// Canonicalize the deepest existing ancestor of `path` (resolving all NTFS junctions and symlinks!).
/// Inspects `symlink_metadata` (no-follow) on EVERY walked component so dangling symlinks / dangling NTFS
/// junctions pointing outside `base` can NEVER slip past `exists() == false`!
fn canonicalize_with_tail(path: &std::path::Path) -> Result<PathBuf, String> {
    let mut cur = path.to_path_buf();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(meta) = std::fs::symlink_metadata(&cur) {
            if let Ok(mut canon) = std::fs::canonicalize(&cur) {
                for comp in tail.into_iter().rev() {
                    canon.push(comp);
                }
                return Ok(canon);
            }
            // Entry exists as a link/reparse point whose target does not exist (dangling symlink/junction)!
            // Follow read_link once and resolve its target recursively so containment checks still run on the real destination!
            if meta.file_type().is_symlink() || std::fs::read_link(&cur).is_ok() {
                if let Ok(link_target) = std::fs::read_link(&cur) {
                    let resolved_link = if link_target.is_absolute() {
                        link_target
                    } else {
                        cur.parent().map(|p| p.join(&link_target)).unwrap_or(link_target)
                    };
                    let mut full = normalize_lexical_path(&resolved_link);
                    for comp in tail.into_iter().rev() {
                        full.push(comp);
                    }
                    // Resolve any existing prefix of the link target itself (non-recursive 1-hop)
                    let mut tc = full.clone();
                    let mut ttail: Vec<std::ffi::OsString> = Vec::new();
                    while let Err(_) = std::fs::canonicalize(&tc) {
                        match (tc.file_name().map(|s| s.to_os_string()), tc.parent().map(|p| p.to_path_buf())) {
                            (Some(nm), Some(pr)) if pr != tc => {
                                ttail.push(nm);
                                tc = pr;
                            }
                            _ => return Ok(full),
                        }
                    }
                    if let Ok(mut canon) = std::fs::canonicalize(&tc) {
                        for comp in ttail.into_iter().rev() {
                            canon.push(comp);
                        }
                        return Ok(canon);
                    }
                    return Ok(full);
                }
                return Err(format!("unresolvable symlink/junction at '{}'", cur.display()));
            }
            break;
        }
        match (cur.file_name().map(|s| s.to_os_string()), cur.parent().map(|p| p.to_path_buf())) {
            (Some(name), Some(parent)) if parent != cur => {
                tail.push(name);
                cur = parent;
            }
            _ => break,
        }
    }
    Ok(normalize_lexical_path(path))
}

pub(crate) fn canonical_within_base(path: &std::path::Path, base: &std::path::Path) -> bool {
    let Ok(canon_base) = canonicalize_with_tail(base) else { return false; };
    let Ok(canon_target) = canonicalize_with_tail(path) else { return false; };
    path_within_base(&canon_target, &canon_base)
}

fn validate_crop_rect(crop: [f32; 4], img_w: u32, img_h: u32) -> Result<[f32; 4], String> {
    let [x0, y0, x1, y1] = crop;
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return Err("crop coordinates must be finite numbers".into());
    }
    if x0 < 0.0 || y0 < 0.0 || x1 < 0.0 || y1 < 0.0 {
        return Err(format!("crop coordinates out of bounds (negative value in [{x0}, {y0}, {x1}, {y1}])"));
    }
    if x0 >= x1 || y0 >= y1 {
        return Err(format!("invalid crop [{x0}, {y0}, {x1}, {y1}]: require x0 < x1 and y0 < y1"));
    }
    let any_gt1 = x0 > 1.0 || y0 > 1.0 || x1 > 1.0 || y1 > 1.0;
    if any_gt1 {
        let any_frac_unit = [x0, y0, x1, y1].iter().any(|&v| v > 0.0 && v < 1.0)
            || ([x0, y0, x1, y1].iter().all(|&v| v <= 2.0)
                && [x0, y0, x1, y1].iter().any(|&v| (v - v.round()).abs() > 1e-4));
        if any_frac_unit {
            return Err(format!(
                "normalized crop coordinates must be within [0.0, 1.0] (got [{x0}, {y0}, {x1}, {y1}])"
            ));
        }
        if x1 > img_w as f32 || y1 > img_h as f32 {
            return Err(format!(
                "pixel crop [{x0}, {y0}, {x1}, {y1}] exceeds image bounds ({img_w}x{img_h})"
            ));
        }
    }
    Ok(crop)
}

/// Resolve an output file path cleanly: translates Linux/Cowork `/mnt/...` mounts, blocks `..` path
/// traversal and symlink/junction escapes outside `state.projects_dir` under MCP & HTTP daemon
/// (`state.prefer_projects_dir`), jails absolute paths when `--sandbox` (`state.strict_sandbox`) is enabled,
/// and creates parent dirs.
fn resolve_write_path(state: &ProjectState, raw: &str, always_projects_dir: bool) -> Result<PathBuf, String> {
    if raw.contains('\0') {
        return Err("invalid path: NUL byte not allowed".into());
    }
    let translated = translate_mount_path(raw);
    let p = PathBuf::from(&translated);
    let base = abs_base_dir(&state.projects_dir);
    let must_contain = if p.is_relative() {
        state.prefer_projects_dir || state.strict_sandbox
    } else {
        state.strict_sandbox
    };
    let resolved = if p.is_relative() {
        let explicit_rel = raw.starts_with("./") || raw.starts_with(".\\") || raw.starts_with("../") || raw.starts_with("..\\");
        if state.prefer_projects_dir || state.strict_sandbox || (always_projects_dir && !explicit_rel) || !cwd_is_writable() {
            let joined = normalize_lexical_path(&base.join(&p));
            if must_contain && (!path_within_base(&joined, &base) || !canonical_within_base(&joined, &base)) {
                return Err(format!(
                    "path traversal rejected: '{raw}' resolves outside projects_dir '{}'",
                    state.projects_dir.display()
                ));
            }
            joined
        } else {
            p
        }
    } else {
        if state.prefer_projects_dir && path_contains_parent_dir(&p) {
            return Err(format!("path traversal rejected: '{raw}' must not contain '..' components"));
        }
        let norm_p = normalize_lexical_path(&p);
        if state.strict_sandbox && (!path_within_base(&norm_p, &base) || !canonical_within_base(&norm_p, &base)) {
            return Err(format!(
                "sandbox path rejected: '{raw}' resolves outside projects_dir '{}'",
                state.projects_dir.display()
            ));
        }
        norm_p
    };
    if let Some(parent) = resolved.parent() {
        if !parent.as_os_str().is_empty() {
            if must_contain && !canonical_within_base(parent, &base) {
                let kind = if state.strict_sandbox { "sandbox path" } else { "path traversal" };
                return Err(format!(
                    "{kind} rejected: '{raw}' parent resolves outside projects_dir '{}'",
                    state.projects_dir.display()
                ));
            }
            std::fs::create_dir_all(parent).map_err(|e| format!("failed to create parent directory: {e}"))?;
        }
    }
    Ok(resolved)
}

pub(crate) fn resolve_read_path(state: &ProjectState, raw: &str) -> Result<PathBuf, String> {
    if raw.contains('\0') {
        return Err("invalid path: NUL byte not allowed".into());
    }
    let translated = translate_mount_path(raw);
    let p_raw = PathBuf::from(&translated);
    if state.prefer_projects_dir || state.strict_sandbox {
        let base = abs_base_dir(&state.projects_dir);
        if p_raw.is_relative() {
            let joined = normalize_lexical_path(&base.join(&p_raw));
            if !path_within_base(&joined, &base) || !canonical_within_base(&joined, &base) {
                return Err(format!(
                    "path traversal rejected: '{raw}' resolves outside projects_dir '{}'",
                    state.projects_dir.display()
                ));
            }
            if joined.exists() {
                return Ok(joined);
            }
            return Err(format!("file not found '{raw}' (tried: {})", joined.display()));
        } else {
            if path_contains_parent_dir(&p_raw) {
                return Err(format!("path traversal rejected: '{raw}' must not contain '..' components"));
            }
            let norm_p = normalize_lexical_path(&p_raw);
            if state.strict_sandbox && (!path_within_base(&norm_p, &base) || !canonical_within_base(&norm_p, &base)) {
                return Err(format!(
                    "sandbox path rejected: '{raw}' resolves outside projects_dir '{}'",
                    state.projects_dir.display()
                ));
            }
            if norm_p.exists() {
                return Ok(norm_p);
            }
            return Err(format!("file not found '{raw}' (tried: {})", norm_p.display()));
        }
    }
    let mut candidates = vec![PathBuf::from(raw)];
    if translated != raw {
        candidates.push(PathBuf::from(&translated));
    }
    if p_raw.is_relative() {
        candidates.push(state.projects_dir.join(&p_raw));
    }
    for c in &candidates {
        if c.exists() {
            return Ok(c.clone());
        }
    }
    let tried: Vec<String> = candidates.iter().map(|c| c.display().to_string()).collect();
    Err(format!("file not found '{raw}' (tried: {})", tried.join(", ")))
}

/// Clamp `(w, h)` to `[min_dim .. max_w/max_h]` while preserving the exact requested aspect ratio,
/// returning a warning message if clamping occurred.
fn clamp_dims_preserve_aspect(req_w: u32, req_h: u32, min_dim: u32, max_w: u32, max_h: u32) -> (u32, u32, Option<String>) {
    let mut w = req_w.max(1);
    let mut h = req_h.max(1);
    let mut changed = false;
    if w > max_w || h > max_h {
        let s = (max_w as f32 / w as f32).min(max_h as f32 / h as f32);
        w = ((w as f32 * s).round() as u32).clamp(min_dim, max_w);
        h = ((h as f32 * s).round() as u32).clamp(min_dim, max_h);
        changed = true;
    }
    if w < min_dim || h < min_dim {
        let s = (min_dim as f32 / w as f32).max(min_dim as f32 / h as f32);
        w = ((w as f32 * s).round() as u32).clamp(min_dim, max_w);
        h = ((h as f32 * s).round() as u32).clamp(min_dim, max_h);
        changed = true;
    }
    let warn = if changed {
        Some(format!("resolution clamped from {req_w}x{req_h} to {w}x{h} (aspect preserved; limits {max_w}x{max_h})"))
    } else {
        None
    };
    (w, h, warn)
}

/// Round all JSON floats to 4 decimal places (eliminating f32->f64 noise like `0.800000011920929`).
fn clean_json_floats(v: &mut Value) {
    match v {
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if !n.is_i64() && !n.is_u64() && f.is_finite() {
                    let r = (f * 10000.0).round() / 10000.0;
                    let r = if r == 0.0 { 0.0 } else { r };
                    if let Some(nn) = serde_json::Number::from_f64(r) {
                        *n = nn;
                    }
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                clean_json_floats(item);
            }
        }
        Value::Object(map) => {
            for (_, val) in map.iter_mut() {
                clean_json_floats(val);
            }
        }
        _ => {}
    }
}

fn parse_render_opts(state: &ProjectState, cmd: &Value, default_sheet: bool, force_render: bool) -> Result<(RenderOptions, Vec<String>), String> {
    // On non-render commands (`render=true` on add_part/bevel/shade/merge/wrap_band/etc.), NEVER read colliding
    // geometry keys (`width`, `height`, `mode`, `parts`) from top-level `cmd` — only from nested `render_opts`!
    let nested = cmd.get("render_opts").filter(|v| v.is_object());
    let r = nested.unwrap_or(cmd);
    let r_colliding = if force_render { r } else { nested.unwrap_or(&Value::Null) };
    let mode_s = s1(r_colliding.get("mode"), "shaded");
    if !is_valid_render_mode(mode_s) {
        return Err(format!("unknown render mode '{mode_s}'; valid modes: shaded, toon, flat, wire, clay, normal, uv, depth, zones, diff, studio, pathtrace"));
    }
    let lighting_s = s1(r.get("lighting"), "studio");
    if !is_valid_lighting(lighting_s) {
        return Err(format!("unknown lighting preset '{lighting_s}'; valid: studio, daylight, sunset, miami, night_neon, dramatic"));
    }
    let mode = RenderMode::from_str(mode_s);
    if let Some(op) = r.get("only_part").or_else(|| r.get("only")).and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        if !state.scene.parts.contains_key(op) {
            return Err(format!("only_part '{op}' not found in scene"));
        }
    }
    let zoom_target_str = if matches!(mode, RenderMode::RigXray) {
        r.get("zoom_bone").or_else(|| r.get("zoom_part")).and_then(|v| v.as_str()).filter(|s| !s.is_empty())
    } else {
        r.get("zoom_part").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
    };
    if let Some(zp) = zoom_target_str {
        let is_part = state.scene.parts.contains_key(zp);
        let is_bone = matches!(mode, RenderMode::RigXray)
            && state.scene.rig.as_ref().map(|rg| rg.bones.iter().any(|b| b.name == zp)).unwrap_or(false);
        if !is_part && !is_bone {
            if matches!(mode, RenderMode::RigXray) {
                return Err(format!("zoom target '{zp}' not found in scene parts or rig bones"));
            }
            return Err(format!("zoom_part '{zp}' not found in scene"));
        }
    }
    let mut warnings = Vec::new();
    // Default to single-view (sheet=false) for Studio/PathTrace/LookdevStrip/RigXray, explicit view/yaw/pitch, region/crop, OR transparent_bg!
    let transparent_bg = b1(r.get("transparent_bg").or_else(|| r.get("transparent")), false);
    let raw_region = r.get("region").or_else(|| r.get("crop")).filter(|v| !v.is_null());
    let explicit_view = r.get("view").and_then(|v| v.as_str()).map(|s| !s.trim().is_empty()).unwrap_or(false)
        || r.get("yaw").is_some()
        || r.get("pitch").is_some()
        || raw_region.is_some()
        || transparent_bg;
    let sheet = match r.get("sheet").and_then(|v| v.as_bool()) {
        Some(b) => b,
        None => if matches!(mode, RenderMode::Studio | RenderMode::PathTrace | RenderMode::LookdevStrip | RenderMode::RigXray) || explicit_view { false } else { default_sheet },
    };
    if transparent_bg && sheet {
        warnings.push("inspect 'transparent_bg' applies to single-view renders only (pass sheet=false)".into());
    }
    let outline_px = nonneg_u32_arg(r.get("outline_px").or_else(|| r.get("outline")), 0, "outline_px")?.min(12);
    let outline_color: [u8; 3] = if let Some(ov) = r.get("outline_color").filter(|v| !v.is_null()) {
        let cf = color_arg_strict(Some(ov), [0.06, 0.07, 0.09], "outline_color")?;
        [(cf[0].clamp(0.0, 1.0) * 255.0).round() as u8, (cf[1].clamp(0.0, 1.0) * 255.0).round() as u8, (cf[2].clamp(0.0, 1.0) * 255.0).round() as u8]
    } else {
        [16, 18, 24]
    };
    let parse_dim = |key: &str, default_v: u32| -> Result<u32, String> {
        match r_colliding.get(key) {
            None | Some(Value::Null) => Ok(default_v),
            Some(v) => {
                if let Some(i) = v.as_i64() {
                    if i <= 0 {
                        return Err(format!("inspect '{key}' must be a positive integer (>= 1, got {i})"));
                    }
                    Ok(i.min(u32::MAX as i64) as u32)
                } else if let Some(f) = v.as_f64() {
                    if !f.is_finite() || f < 1.0 {
                        return Err(format!("inspect '{key}' must be a positive number (>= 1, got {f})"));
                    }
                    Ok(f.round().min(u32::MAX as f64) as u32)
                } else {
                    Err(format!("inspect '{key}' must be a positive number"))
                }
            }
        }
    };
    let req_w = parse_dim("width", if sheet { 960 } else { 640 })?;
    let req_h = parse_dim("height", if sheet { 600 } else { 640 })?;
    let max_dim = if cmd.get("out").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).is_some() { 4096 } else { 2048 };
    let (width, height, dim_warn) = clamp_dims_preserve_aspect(req_w, req_h, 200, max_dim, max_dim);
    if let Some(wmsg) = dim_warn {
        if sheet {
            // Report exact post-sheet-layout dimensions (3x2 grid + 26px header) so warning matches render_meta!
            let pw = (width / 3).max(240);
            let ph = (height.saturating_sub(26) / 2).max(220);
            warnings.push(format!(
                "resolution clamped from {req_w}x{req_h} to {}x{} (sheet 3x2 grid; limits {max_dim}x{max_dim})",
                pw * 3, ph * 2 + 26
            ));
        } else {
            warnings.push(wmsg);
        }
    }
    let slice = r.get("slice").and_then(|sv| {
        let axis = s1(sv.get("axis"), "y").chars().next().unwrap_or('y');
        let val = sv.get("value")?.as_f64()? as f32;
        Some((axis, val))
    });
    let zoom_box = if let Some(zb) = r.get("zoom_box").filter(|v| !v.is_null()) {
        let a = zb.as_array().ok_or("zoom_box must be a 6-number array [min_x, min_y, min_z, max_x, max_y, max_z]")?;
        if a.len() < 6 {
            return Err("zoom_box requires 6 numbers [min_x, min_y, min_z, max_x, max_y, max_z]".into());
        }
        let mut nums = [0.0f32; 6];
        for i in 0..6 {
            let val = a[i].as_f64().ok_or("zoom_box entries must be finite numbers")? as f32;
            if !val.is_finite() {
                return Err("zoom_box entries must be finite numbers".into());
            }
            nums[i] = val;
        }
        let mn = Vec3::new(nums[0], nums[1], nums[2]);
        let mx = Vec3::new(nums[3], nums[4], nums[5]);
        if mn.x > mx.x || mn.y > mx.y || mn.z > mx.z {
            return Err(format!(
                "invalid zoom_box: min [{:.4},{:.4},{:.4}] > max [{:.4},{:.4},{:.4}]",
                mn.x, mn.y, mn.z, mx.x, mx.y, mx.z
            ));
        }
        if (mx - mn).len() < 1e-6 {
            return Err("invalid zoom_box: zero-volume bounds (min == max)".into());
        }
        Some(crate::math::Aabb { min: mn, max: mx })
    } else {
        None
    };
    let view = s1(r.get("view"), "hero").to_string();
    if !is_valid_view(&view) {
        return Err(format!("unknown view '{view}'; valid: hero, front, back, left, right, top, bottom, angle, side, custom, ref"));
    }
    let explicit_rulers = r.get("rulers").and_then(|v| v.as_bool()) == Some(true);
    if explicit_rulers && !sheet && matches!(view.to_ascii_lowercase().as_str(), "hero" | "3/4" | "angle" | "custom" | "ref") {
        warnings.push(format!("rulers=true only draws on orthographic views (front/back/left/right/top/bottom or sheet=true), not perspective view '{view}'"));
    }
    let use_ref_cam = b1(r.get("use_ref_camera"), false) || view.eq_ignore_ascii_case("ref");
    if use_ref_cam && state.ref_image.is_none() && state.scene.ref_camera.is_none() {
        return Err("view='ref' / use_ref_camera requires a loaded reference image or solved ref_camera (call ref_set / ref_solve_camera first)".into());
    }
    let custom_camera = if use_ref_cam { state.scene.ref_camera.clone() } else { None };
    let custom_mask = r.get("mask").or_else(|| r.get("ref_mask")).and_then(|v| v.as_str()).filter(|s| !s.is_empty()).and_then(|mp| {
        match resolve_read_path(state, mp).and_then(|p| load_image_rgba(&p)) {
            Ok(img) => Some(img),
            Err(e) => {
                warnings.push(format!("mask load failed: {e}"));
                None
            }
        }
    });
    let ref_compare = b1(r.get("ref_compare"), false);
    let part_compare = b1(r.get("part_compare"), false);
    if (ref_compare || part_compare) && state.ref_image.is_none() {
        return Err("no reference image loaded; call ref_set first".into());
    }
    let fov_deg = if let Some(fv) = r.get("fov_deg").or_else(|| r.get("fov")).filter(|v| !v.is_null()) {
        let f = fv.as_f64().ok_or("fov_deg must be a finite number in (0, 180)")? as f32;
        if !f.is_finite() || f <= 0.0 || f >= 180.0 {
            return Err(format!("fov_deg must be in (0, 180) degrees (got {f})"));
        }
        Some(f)
    } else {
        None
    };
    let align_mode = s1(r.get("align"), "auto").to_ascii_lowercase();
    if !matches!(align_mode.as_str(), "" | "auto" | "camera" | "fixed" | "bbox" | "landmarks") {
        return Err(format!("unknown align '{align_mode}'; valid: auto, camera, bbox, landmarks"));
    }
    let overlay_mode = s1(r.get("overlay"), "anaglyph").to_ascii_lowercase();
    if !matches!(overlay_mode.as_str(), "" | "anaglyph" | "blend") {
        return Err(format!("unknown overlay '{overlay_mode}'; valid: anaglyph, blend"));
    }
    let parse_marks = |key: &str| -> Result<Option<[f32; 4]>, String> {
        let Some(v) = r.get(key).filter(|v| !v.is_null()) else { return Ok(None); };
        let a = v.as_array().filter(|a| a.len() >= 4).ok_or_else(|| format!("{key} must be [x1, y1, x2, y2]"))?;
        let m = [
            a[0].as_f64().ok_or_else(|| format!("{key} must contain numbers"))? as f32,
            a[1].as_f64().ok_or_else(|| format!("{key} must contain numbers"))? as f32,
            a[2].as_f64().ok_or_else(|| format!("{key} must contain numbers"))? as f32,
            a[3].as_f64().ok_or_else(|| format!("{key} must contain numbers"))? as f32,
        ];
        if !m.iter().all(|x| x.is_finite()) {
            return Err(format!("{key} must contain finite numbers"));
        }
        if (m[2] - m[0]).hypot(m[3] - m[1]) < 1e-4 {
            return Err(format!("{key} must specify two distinct points"));
        }
        Ok(Some(m))
    };
    let ref_marks = parse_marks("ref_marks")?;
    let render_marks = parse_marks("render_marks")?;
    if ref_marks.is_some() != render_marks.is_some() {
        return Err("ref_marks and render_marks must be provided together as a pair".into());
    }
    if align_mode == "landmarks" && (ref_marks.is_none() || render_marks.is_none()) {
        return Err("align='landmarks' requires both ref_marks=[x1,y1,x2,y2] and render_marks=[x1,y1,x2,y2]".into());
    }
    Ok((RenderOptions {
        width,
        height,
        mode,
        sheet,
        view: view.clone(),
        only_part: r.get("only_part").or_else(|| r.get("only")).and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()),
        zoom_part: zoom_target_str.map(|s| s.to_string()),
        zoom_box,
        show_grid: b1(r.get("grid"), !transparent_bg),
        show_rulers: b1(r.get("rulers"), !transparent_bg),
        show_wire: b1(r.get("wire"), false),
        show_bbox: b1(r.get("bbox"), false),
        show_handles: b1(r.get("handles"), false),
        show_lattice: b1(r.get("lattice"), false),
        show_faces: b1(r.get("faces"), false),
        show_verts: b1(r.get("verts"), false),
        show_labels: b1(r.get("labels"), !transparent_bg),
        show_skeleton: b1(r.get("skeleton"), false),
        lighting: lighting_s.to_string(),
        shadows: b1(r.get("shadows"), true),
        ssaa: b1(r.get("ssaa"), false),
        ao_rays: u1(r.get("ao_rays"), 16) as u32,
        samples: pos_usize_arg(r.get("samples").or_else(|| r.get("spp")), 32, "samples")?.clamp(1, 512) as u32,
        max_bounces: pos_usize_arg(r.get("bounces").or_else(|| r.get("max_bounces")), 5, "bounces")?.clamp(1, 12) as u32,
        denoise: b1(r.get("denoise"), true),
        exposure: r.get("exposure").and_then(|v| v.as_f64()).filter(|v| v.is_finite()).map(|v| (v as f32).clamp(0.05, 16.0)),
        aperture: r.get("aperture").and_then(|v| v.as_f64()).filter(|v| v.is_finite()).map(|v| (v as f32).clamp(0.0, 2.0)),
        focus_dist: r.get("focus_dist").and_then(|v| v.as_f64()).filter(|v| v.is_finite()).map(|v| (v as f32).max(0.0)),
        ref_compare,
        part_compare,
        ref_crop: r.get("ref_crop").and_then(|v| v.as_array()).and_then(|a| {
            if a.len() < 4 { None } else {
                Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32, a[3].as_f64()? as f32])
            }
        }),
        filter_parts: r_colliding.get("parts").and_then(|v| v.as_array()).map(|a| {
            a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()
        }),
        slice,
        yaw_deg: r.get("yaw").and_then(|v| v.as_f64()).map(|v| v as f32),
        pitch_deg: r.get("pitch").and_then(|v| v.as_f64()).map(|v| v as f32),
        fov_deg,
        fixed_dist: r.get("dist").and_then(|v| v.as_f64()).filter(|v| v.is_finite() && *v > 1e-4).map(|v| v as f32),
        custom_camera: if custom_camera.is_some() {
            custom_camera
        } else if let Some(tgt_arr) = r.get("target").and_then(|v| v.as_array()).filter(|a| a.len() >= 3) {
            let (def_yaw, def_pitch) = match view.to_ascii_lowercase().as_str() {
                "front" | "+z" => (0.0, 0.0),
                "back" | "-z" => (180.0, 0.0),
                "right" | "+x" => (90.0, 0.0),
                "left" | "-x" => (-90.0, 0.0),
                "top" | "+y" => (0.0, 85.0),
                "bottom" | "-y" => (0.0, -85.0),
                _ => (24.0, 14.0),
            };
            let bb = state.scene.bbox(None);
            let auto_d = if bb.is_valid() { (bb.size().len() * 1.6).max(0.2) } else { 3.0 };
            let dist_v = r.get("dist").and_then(|v| v.as_f64()).filter(|v| v.is_finite() && *v > 1e-4).map(|v| v as f32).unwrap_or(auto_d);
            Some(crate::scene::RefCamera {
                yaw_deg: f1(r.get("yaw"), def_yaw),
                pitch_deg: f1(r.get("pitch"), def_pitch),
                fov_deg: fov_deg.unwrap_or(34.0),
                dist: dist_v,
                target: [
                    tgt_arr[0].as_f64().unwrap_or(0.0) as f32,
                    tgt_arr[1].as_f64().unwrap_or(0.0) as f32,
                    tgt_arr[2].as_f64().unwrap_or(0.0) as f32,
                ],
                ortho: false,
                aspect: width as f32 / height.max(1) as f32,
                ortho_half_h: 0.0,
            })
        } else {
            None
        },
        align_mode,
        overlay_mode,
        ref_marks,
        render_marks,
        custom_mask,
        shadow_reject: b1(r.get("shadow_reject"), true),
        render_region: if let Some(rv) = raw_region {
            if sheet {
                warnings.push("inspect 'region'/'crop' applies to single-view renders only (pass sheet=false)".into());
                None
            } else {
                let arr = rv.as_array().ok_or("inspect 'region' must be a 4-element array [x0, y0, x1, y1]")?;
                if arr.len() != 4 {
                    return Err(format!("inspect 'region' expects 4 elements [x0, y0, x1, y1], got {}", arr.len()));
                }
                let mut vals = [0.0f32; 4];
                for i in 0..4 {
                    let f = arr[i].as_f64().ok_or_else(|| format!("inspect 'region[{i}]' must be a number"))? as f32;
                    if !f.is_finite() {
                        return Err(format!("inspect 'region[{i}]' must be finite"));
                    }
                    vals[i] = f;
                }
                // Support both normalized [0..1] and pixel coordinates (when any coord > 1.0001)
                let is_px = vals.iter().any(|&v| v > 1.0001);
                let (mut x0, mut y0, mut x1, mut y1) = if is_px {
                    (vals[0] / width as f32, vals[1] / height as f32, vals[2] / width as f32, vals[3] / height as f32)
                } else {
                    (vals[0], vals[1], vals[2], vals[3])
                };
                if x0 > x1 { std::mem::swap(&mut x0, &mut x1); }
                if y0 > y1 { std::mem::swap(&mut y0, &mut y1); }
                x0 = x0.clamp(0.0, 1.0);
                y0 = y0.clamp(0.0, 1.0);
                x1 = x1.clamp(0.0, 1.0);
                y1 = y1.clamp(0.0, 1.0);
                if (x1 - x0) < 1e-4 || (y1 - y0) < 1e-4 {
                    return Err("inspect 'region' must have non-zero width and height inside frame bounds".into());
                }
                Some([x0, y0, x1, y1])
            }
        } else {
            None
        },
        transparent_bg: transparent_bg && !sheet,
        outline_px,
        outline_color,
        title: r.get("title").and_then(|v| v.as_str()).map(|s| s.to_string()),
    }, warnings))
}

fn attach_optional_render(
    state: &mut ProjectState,
    cmd: &Value,
    mut resp: Value,
    force_render: bool,
    default_sheet: bool,
) -> Result<ExecResult, String> {
    let want_render = force_render || b1(cmd.get("render"), false);
    if !want_render {
        return Ok(ExecResult { json: resp, png_bytes: None });
    }
    sync_dirty_applied_textures(state);
    let tr = Instant::now();
    let (opts, warnings) = parse_render_opts(state, cmd, default_sheet, force_render)?;
    let custom_baseline = if let Some(sname) = cmd.get("snapshot").or_else(|| cmd.get("baseline")).and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        let snap = state.snapshots.get(sname).ok_or_else(|| format!("snapshot '{sname}' not found"))?;
        Some(crate::scene::DiffBaseline::capture(snap, sname))
    } else {
        None
    };
    let baseline_ref = custom_baseline.as_ref().unwrap_or(&state.last_baseline);
    let (fb, meta) = render_scene(&state.scene, &opts, Some(baseline_ref), state.ref_image.as_ref());
    let png_bytes = encode_png_bytes(fb.w, fb.h, &fb.rgba)?;
    if let Some(out_path) = cmd.get("out").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        let resolved = resolve_write_path(state, out_path, false)?;
        if let Some(parent) = resolved.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| format!("failed to create dir: {e}"))?;
            }
        }
        std::fs::write(&resolved, &png_bytes).map_err(|e| format!("failed to write png '{}': {e}", resolved.display()))?;
        resp["saved_image"] = json!(resolved.display().to_string());
    }
    let rms = (tr.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
    resp["render_ms"] = json!(rms);
    if resp.get("op_ms").and_then(|v| v.as_f64()).unwrap_or(1.0) <= 0.05 {
        resp["op_ms"] = json!(rms);
    }
    resp["render_meta"] = meta;
    if !warnings.is_empty() {
        if let Some(arr) = resp.get_mut("warnings").and_then(|v| v.as_array_mut()) {
            for w in warnings { arr.push(json!(w)); }
        } else {
            resp["warnings"] = json!(warnings);
        }
    }
    if b1(cmd.get("include_base64"), false) {
        resp["image_base64"] = json!(base64_encode(&png_bytes));
    }
    Ok(ExecResult {
        json: resp,
        png_bytes: Some(png_bytes),
    })
}

/// Unified command executor shared by CLI, HTTP daemon, Python SDK, and MCP server!
pub fn execute(state: &mut ProjectState, cmd: &Value) -> Result<ExecResult, String> {
    let mut res = execute_inner(state, cmd)?;
    clean_json_floats(&mut res.json);
    Ok(res)
}

std::thread_local! {
    static BATCH_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
struct BatchDepthGuard;
impl Drop for BatchDepthGuard {
    fn drop(&mut self) {
        BATCH_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

fn execute_inner(state: &mut ProjectState, cmd: &Value) -> Result<ExecResult, String> {
    let t0 = Instant::now();
    let action = s1(cmd.get("cmd").or_else(|| cmd.get("action")), "stats");
    validate_command_args(action, cmd)?;
    // Pre-validate optional `render=true` options BEFORE mutating scene state on non-render commands!
    if !matches!(action, "render" | "inspect" | "diff" | "ref_compare" | "part_compare") && b1(cmd.get("render"), false) {
        parse_render_opts(state, cmd, true, false)?;
    }

    match action {
        // ==================== PROJECT / UNDO / SNAPSHOT ====================
        "docs" => {
            Ok(ExecResult {
                json: crate::docs::query_docs_json(cmd),
                png_bytes: None,
            })
        }
        "new" | "project_new" => {
            let name = s1(cmd.get("name"), "untitled");
            let dir = state.projects_dir.clone();
            let pref = state.prefer_projects_dir;
            let sbx = state.strict_sandbox;
            let prev_suppress = state.suppress_undo;
            let prev_params = state.script_params.clone();
            let prev_sdir = state.script_dir.clone();
            let same_project = state.scene.name == name;
            let clear_cache = b1(cmd.get("clear_cache"), false);
            let keep_textures = b1(cmd.get("keep_textures"), false);
            let keep_ref = !b1(cmd.get("clear_ref"), false);
            let keep_prelude = !b1(cmd.get("clear_prelude"), false);
            let old_ref = if keep_ref { state.ref_image.clone() } else { None };
            let old_ref_path = if keep_ref { state.scene.reference_path.clone() } else { None };
            let old_prelude = if keep_prelude { state.scene.script_prelude.clone() } else { String::new() };
            let old_stage_cache = if same_project && !clear_cache { state.stage_cache.clone() } else { std::collections::BTreeMap::new() };
            let old_tex = if keep_textures { state.tex_canvases.clone() } else { std::collections::BTreeMap::new() };
            // Preserve pre-rerun baseline on same project name so `karv.diff()` shows real delta across full script re-runs!
            let old_baseline = if same_project && !state.scene.parts.is_empty() {
                Some(crate::scene::DiffBaseline::capture(&state.scene, "prev_run"))
            } else {
                None
            };
            let old_epoch = state.scene_epoch;
            let old_hist = state.history_epoch;
            *state = ProjectState::new(name, dir);
            state.prefer_projects_dir = pref;
            state.strict_sandbox = sbx;
            state.suppress_undo = prev_suppress;
            state.script_params = prev_params;
            state.script_dir = prev_sdir;
            state.stage_cache = old_stage_cache;
            state.tex_canvases = old_tex;
            if let Some(bl) = old_baseline {
                state.last_baseline = bl;
            }
            state.scene_epoch = old_epoch.wrapping_add(1);
            state.history_epoch = old_hist;
            state.ref_image = old_ref;
            state.scene.reference_path = old_ref_path;
            state.scene.script_prelude = old_prelude;
            let resp = json!({
                "ok": true, "cmd": "new", "project": name,
                "reference_kept": state.ref_image.is_some(),
                "prelude_kept": !state.scene.script_prelude.is_empty(),
                "stage_cache_entries": state.stage_cache.len(),
                "next_stage": state.scene.plan_stages.first(),
                "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "stage" => {
            if let Some((ref cur_st, _)) = state.active_stage {
                return Err(format!("nested stage() is not allowed: stage '{cur_st}' is still open (call stage_end() first)"));
            }
            let name = s1(cmd.get("name"), "").trim().to_string();
            if name.is_empty() { return Err("stage requires non-empty 'name'".into()); }
            let key_v = cmd.get("key").or_else(|| cmd.get("deps")).cloned().unwrap_or(Value::Null);
            let full_key = hash_stage_key(&state.stage_chain_hash, &name, &key_v);
            if let Some(entry) = state.stage_cache.get(&name).cloned() {
                if entry.project_name == state.scene.name && entry.cache_key == full_key {
                    state.scene = entry.scene;
                    state.tex_canvases = entry.tex_canvases;
                    state.stage_chain_hash = full_key;
                    state.active_stage = None;
                    return Ok(ExecResult {
                        json: json!({ "ok": true, "cmd": "stage", "name": name, "run": false, "cached": true, "op_ms": ms(t0) }),
                        png_bytes: None,
                    });
                }
            }
            state.stage_chain_hash = full_key.clone();
            state.active_stage = Some((name.clone(), full_key));
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "stage", "name": name, "run": true, "cached": false, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "stage_end" => {
            let req_name = s1(cmd.get("name"), "").trim().to_string();
            let Some((st_name, st_key)) = state.active_stage.take() else {
                return Err("stage_end called without an active stage() miss".into());
            };
            if !req_name.is_empty() && req_name != st_name {
                state.active_stage = Some((st_name.clone(), st_key));
                return Err(format!("stage_end('{req_name}') does not match active stage '{st_name}'"));
            }
            state.stage_cache.insert(st_name.clone(), crate::scene::StageCacheEntry {
                project_name: state.scene.name.clone(),
                cache_key: st_key,
                scene: state.scene.clone(),
                tex_canvases: state.tex_canvases.clone(),
            });
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "stage_end", "name": st_name, "cached_stages": state.stage_cache.len(), "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "module_begin" => {
            if let Some(ref cur_m) = state.active_module {
                return Err(format!("nested module_begin() is not allowed: module '{}' is still open (call module_end() first)", cur_m.group));
            }
            let group = s1(cmd.get("name").filter(|v| !v.is_null()).or_else(|| cmd.get("group")), "").trim().to_string();
            if group.is_empty() { return Err("module_begin requires non-empty 'name' (group name)".into()); }
            let prior_parts: std::collections::HashSet<String> = state.scene.parts.iter()
                .filter(|(_, p)| p.group == group)
                .map(|(n, _)| n.clone())
                .collect();
            let prior_count = prior_parts.len();
            state.active_module = Some(crate::scene::ActiveModuleState {
                group: group.clone(),
                prior_parts,
                touched_parts: std::collections::HashSet::new(),
            });
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "module_begin", "group": group, "prior_parts": prior_count, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "module_end" => {
            let req = s1(cmd.get("name").filter(|v| !v.is_null()).or_else(|| cmd.get("group")), "").trim().to_string();
            let auto_bind = b1(cmd.get("auto_bind"), false);
            let Some(m) = state.active_module.take() else {
                return Err("module_end called without an active module_begin()".into());
            };
            if !req.is_empty() && req != m.group {
                let g = m.group.clone();
                state.active_module = Some(m);
                return Err(format!("module_end('{req}') does not match active module '{g}'"));
            }
            let mut to_prune: Vec<String> = Vec::new();
            for old_name in &m.prior_parts {
                if !m.touched_parts.contains(old_name) && state.scene.parts.contains_key(old_name) {
                    if !state.scene.parts[old_name].locked {
                        to_prune.push(old_name.clone());
                    }
                }
            }
            to_prune.sort();
            if !to_prune.is_empty() || (auto_bind && state.scene.rig.is_some()) {
                state.push_undo(&format!("module_end:{}", m.group));
            }
            for old_name in &to_prune {
                state.scene.parts.remove(old_name);
                state.scene.approved_parts.remove(old_name);
                if let Some(ref mut rig) = state.scene.rig {
                    rig.part_bindings.remove(old_name);
                    rig.floating_parts.retain(|fp| fp != old_name);
                }
            }
            let pruned = to_prune;
            let mut bound_new = 0usize;
            if auto_bind && state.scene.rig.is_some() {
                if let Ok(r) = crate::rig::auto_bind_parts(&mut state.scene, "auto", 0.08, false, false) {
                    bound_new = r.get("bound_rigid").and_then(|v| v.as_u64()).unwrap_or(0) as usize
                        + r.get("bound_skinned").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                }
            }
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "module_end", "group": m.group,
                    "kept": m.touched_parts.len(), "pruned": pruned, "bound_new": bound_new, "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "set_var" => {
            if let Some(obj) = cmd.get("vars").and_then(|v| v.as_object()) {
                for (k, v) in obj {
                    state.scene.vars.insert(k.clone(), v.clone());
                }
                return Ok(ExecResult {
                    json: json!({ "ok": true, "cmd": "set_var", "count": obj.len(), "total_vars": state.scene.vars.len(), "op_ms": ms(t0) }),
                    png_bytes: None,
                });
            }
            let key = s1(cmd.get("key").filter(|v| !v.is_null()).or_else(|| cmd.get("name")), "").trim().to_string();
            if key.is_empty() { return Err("set_var requires 'key' and 'value' (or 'vars' dict)".into()); }
            let val = cmd.get("value").cloned().unwrap_or(Value::Null);
            state.scene.vars.insert(key.clone(), val.clone());
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "set_var", "key": key, "value": val, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "get_var" => {
            let key = s1(cmd.get("key").filter(|v| !v.is_null()).or_else(|| cmd.get("name")), "").trim().to_string();
            if key.is_empty() { return Err("get_var requires 'key'".into()); }
            let found = state.scene.vars.contains_key(&key);
            let value = state.scene.vars.get(&key).cloned()
                .unwrap_or_else(|| cmd.get("default").cloned().unwrap_or(Value::Null));
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "get_var", "key": key, "found": found, "value": value, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "vars" => {
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "vars", "vars": state.scene.vars, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "list_parts" | "parts" => {
            let filter_grp = cmd.get("group").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
            let filter_pre = cmd.get("prefix").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
            let list: Vec<_> = state.scene.parts.values()
                .filter(|p| filter_grp.map(|g| p.group == g).unwrap_or(true))
                .filter(|p| filter_pre.map(|pr| p.name.starts_with(pr) || glob_match(pr, &p.name)).unwrap_or(true))
                .map(|p| {
                    let bb = p.mesh.bbox();
                    json!({
                        "name": p.name, "group": p.group, "visible": p.visible, "locked": p.locked,
                        "verts": p.mesh.positions.len(), "tris": p.mesh.indices.len(),
                        "approved": state.scene.approved_parts.contains_key(&p.name),
                        "min": [round3(bb.min.x), round3(bb.min.y), round3(bb.min.z)],
                        "max": [round3(bb.max.x), round3(bb.max.y), round3(bb.max.z)],
                    })
                }).collect();
            Ok(ExecResult {
                json: json!({ "ok": true, "count": list.len(), "parts": list, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "plan_set" => {
            let stages: Vec<String> = cmd.get("stages").and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                .unwrap_or_default();
            if !stages.is_empty() {
                state.scene.plan_stages = stages;
                state.scene.current_stage = 0;
            }
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "plan_set", "stages": state.scene.plan_stages, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "approve_part" | "lock_part" => {
            let lock_val = if let Some(lv) = cmd.get("lock").or_else(|| cmd.get("locked")) {
                lv.as_bool().unwrap_or(action == "lock_part")
            } else {
                action == "lock_part"
            };
            if action == "lock_part" {
                let targets = resolve_target_parts_readonly(state, cmd)?;
                for tn in &targets {
                    if let Some(p) = state.scene.parts.get_mut(tn) { p.locked = lock_val; }
                }
                return Ok(ExecResult {
                    json: json!({
                        "ok": true, "cmd": "lock_part", "part": targets.first().cloned().unwrap_or_default(),
                        "parts": targets, "affected": targets.len(), "locked": lock_val, "op_ms": ms(t0)
                    }),
                    png_bytes: None,
                });
            }
            let part_name = s1(cmd.get("part"), "");
            if part_name.is_empty() || !state.scene.parts.contains_key(part_name) {
                return Err(format!("part '{part_name}' not found"));
            }
            if lock_val {
                if let Some(p) = state.scene.parts.get_mut(part_name) { p.locked = true; }
            }
            let iou = f1(cmd.get("iou"), 0.0);
            state.scene.approved_parts.insert(part_name.to_string(), iou);
            state.take_snapshot(&format!("approved_{part_name}"));
            if b1(cmd.get("advance"), true) && state.scene.current_stage + 1 < state.scene.plan_stages.len() {
                state.scene.current_stage += 1;
            }
            let next = state.scene.plan_stages.get(state.scene.current_stage).cloned();
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "approve_part", "part": part_name, "locked": lock_val,
                    "snapshot": format!("approved_{part_name}"),
                    "approved_count": state.scene.approved_parts.len(), "next_stage": next, "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "stage_status" | "coach" => {
            let cur = state.scene.plan_stages.get(state.scene.current_stage).cloned();
            Ok(ExecResult {
                json: json!({
                    "ok": true, "current_stage": cur, "stage_index": state.scene.current_stage,
                    "stages": state.scene.plan_stages, "approved_parts": state.scene.approved_parts, "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "save" | "project_save" => {
            sync_dirty_applied_textures(state);
            let path = if let Some(raw) = cmd.get("path").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                resolve_write_path(state, raw, true)?
            } else if let Some(active) = state.active_file.clone() {
                let raw_a = active.to_string_lossy().to_string();
                resolve_write_path(state, &raw_a, true)?
            } else {
                let def_name = format!("{}.karv.json", sanitize(&state.scene.name));
                resolve_write_path(state, &def_name, true)?
            };
            save_project(&path, &state.scene)?;
            state.active_file = Some(path.clone());
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "save", "path": path.display().to_string(), "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "open" | "load" | "project_open" => {
            let raw = s1(cmd.get("path").or_else(|| cmd.get("name")), "");
            if raw.is_empty() { return Err("missing path/name".into()); }
            let path = match resolve_read_path(state, raw) {
                Ok(p) => p,
                Err(e) if e.contains("path traversal") || e.contains("sandbox path") => return Err(e),
                Err(_) => {
                    let fb_name = format!("{}.karv.json", sanitize(raw));
                    resolve_read_path(state, &fb_name)
                        .unwrap_or_else(|_| state.projects_dir.join(fb_name))
                }
            };
            let scene = load_project(&path)?;
            state.undo_stack.clear();
            state.redo_stack.clear();
            state.scene_epoch = state.scene_epoch.wrapping_add(1);
            state.last_baseline = crate::scene::DiffBaseline::capture(&scene, "loaded");
            state.scene = scene;
            state.tex_canvases.clear();
            state.stage_cache.clear();
            state.stage_chain_hash.clear();
            state.active_stage = None;
            state.active_module = None;
            state.active_file = Some(path.clone());
            state.ref_image = None;
            let mut warnings: Vec<String> = Vec::new();
            if let Some(rp) = state.scene.reference_path.clone() {
                if state.strict_sandbox || state.prefer_projects_dir {
                    match resolve_read_path(state, &rp).and_then(|p| load_image_rgba(&p)) {
                        Ok(img) => state.ref_image = Some(img),
                        Err(e) => warnings.push(format!("reference skipped: {e}")),
                    }
                } else {
                    match load_image_rgba(&PathBuf::from(&rp)) {
                        Ok(img) => state.ref_image = Some(img),
                        Err(e) => warnings.push(format!("reference failed to load: {e}")),
                    }
                }
            }
            let want_full = b1(cmd.get("full").or_else(|| cmd.get("include_parts")), false);
            let stats_val = if want_full { state.scene.stats_json() } else { state.scene.summary_json() };
            let mut resp = json!({ "ok": true, "cmd": "open", "path": path.display().to_string(), "stats": stats_val, "op_ms": ms(t0) });
            if !warnings.is_empty() { resp["warnings"] = json!(warnings); }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "list_projects" => {
            let mut list = Vec::new();
            if let Ok(rd) = std::fs::read_dir(&state.projects_dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("json") {
                        list.push(p.file_name().unwrap_or_default().to_string_lossy().to_string());
                    }
                }
            }
            Ok(ExecResult {
                json: json!({ "ok": true, "projects_dir": state.projects_dir.display().to_string(), "projects": list, "active": state.scene.name, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "undo" => {
            let steps = pos_usize_arg(cmd.get("steps"), 1, "steps")?;
            let mut done = 0;
            for _ in 0..steps {
                if state.undo() { done += 1; } else { break; }
            }
            let resp = json!({ "ok": true, "cmd": "undo", "undone": done, "undo_left": state.undo_stack.len(), "redo_left": state.redo_stack.len(), "revision": state.scene.revision, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "redo" => {
            let steps = pos_usize_arg(cmd.get("steps"), 1, "steps")?;
            let mut done = 0;
            for _ in 0..steps {
                if state.redo() { done += 1; } else { break; }
            }
            let resp = json!({ "ok": true, "cmd": "redo", "redone": done, "undo_left": state.undo_stack.len(), "redo_left": state.redo_stack.len(), "revision": state.scene.revision, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "snapshot" | "snap" => {
            let name = s1(cmd.get("name"), "checkpoint");
            state.take_snapshot(name);
            let names: Vec<_> = state.snapshots.keys().cloned().collect();
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "snapshot", "saved": name, "snapshots": names, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "restore" => {
            let name = s1(cmd.get("name"), "checkpoint");
            if !state.restore_snapshot(name) {
                return Err(format!("snapshot '{name}' not found"));
            }
            let resp = json!({ "ok": true, "cmd": "restore", "restored": name, "revision": state.scene.revision, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "snapshots" => {
            let names: Vec<_> = state.snapshots.keys().cloned().collect();
            Ok(ExecResult {
                json: json!({ "ok": true, "snapshots": names, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "guide" => {
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "guide", "guide": crate::docs::GUIDE_TEXT, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "schema" => {
            let all = crate::docs::schema_json();
            let filter = cmd.get("filter")
                .or_else(|| cmd.get("command"))
                .or_else(|| cmd.get("cmd_name"))
                .or_else(|| cmd.get("name"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            if let Some(k) = filter {
                if let Some(v) = all.get(k) {
                    Ok(ExecResult {
                        json: json!({ "ok": true, "cmd": "schema", "target": k, "schema": v, "op_ms": ms(t0) }),
                        png_bytes: None,
                    })
                } else {
                    Err(format!("unknown command '{k}'. Call schema without filter to list all."))
                }
            } else {
                Ok(ExecResult {
                    json: json!({ "ok": true, "cmd": "schema", "schemas": all, "op_ms": ms(t0) }),
                    png_bytes: None,
                })
            }
        }
        "set_prelude" => {
            let code = s1(cmd.get("code"), "").to_string();
            let append = b1(cmd.get("append"), false);
            let candidate = if append && !state.scene.script_prelude.is_empty() {
                format!("{}\n{code}", state.scene.script_prelude)
            } else {
                code
            };
            if !candidate.trim().is_empty() {
                crate::py_sandbox::validate_python_syntax(&candidate)?;
            }
            state.scene.script_prelude = candidate;
            Ok(ExecResult {
                json: json!({
                    "ok": true,
                    "cmd": "set_prelude",
                    "bytes": state.scene.script_prelude.len(),
                    "lines": state.scene.script_prelude.lines().count(),
                    "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "get_prelude" => {
            Ok(ExecResult {
                json: json!({
                    "ok": true,
                    "cmd": "get_prelude",
                    "code": state.scene.script_prelude,
                    "bytes": state.scene.script_prelude.len(),
                    "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "ref_set" | "reference" => {
            let raw_path = s1(cmd.get("path"), "");
            if raw_path.is_empty() { return Err("missing reference image path".into()); }
            let resolved = resolve_read_path(state, raw_path)?;
            let img = load_image_rgba(&resolved)?;
            let resolved_str = resolved.display().to_string();
            let (w, h) = (img.width, img.height);
            state.scene.reference_path = Some(resolved_str.clone());
            state.ref_image = Some(img);
            let resp = json!({ "ok": true, "cmd": "ref_set", "path": resolved_str, "width": w, "height": h, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "game_budget" | "budget" => {
            let filter_targets: Option<Vec<String>> = if cmd.get("part").is_some() || cmd.get("parts").is_some() || cmd.get("group").is_some() {
                Some(resolve_target_parts_readonly(state, cmd)?)
            } else {
                None
            };
            let mut total_tris = 0usize;
            let mut total_verts = 0usize;
            let mut vis_parts = 0usize;
            let mut unique_mats: std::collections::HashSet<String> = std::collections::HashSet::new();
            let mut used_tex_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
            for (name, p) in &state.scene.parts {
                if let Some(ref ft) = filter_targets {
                    if !ft.contains(name) { continue; }
                } else if !p.visible {
                    continue;
                }
                if p.mesh.is_empty() { continue; }
                vis_parts += 1;
                total_tris += p.mesh.indices.len();
                total_verts += p.mesh.positions.len();
                unique_mats.insert(p.material.signature_key());
                for tk in [&p.material.albedo_tex, &p.material.normal_tex, &p.material.mr_tex, &p.material.emissive_tex] {
                    if let Some(k) = tk { used_tex_keys.insert(k.clone()); }
                }
            }
            let mut tex_pixels = 0u64;
            let mut max_tex_dim = 0u32;
            for tk in &used_tex_keys {
                if let Some(t) = state.scene.textures.get(tk) {
                    tex_pixels += t.width as u64 * t.height as u64;
                    max_tex_dim = max_tex_dim.max(t.width).max(t.height);
                }
            }
            let vram_raw_mb = (tex_pixels as f64 * 4.0 * 1.333) / (1024.0 * 1024.0); // RGBA8 + mipmaps
            let vram_bc7_mb = (tex_pixels as f64 * 1.0 * 1.333) / (1024.0 * 1024.0); // BC7/ASTC 8bpp + mipmaps
            let bone_count = state.scene.rig.as_ref().map(|r| r.bones.len()).unwrap_or(0);
            let anim_count = state.scene.animations.len();
            let tier = if total_tris <= 3_000 && unique_mats.len() <= 2 && max_tex_dim <= 512 {
                "lightweight_prop"
            } else if total_tris <= 15_000 && unique_mats.len() <= 6 {
                "stylized_game"
            } else if total_tris <= 60_000 {
                "mid_poly_hero"
            } else {
                "high_poly_showcase"
            };
            let mut hints: Vec<String> = Vec::new();
            if vis_parts > 16 && vis_parts > unique_mats.len().saturating_mul(4) {
                hints.push(format!("{vis_parts} visible parts share {} material(s) — merge static parts by material to cut draw calls", unique_mats.len()));
            }
            if max_tex_dim >= 1024 && total_tris <= 8_000 {
                hints.push(format!("max texture is {max_tex_dim}px on a lightweight mesh — make_lods with tex_max_sizes=[512,256] will cut VRAM 4x-16x"));
            }
            if total_tris > 25_000 {
                hints.push(format!("{total_tris} tris — generate LOD1/LOD2 with make_lods for distant instances"));
            }
            Ok(ExecResult {
                json: json!({
                    "ok": true,
                    "cmd": "game_budget",
                    "visible_parts": vis_parts,
                    "total_tris": total_tris,
                    "total_verts": total_verts,
                    "unique_materials": unique_mats.len(),
                    "texture_count": used_tex_keys.len(),
                    "max_tex_dim": max_tex_dim,
                    "est_vram_rgba_mb": (vram_raw_mb * 100.0).round() / 100.0,
                    "est_vram_compressed_mb": (vram_bc7_mb * 100.0).round() / 100.0,
                    "bone_count": bone_count,
                    "anim_count": anim_count,
                    "tier": tier,
                    "hints": hints,
                    "op_ms": ms(t0),
                }),
                png_bytes: None,
            })
        }
        "stats" | "status" => {
            let want_full = b1(cmd.get("full").or_else(|| cmd.get("verbose")).or_else(|| cmd.get("include_parts")), state.scene.parts.len() <= 64);
            let stats_val = if want_full { state.scene.stats_json() } else { state.scene.summary_json() };
            let mut warnings: Vec<String> = Vec::new();
            if !want_full {
                warnings.push(format!(
                    "parts list omitted ({} parts > 64); pass full=true or verbose=true (or call list_parts) to include all parts",
                    state.scene.parts.len()
                ));
            }
            Ok(ExecResult {
                json: json!({
                    "ok": true,
                    "stats": stats_val,
                    "parts_omitted": !want_full,
                    "warnings": warnings,
                    "undo_depth": state.undo_stack.len(),
                    "redo_depth": state.redo_stack.len(),
                    "snapshots": state.snapshots.keys().collect::<Vec<_>>(),
                    "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }

        // ==================== BATCH (ATOMIC OR CONTINUE-ON-ERROR EXECUTION!) ====================
        "batch" => {
            let depth = BATCH_DEPTH.with(|d| d.get());
            if depth >= 4 {
                return Err("nested batch depth limit (4) exceeded".into());
            }
            BATCH_DEPTH.with(|d| d.set(depth + 1));
            let _batch_guard = BatchDepthGuard;

            let cmds = cmd.get("commands").and_then(|v| v.as_array()).ok_or("missing commands array")?;
            let atomic = b1(cmd.get("atomic"), true);
            let include_results = b1(cmd.get("include_results"), false);
            let pre_scene = Box::new(state.scene.clone());
            let pre_undo = Box::new(state.undo_stack.clone());
            let pre_scene_epoch = state.scene_epoch;
            let pre_history_epoch = state.history_epoch;
            let backup = if atomic {
                Some(Box::new((
                    (*pre_scene).clone(),
                    (*pre_undo).clone(),
                    state.redo_stack.clone(),
                    state.snapshots.clone(),
                    state.last_baseline.clone(),
                    state.active_file.clone(),
                    state.ref_image.clone(),
                    state.tex_canvases.clone(),
                    pre_scene_epoch,
                    pre_history_epoch,
                )))
            } else {
                None
            };
            let prev_suppress = state.suppress_undo;
            if atomic {
                state.suppress_undo = true;
            }
            let mut results = Vec::with_capacity(cmds.len());
            let mut errors: Vec<Value> = Vec::new();
            let mut warnings: Vec<String> = Vec::new();
            let mut last_png: Option<Vec<u8>> = None;
            for (i, sub) in cmds.iter().enumerate() {
                match execute(state, sub) {
                    Ok(r) => {
                        if let Some(png) = r.png_bytes {
                            last_png = Some(png);
                        }
                        if let Some(wa) = r.json.get("warnings").and_then(|v| v.as_array()) {
                            let cname = sub.get("cmd").and_then(|v| v.as_str()).unwrap_or("cmd");
                            for wv in wa {
                                if let Some(ws) = wv.as_str() {
                                    let entry = format!("[step {i} {cname}] {ws}");
                                    if warnings.len() < 32 && !warnings.contains(&entry) {
                                        warnings.push(entry);
                                    }
                                }
                            }
                        }
                        results.push(r.json);
                    }
                    Err(e) => {
                        if let Some(bk) = backup {
                            state.suppress_undo = prev_suppress;
                            let (sc, ul, rd, sn, bl, af, rf, tc, se, he) = *bk;
                            state.scene = sc;
                            state.undo_stack = ul;
                            state.redo_stack = rd;
                            state.snapshots = sn;
                            state.last_baseline = bl;
                            state.active_file = af;
                            state.ref_image = rf;
                            state.tex_canvases = tc;
                            state.scene_epoch = se;
                            state.history_epoch = he;
                            return Err(format!("batch step {i} failed: {e}"));
                        }
                        errors.push(json!({ "step": i, "error": e }));
                    }
                }
            }
            state.suppress_undo = prev_suppress;
            if state.scene_epoch == pre_scene_epoch
                && state.history_epoch == pre_history_epoch
                && state.scene.revision != pre_scene.revision
                && results.len() > 1
            {
                if !pre_scene.parts.is_empty() {
                    state.last_baseline = crate::scene::DiffBaseline::capture(&pre_scene, "before_batch");
                }
                state.undo_stack = *pre_undo;
                state.undo_stack.push_back(*pre_scene);
                while state.undo_stack.len() > 32 {
                    state.undo_stack.pop_front();
                }
                state.redo_stack.clear();
            }
            let mut resp = json!({
                "ok": errors.is_empty(),
                "cmd": "batch",
                "steps": results.len() + errors.len(),
                "succeeded": results.len(),
                "failed": errors.len(),
                "errors": errors,
                "total_verts": state.scene.total_verts(),
                "total_tris": state.scene.total_tris(),
                "op_ms": ms(t0),
            });
            if !warnings.is_empty() { resp["warnings"] = json!(warnings); }
            if include_results { resp["results"] = json!(results); }
            if cmd.get("render").and_then(|v| v.as_bool()) != Some(true) {
                if let Some(png) = last_png {
                    return Ok(ExecResult { json: resp, png_bytes: Some(png) });
                }
            }
            attach_optional_render(state, cmd, resp, false, true)
        }

        // ==================== SDF CLAY ORGANIC SCULPTING ====================
        "clay_init" => {
            let part_name = s1(cmd.get("part"), "clay").to_string();
            if part_name.trim().is_empty() { return Err("part name cannot be empty".into()); }
            if let Some(existing) = state.scene.parts.get(&part_name) {
                if existing.locked { return Err(format!("part '{part_name}' is locked")); }
            }
            let explicit_group = cmd.get("group").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string());
            state.push_undo(&format!("clay_init:{part_name}"));
            let old_mat = state.scene.parts.get(&part_name).map(|p| p.material.clone());
            let old_grp = state.scene.parts.get(&part_name).map(|p| p.group.clone());
            let old_uvr = state.scene.parts.get(&part_name).and_then(|p| p.uv_recipe.clone());
            let mut p = Part::new(&part_name, crate::mesh::Mesh::new(), "clay");
            p.sdf = Some(SdfStack::default());
            if let Some(m) = old_mat { p.material = m; }
            p.group = explicit_group.or(old_grp).unwrap_or_default();
            p.uv_recipe = old_uvr;
            if let Some(ref mut am) = state.active_module {
                if p.group.is_empty() { p.group = am.group.clone(); }
                am.touched_parts.insert(part_name.clone());
            }
            state.scene.parts.insert(part_name.clone(), p);
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "clay_init", "part": part_name, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "clay_add" => {
            let part_name = s1(cmd.get("part"), "clay").to_string();
            if part_name.trim().is_empty() { return Err("part name cannot be empty".into()); }
            if let Some(existing) = state.scene.parts.get(&part_name) {
                if existing.locked { return Err(format!("part '{part_name}' is locked")); }
            }
            let id = s1(cmd.get("id"), "").to_string();
            let shape_name = s1(cmd.get("shape"), "sphere").to_ascii_lowercase();
            if !is_valid_clay_shape(&shape_name) {
                return Err(format!("unknown clay shape '{shape_name}'; valid: sphere, ellipsoid, capsule, box, rbox, cylinder, torus, tube, plane"));
            }
            let op_name = s1(cmd.get("op"), "smooth_union").to_ascii_lowercase();
            if !is_valid_clay_op(&op_name) {
                return Err(format!("unknown clay op '{op_name}'; valid: smooth_union, union, smooth_subtract, subtract, intersect, smooth_intersect, keep_above, keep_below"));
            }
            let op = match op_name.as_str() {
                "union" | "add" => SdfBoolOp::Union,
                "sub" | "subtract" | "cut" | "keep_above" | "keep_below" => SdfBoolOp::Subtract,
                "ssub" | "smooth_sub" | "smooth_subtract" | "carve" => SdfBoolOp::SmoothSubtract,
                "isect" | "intersect" | "clip" => SdfBoolOp::Intersect,
                "sisect" | "smooth_intersect" => SdfBoolOp::SmoothIntersect,
                _ => SdfBoolOp::SmoothUnion,
            };
            let blend = f1(cmd.get("blend").or_else(|| cmd.get("k")), 0.04);
            if blend < 0.0 { return Err(format!("invalid clay blend {blend}: must be >= 0")); }
            let mirror_x = b1(cmd.get("mirror_x"), false);
            let color = color_arg_strict(cmd.get("color"), [0.86, 0.72, 0.62], "color")?;
            let noise_amp = f1(cmd.get("noise_amp"), 0.0);
            let noise_freq = f1(cmd.get("noise_freq"), 6.0);
            let noise_seed = u1(cmd.get("noise_seed"), 42) as u32;

            // Helper: derive endpoints (a, b) from center/pos + height + rot when explicit a/b are omitted!
            let endpoints_from_center = |cmd: &Value| -> Result<([f32; 3], [f32; 3]), String> {
                if cmd.get("a").is_some() || cmd.get("b").is_some() {
                    Ok((
                        f3_strict(cmd.get("a"), [0.0, 0.0, 0.0], "a", false)?,
                        f3_strict(cmd.get("b"), [0.0, 0.4, 0.0], "b", false)?,
                    ))
                } else {
                    let c = Vec3::from_arr(f3_strict(cmd.get("center").or_else(|| cmd.get("pos")), [0.0, 0.2, 0.0], "center", false)?);
                    let h = f1(cmd.get("height").or_else(|| cmd.get("length")), 0.4).max(1e-4);
                    let rot = Vec3::from_arr(f3_strict(cmd.get("rotate_deg").or_else(|| cmd.get("rot")), [0.0, 0.0, 0.0], "rot", false)?);
                    let half_ax = Vec3::new(0.0, h * 0.5, 0.0).rotate_euler_deg(rot);
                    Ok(((c - half_ax).to_arr(), (c + half_ax).to_arr()))
                }
            };

            let prim = match shape_name.as_str() {
                "ellipsoid" | "oval" => SdfShape::Ellipsoid {
                    center: f3_strict(cmd.get("center").or_else(|| cmd.get("pos")), [0.0, 0.5, 0.0], "center", false)?,
                    radii: f3_strict(cmd.get("radii").or_else(|| cmd.get("scale")), [0.2, 0.25, 0.2], "radii", true)?,
                    rotate_deg: f3_strict(cmd.get("rotate_deg").or_else(|| cmd.get("rot")), [0.0, 0.0, 0.0], "rot", false)?,
                },
                "capsule" | "limb" => {
                    let (a, b) = endpoints_from_center(cmd)?;
                    SdfShape::Capsule {
                        a,
                        b,
                        r_a: f1(cmd.get("r_a").or_else(|| cmd.get("radius")), 0.08),
                        r_b: f1(cmd.get("r_b"), 0.0),
                    }
                }
                "box" | "rbox" | "round_box" => {
                    let half = if let Some(hv) = cmd.get("half") {
                        f3_strict(Some(hv), [0.2, 0.2, 0.2], "half", true)?
                    } else if let Some(sv) = cmd.get("size") {
                        let full = f3_strict(Some(sv), [0.4, 0.4, 0.4], "size", true)?;
                        [full[0] * 0.5, full[1] * 0.5, full[2] * 0.5]
                    } else {
                        [0.2, 0.2, 0.2]
                    };
                    if half[0] <= 0.0 || half[1] <= 0.0 || half[2] <= 0.0 {
                        return Err("clay_add rbox requires positive half/size extents".into());
                    }
                    SdfShape::RoundBox {
                        center: f3_strict(cmd.get("center").or_else(|| cmd.get("pos")), [0.0, 0.5, 0.0], "center", false)?,
                        half,
                        bevel: f1(cmd.get("bevel"), 0.03).max(0.0),
                        rotate_deg: f3_strict(cmd.get("rotate_deg").or_else(|| cmd.get("rot")), [0.0, 0.0, 0.0], "rot", false)?,
                    }
                }
                "cylinder" | "cyl" => {
                    let (a, b) = endpoints_from_center(cmd)?;
                    SdfShape::Cylinder {
                        a,
                        b,
                        radius: f1(cmd.get("radius"), 0.12),
                        bevel: f1(cmd.get("bevel"), 0.015),
                    }
                }
                "torus" | "ring" => {
                    let (def_maj, def_min) = if let Some(arr) = cmd.get("radii").and_then(|v| v.as_array()) {
                        if arr.len() >= 2 {
                            (
                                arr[0].as_f64().ok_or("clay_add torus radii[0] must be a number")? as f32,
                                arr[1].as_f64().ok_or("clay_add torus radii[1] must be a number")? as f32,
                            )
                        } else if arr.len() == 1 {
                            (
                                arr[0].as_f64().ok_or("clay_add torus radii[0] must be a number")? as f32,
                                0.05,
                            )
                        } else {
                            return Err("clay_add torus radii must be [major, minor]".into());
                        }
                    } else {
                        (0.2, 0.05)
                    };
                    let major = f1(cmd.get("major").or_else(|| cmd.get("radius")), def_maj);
                    let minor = f1(cmd.get("minor").or_else(|| cmd.get("thickness")).or_else(|| cmd.get("tube")), def_min);
                    if !major.is_finite() || !minor.is_finite() || major <= 0.0 || minor <= 0.0 {
                        return Err("clay_add torus requires positive major/radius and minor/thickness".into());
                    }
                    SdfShape::Torus {
                        center: f3_strict(cmd.get("center").or_else(|| cmd.get("pos")), [0.0, 0.5, 0.0], "center", false)?,
                        major,
                        minor,
                        rotate_deg: f3_strict(cmd.get("rotate_deg").or_else(|| cmd.get("rot")), [0.0, 0.0, 0.0], "rot", false)?,
                    }
                }
                "tube" | "strand" => {
                    let mut pts = Vec::new();
                    if let Some(arr) = cmd.get("points").and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Some(pa) = item.as_array() {
                                if pa.len() >= 4 {
                                    pts.push([
                                        pa[0].as_f64().unwrap_or(0.0) as f32,
                                        pa[1].as_f64().unwrap_or(0.0) as f32,
                                        pa[2].as_f64().unwrap_or(0.0) as f32,
                                        pa[3].as_f64().unwrap_or(0.05) as f32,
                                    ]);
                                }
                            }
                        }
                    }
                    SdfShape::Tube { points: pts }
                }
                "plane" | "cut_plane" => {
                    let mut n = f3(cmd.get("normal"), [0.0, 1.0, 0.0]);
                    if op_name == "keep_above" {
                        n = [0.0, 1.0, 0.0];
                    } else if op_name == "keep_below" {
                        n = [0.0, -1.0, 0.0];
                    }
                    SdfShape::Plane {
                        point: f3(cmd.get("point").or_else(|| cmd.get("pos")).or_else(|| cmd.get("center")), [0.0, 0.0, 0.0]),
                        normal: n,
                    }
                }
                _ => SdfShape::Sphere {
                    center: f3(cmd.get("center").or_else(|| cmd.get("pos")), [0.0, 0.5, 0.0]),
                    radius: f1(cmd.get("radius"), 0.25),
                },
            };

            state.push_undo(&format!("clay_add:{part_name}"));
            let part = state.scene.parts.entry(part_name.clone()).or_insert_with(|| {
                let mut np = Part::new(&part_name, crate::mesh::Mesh::new(), "clay");
                np.sdf = Some(SdfStack::default());
                np
            });
            let stack = part.sdf.get_or_insert_with(SdfStack::default);
            let node_id = if id.is_empty() { format!("n{}", stack.nodes.len()) } else { id };
            // Replace if same node id exists (allows instant live tweaking of a clay blob!)
            let new_node = SdfNode {
                id: node_id.clone(),
                op,
                blend,
                mirror_x,
                color,
                noise_amp,
                noise_freq,
                noise_seed,
                prim,
            };
            if let Some(existing) = stack.nodes.iter_mut().find(|n| n.id == node_id) {
                *existing = new_node;
            } else {
                stack.nodes.push(new_node);
            }
            let node_count = stack.nodes.len();

            if b1(cmd.get("build"), false) {
                let res = u1(cmd.get("res"), 44) as usize;
                let proj = u1(cmd.get("project_iters"), 2) as u32;
                let bounds = stack.auto_bounds();
                let mut m = stack.mesh_surface_nets(bounds, res, proj);
                m.flat_shading = b1(cmd.get("flat"), true);
                if let Some(dt) = cmd.get("decimate_tris").and_then(|v| v.as_u64()) {
                    m.decimate_qem(dt as usize);
                }
                let mut b_warns = Vec::new();
                insert_or_replace_part(state, &part_name, m, "clay", cmd, cmd.get("color").is_some(), false, &mut b_warns)?;
            } else if let Some(g) = cmd.get("group").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                if let Some(p) = state.scene.parts.get_mut(&part_name) {
                    p.group = g.to_string();
                }
            }
            let resp = json!({ "ok": true, "cmd": "clay_add", "part": part_name, "node_id": node_id, "nodes": node_count, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "clay_remove" => {
            let part_name = s1(cmd.get("part"), "clay");
            let id = s1(cmd.get("id"), "");
            {
                let chk = state.scene.parts.get(part_name).ok_or("part not found")?;
                if chk.sdf.is_none() { return Err("part has no clay SDF".into()); }
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
            }
            state.push_undo(&format!("clay_remove:{part_name}:{id}"));
            let part = state.scene.parts.get_mut(part_name).unwrap();
            let stack = part.sdf.as_mut().unwrap();
            let before = stack.nodes.len();
            stack.nodes.retain(|n| n.id != id);
            let removed = before - stack.nodes.len();
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "clay_remove", "removed": removed, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "clay_list" => {
            let part_name = s1(cmd.get("part"), "clay");
            let p = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
            let nodes: Vec<Value> = p.sdf.as_ref().map(|s| {
                s.nodes.iter().map(|n| json!({
                    "id": n.id, "op": format!("{:?}", n.op), "blend": n.blend, "mirror_x": n.mirror_x
                })).collect()
            }).unwrap_or_default();
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "clay_list", "part": part_name, "count": nodes.len(), "nodes": nodes, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "clay_build" => {
            let part_name = s1(cmd.get("part"), "clay").to_string();
            let req_res = pos_usize_arg(cmd.get("res"), 48, "res")?;
            let res = req_res.clamp(12, 192);
            let mut warnings = Vec::new();
            if req_res < 12 || req_res > 192 {
                warnings.push(format!("clay_build res clamped from {req_res} to {res} (limit 12..192)"));
            }
            let proj = u1(cmd.get("project_iters"), 2) as u32;
            let smooth_iters = u1(cmd.get("smooth_iters"), 0) as u32;
            let flat = b1(cmd.get("flat"), true);
            let decimate_tris = cmd.get("decimate_tris").and_then(|v| v.as_u64()).map(|x| x as usize);

            {
                let chk = state.scene.parts.get(&part_name).ok_or("part not found")?;
                if chk.sdf.is_none() { return Err("part has no SDF clay stack".into()); }
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
            }
            state.push_undo(&format!("clay_build:{part_name}"));
            let stack = state.scene.parts.get(&part_name).unwrap().sdf.as_ref().unwrap().clone();
            let bounds = stack.auto_bounds();
            let mut m = stack.mesh_surface_nets(bounds, res, proj);
            if smooth_iters > 0 {
                brush_smooth(&mut m, Vec3::ZERO, -1.0, smooth_iters, 0.45, true, Falloff::Constant, &BrushMask::default());
            }
            if let Some(dt) = decimate_tris {
                m.decimate_qem(dt);
            }
            m.flat_shading = flat;
            let (nv, nt) = (m.positions.len(), m.indices.len());
            if nt == 0 || nv == 0 {
                warnings.push(format!("ZERO_TRIS: clay_build '{part_name}' produced empty geometry (check plane normals / subtract ops!)"));
            }
            insert_or_replace_part(state, &part_name, m, "clay", cmd, false, false, &mut warnings)?;
            let mut resp = json!({ "ok": true, "cmd": "clay_build", "part": part_name, "verts": nv, "tris": nt, "warnings": warnings, "op_ms": ms(t0) });
            if let Some(p) = state.scene.parts.get(&part_name) {
                attach_bbox(&mut resp, &p.mesh);
            }
            attach_optional_render(state, cmd, resp, false, true)
        }

        // ==================== PART CREATION & MANAGEMENT ====================
        "add_part" | "create" | "loft" | "extrude" | "lathe" | "hollow_frame" | "gem" | "card" | "leaf_card" | "foliage_card" => {
            let name = match cmd.get("name").or_else(|| cmd.get("part")) {
                Some(v) => {
                    let s = v.as_str().ok_or("part 'name' must be a string")?;
                    if s.trim().is_empty() { return Err("part name cannot be empty".into()); }
                    s.to_string()
                }
                None => "part".to_string(),
            };
            if let Some(existing) = state.scene.parts.get(&name) {
                if existing.locked { return Err(format!("part '{name}' is locked")); }
            }
            let kind = if matches!(action, "loft" | "extrude" | "lathe" | "hollow_frame" | "gem") {
                action.to_ascii_lowercase()
            } else if matches!(action, "card" | "leaf_card" | "foliage_card") {
                "card".to_string()
            } else {
                s1(cmd.get("kind").or_else(|| cmd.get("shape")), "sphere").to_ascii_lowercase()
            };
            let is_card_kind = matches!(kind.as_str(), "card" | "leaf_card" | "foliage_card");
            let had_explicit_color = cmd.get("color").filter(|v| !v.is_null()).is_some();
            let color = color_arg_strict(cmd.get("color"), if is_card_kind { [1.0, 1.0, 1.0] } else { [0.82, 0.76, 0.68] }, "color")?;
            let mut pos = Vec3::from_arr(f3_strict(cmd.get("pos").or_else(|| cmd.get("center")), [0.0, 0.0, 0.0], "pos", false)?);
            let rot = parse_rot_deg(cmd)?;
            let scale = Vec3::from_arr(f3_strict(cmd.get("scale"), [1.0, 1.0, 1.0], "scale", true)?);
            check_nonzero_scale(scale)?;
            let flat = b1(cmd.get("flat"), !is_card_kind);
            let tag = s1(cmd.get("tag"), &kind).to_string();
            let mirror_x = b1(cmd.get("mirror_x"), false);
            let mut axis_vec_opt: Option<Vec3> = if !is_card_kind {
                if let Some(av) = cmd.get("axis").filter(|v| v.is_array()) {
                    let v = Vec3::from_arr(f3_strict(Some(av), [0.0, 1.0, 0.0], "axis", false)?);
                    if v.len_sq() < 1e-8 { return Err("invalid axis: zero vector".into()); }
                    Some(v.norm())
                } else { None }
            } else { None };
            let mut warnings = Vec::new();

            let mut m = match kind.as_str() {
                "card" | "leaf_card" | "foliage_card" => {
                    let cw = finite_f1(cmd.get("width"), 0.35, "width")?;
                    let cl = finite_f1(cmd.get("length").or_else(|| cmd.get("height")), 0.55, "length")?;
                    if cw <= 0.0 || cl <= 0.0 {
                        return Err(format!("invalid card dimensions (width={cw}, length={cl}): must be > 0"));
                    }
                    let su = nonneg_u32_arg(cmd.get("segs_u").or_else(|| cmd.get("seg_u")), 4, "segs_u")?.max(1) as usize;
                    let sv = nonneg_u32_arg(cmd.get("segs_v").or_else(|| cmd.get("seg_v")), 6, "segs_v")?.max(1) as usize;
                    let bend_deg = finite_f1(cmd.get("bend_deg").or_else(|| cmd.get("bend")), 24.0, "bend_deg")?;
                    let arch = finite_f1(cmd.get("arch"), 0.08, "arch")?;
                    let cup = finite_f1(cmd.get("cup"), 0.06, "cup")?;
                    let twist_deg = finite_f1(cmd.get("twist_deg"), 0.0, "twist_deg")?;
                    let taper_base = finite_f1(cmd.get("taper_base"), 1.0, "taper_base")?;
                    let taper_tip = finite_f1(cmd.get("taper_tip"), 1.0, "taper_tip")?;
                    let pivot = s1(cmd.get("pivot"), "base");
                    let axis = s1(cmd.get("axis"), "z");
                    make_card(cw, cl, su, sv, bend_deg, arch, cup, twist_deg, taper_base, taper_tip, pivot, axis, color)
                }
                "icosphere" | "sphere" | "ball" => {
                    let radius = f1(cmd.get("radius"), 0.25);
                    if !radius.is_finite() || radius <= 0.0 {
                        return Err(format!("invalid sphere radius {radius}: must be > 0"));
                    }
                    let req_subdiv = u1(cmd.get("subdiv"), 2) as u32;
                    let subdiv = req_subdiv.min(5);
                    if req_subdiv > 5 {
                        warnings.push(format!("subdiv clamped from {req_subdiv} to {subdiv}"));
                    }
                    make_icosphere(radius, subdiv, color)
                }
                "box" | "cube" => {
                    // Explicit convention: `half` = half-extents, `size` = FULL extents (half = size * 0.5)!
                    let half = if cmd.get("half").is_some() {
                        Vec3::from_arr(f3_strict(cmd.get("half"), [0.2, 0.2, 0.2], "half", true)?)
                    } else if cmd.get("size").is_some() {
                        Vec3::from_arr(f3_strict(cmd.get("size"), [0.4, 0.4, 0.4], "size", true)?) * 0.5
                    } else {
                        Vec3::new(0.2, 0.2, 0.2)
                    };
                    if half.x <= 0.0 || half.y <= 0.0 || half.z <= 0.0 {
                        return Err(format!("invalid box dimensions [{:.3}, {:.3}, {:.3}]: must be > 0", half.x * 2.0, half.y * 2.0, half.z * 2.0));
                    }
                    make_subdiv_box(half, u1(cmd.get("segs"), 2) as u32, f1(cmd.get("bevel"), 0.0), color)
                }
                "hollow_frame" | "frame" | "buckle" => {
                    let fw = f1(cmd.get("width"), 0.08);
                    let fh = f1(cmd.get("height"), 0.08);
                    let ft = f1(cmd.get("thickness"), 0.015);
                    let fd = f1(cmd.get("depth"), 0.02);
                    if fw <= 0.0 || fh <= 0.0 || ft <= 0.0 || fd <= 0.0 {
                        return Err(format!("invalid hollow_frame dimensions (width={fw}, height={fh}, thickness={ft}, depth={fd} must be > 0)"));
                    }
                    if ft * 2.0 >= fw.min(fh) {
                        return Err(format!("invalid hollow_frame: thickness ({ft}) * 2 must be < min(width={fw}, height={fh})"));
                    }
                    make_hollow_frame(fw, fh, ft, fd, u1(cmd.get("sides"), 4) as usize, color)
                }
                "gem" | "lens" | "dome" => {
                    let r = f1(cmd.get("radius"), 0.08);
                    let gh = f1(cmd.get("height").or_else(|| cmd.get("dome_height")), 0.03);
                    if r <= 0.0 || gh <= 0.0 {
                        return Err(format!("invalid gem/dome dimensions: radius ({r}) and height ({gh}) must be > 0"));
                    }
                    make_gem(r, gh, u1(cmd.get("sides"), 8) as usize, u1(cmd.get("rings"), 2) as usize, color)
                }
                "cylinder" | "cyl" | "cone" => {
                    let rb = f1(cmd.get("r_bot").or_else(|| cmd.get("radius")), 0.15);
                    let rt = f1(cmd.get("r_top"), if kind == "cone" { 0.01 } else { rb });
                    let from_v = cmd.get("from").filter(|v| !v.is_null()).or_else(|| cmd.get("a").filter(|v| !v.is_null()));
                    let to_v = cmd.get("to").filter(|v| !v.is_null()).or_else(|| cmd.get("b").filter(|v| !v.is_null()));
                    let ch = if let (Some(fv), Some(tv)) = (from_v, to_v) {
                        let pa = Vec3::from_arr(f3_strict(Some(fv), [0.0; 3], "from", false)?);
                        let pb = Vec3::from_arr(f3_strict(Some(tv), [0.0, 0.5, 0.0], "to", false)?);
                        let diff = pb - pa;
                        let len = diff.len();
                        if len < 1e-5 { return Err(format!("{kind} from and to points coincide")); }
                        pos = (pa + pb) * 0.5;
                        axis_vec_opt = Some(diff * (1.0 / len));
                        len
                    } else {
                        f1(cmd.get("height"), 0.5)
                    };
                    if rb < 0.0 || rt < 0.0 || (rb <= 0.0 && rt <= 0.0) {
                        return Err(format!("invalid {kind} radius (r_bot={rb}, r_top={rt}): radii must be >= 0 and at least one > 0"));
                    }
                    if ch <= 0.0 {
                        return Err(format!("invalid {kind} height {ch}: must be > 0"));
                    }
                    make_cylinder_caps(
                        rb, rt, ch,
                        u1(cmd.get("sides"), 12) as u32,
                        u1(cmd.get("rings").or_else(|| cmd.get("segs")), 2) as u32,
                        color,
                        b1(cmd.get("cap_bottom"), true),
                        b1(cmd.get("cap_top"), true),
                    )
                }
                "torus" | "ring" => {
                    let maj = f1(cmd.get("major").or_else(|| cmd.get("radius")), 0.2);
                    let minr = f1(cmd.get("minor").or_else(|| cmd.get("thickness")), 0.05);
                    if !maj.is_finite() || !minr.is_finite() || maj <= 0.0 || minr <= 0.0 {
                        return Err(format!("invalid torus radii (major/radius={maj}, minor/thickness={minr}): must be > 0"));
                    }
                    make_torus(
                        maj, minr,
                        u1(cmd.get("seg_u").or_else(|| cmd.get("sides")), 16) as u32,
                        u1(cmd.get("seg_v").or_else(|| cmd.get("rings")).or_else(|| cmd.get("segs")), 10) as u32,
                        color,
                    )
                }
                "strand" | "tube" | "hair" => {
                    let def_r = f1(cmd.get("radius"), 0.05).max(0.001);
                    let mut pts = Vec::new();
                    if let Some(arr) = cmd.get("points").and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Ok(sp) = serde_json::from_value::<StrandPoint>(item.clone()) {
                                pts.push(sp);
                            } else if let Some(pa) = item.as_array() {
                                if pa.len() >= 3 {
                                    let rx = pa.get(3).and_then(|x| x.as_f64()).map(|v| v as f32).unwrap_or(def_r).max(0.0005);
                                    let ry = pa.get(4).and_then(|x| x.as_f64()).map(|v| v as f32).unwrap_or(0.0);
                                    let tw = pa.get(5).and_then(|x| x.as_f64()).map(|v| v as f32).unwrap_or(0.0);
                                    pts.push(StrandPoint {
                                        pos: [
                                            pa[0].as_f64().unwrap_or(0.0) as f32,
                                            pa[1].as_f64().unwrap_or(0.0) as f32,
                                            pa[2].as_f64().unwrap_or(0.0) as f32,
                                        ],
                                        rx, ry, twist_deg: tw,
                                    });
                                }
                            }
                        }
                    }
                    if pts.len() < 2 {
                        return Err("strand requires at least 2 points ([[x,y,z],...] or [[x,y,z,r],...])".into());
                    }
                    let plen: f32 = pts.windows(2).map(|w| Vec3::from_arr(w[0].pos).dist(Vec3::from_arr(w[1].pos))).sum();
                    if plen < 1e-6 {
                        return Err("strand path is degenerate (all points coincide; length is 0)".into());
                    }
                    let up_hint = cmd.get("up_hint").map(|u| Vec3::from_arr(f3(Some(u), [0.0, 1.0, 0.0])));
                    make_strand_ext(
                        &pts,
                        u1(cmd.get("samples"), 10) as usize,
                        u1(cmd.get("sides"), 6) as usize,
                        s1(cmd.get("profile"), "circle"),
                        b1(cmd.get("cap_start"), true),
                        b1(cmd.get("cap_end"), true),
                        b1(cmd.get("closed"), false),
                        color,
                        up_hint,
                    )
                }
                "lathe" | "revolve" => {
                    let mut prof = Vec::new();
                    if let Some(arr) = cmd.get("profile").and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Some(pa) = item.as_array() {
                                if pa.len() >= 2 {
                                    let r = pa[0].as_f64().unwrap_or(0.1) as f32;
                                    let y = pa[1].as_f64().unwrap_or(0.0) as f32;
                                    if r < 0.0 {
                                        return Err(format!("invalid lathe profile: negative radius {r} (must be >= 0)"));
                                    }
                                    prof.push([r, y]);
                                }
                            }
                        }
                    }
                    if prof.len() < 2 {
                        return Err("lathe requires at least 2 [radius, y] profile points".into());
                    }
                    let closed_prof = b1(cmd.get("closed_profile").or_else(|| cmd.get("closed")), false);
                    crate::mesh::make_lathe_ex(
                        &prof,
                        u1(cmd.get("sides"), 16) as u32,
                        color,
                        b1(cmd.get("cap_bottom"), true),
                        b1(cmd.get("cap_top"), true),
                        closed_prof,
                    )
                }
                "extrude" | "poly" => {
                    let mut poly = Vec::new();
                    if let Some(arr) = cmd.get("polygon").or_else(|| cmd.get("points")).and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Some(pa) = item.as_array() {
                                if pa.len() >= 2 {
                                    poly.push([pa[0].as_f64().unwrap_or(0.0) as f32, pa[1].as_f64().unwrap_or(0.0) as f32]);
                                }
                            }
                        }
                    }
                    if poly.len() < 3 || polygon_abs_area(&poly) < 1e-8 {
                        return Err("extrude polygon is degenerate (needs >= 3 non-collinear points with non-zero area)".into());
                    }
                    if polygon_has_self_intersection(&poly) {
                        return Err("extrude polygon is self-intersecting (edges cross)".into());
                    }
                    let depth = f1(cmd.get("depth"), 0.06);
                    if !depth.is_finite() || depth <= 1e-6 {
                        return Err(format!("extrude depth must be > 0 (got {depth})"));
                    }
                    let bevel = f1(cmd.get("bevel"), 0.01);
                    if !bevel.is_finite() || bevel < 0.0 {
                        return Err(format!("extrude bevel must be >= 0 (got {bevel})"));
                    }
                    make_extrude(&poly, depth, bevel, color)
                }
                "loft" => {
                    if let Some(arr) = cmd.get("rings").and_then(|v| v.as_array()) {
                        if arr.len() < 2 {
                            return Err("loft requires at least 2 rings".into());
                        }
                        // Support parametric ellipse rings: [[y, rx, rz, cx?, cz?, flat_front?, twist_deg?, squareness?], ...]
                        // OR explicit vertex rings: [[[x,y,z], ...], ...]
                        let is_param = arr.first().and_then(|x| x.as_array()).and_then(|r| r.first()).map(|e| e.is_number()).unwrap_or(false);
                        if is_param {
                            let mut rings = Vec::new();
                            let mut max_r = 0.0f32;
                            for rv in arr {
                                if let Some(ra) = rv.as_array() {
                                    let g = |i: usize, d: f32| ra.get(i).and_then(|x| x.as_f64()).unwrap_or(d as f64) as f32;
                                    let rx = g(1, 0.2);
                                    let rz = g(2, rx);
                                    if rx < 0.0 || rz < 0.0 {
                                        return Err(format!("invalid loft ring radii (rx={rx}, rz={rz}): must be >= 0"));
                                    }
                                    max_r = max_r.max(rx).max(rz);
                                    let def_ff = f1(cmd.get("flat_front"), 0.0);
                                    let def_tw = f1(cmd.get("twist_deg"), 0.0);
                                    rings.push([g(0, 0.0), rx, rz, g(3, 0.0), g(4, 0.0), g(5, def_ff), g(6, def_tw), g(7, 0.0)]);
                                }
                            }
                            if max_r <= 1e-6 {
                                return Err("degenerate loft: all ring radii are 0".into());
                            }
                            let req_sides = cmd.get("sides").and_then(|v| v.as_i64());
                            let raw_sides = u1(cmd.get("sides"), 16) as usize;
                            let sides = raw_sides.clamp(3, 128);
                            if let Some(rs) = req_sides {
                                if rs < 3 || rs > 128 {
                                    warnings.push(format!("loft sides clamped from {rs} to {sides} (limit 3..128)"));
                                }
                            }
                            make_param_loft(&rings, sides, b1(cmd.get("cap_bottom"), true), b1(cmd.get("cap_top"), true), color)
                        } else {
                            let mut rings = Vec::new();
                            for (ri, rv) in arr.iter().enumerate() {
                                let ra = rv.as_array().ok_or_else(|| format!("loft ring {ri} must be an array of [x,y,z] points"))?;
                                if ra.len() < 3 {
                                    return Err(format!("loft ring {ri} needs at least 3 points (got {})", ra.len()));
                                }
                                let mut pts = Vec::with_capacity(ra.len());
                                for pv in ra { pts.push(f3(Some(pv), [0.0; 3])); }
                                rings.push(pts);
                            }
                            let n0 = rings[0].len();
                            for (ri, ring) in rings.iter().enumerate().skip(1) {
                                if ring.len() != n0 {
                                    return Err(format!(
                                        "loft rings have mismatched vertex counts: ring 0 has {n0} points, ring {ri} has {} points",
                                        ring.len()
                                    ));
                                }
                            }
                            make_loft_rings(&rings, b1(cmd.get("cap_bottom"), true), b1(cmd.get("cap_top"), true), color)
                        }
                    } else {
                        return Err("loft requires rings array".into());
                    }
                }
                _ => return Err(format!("unknown part kind: {kind}")),
            };
            if let Some(ax) = axis_vec_opt {
                crate::mesh::orient_mesh_to_axis(&mut m, ax);
            }
            m.transform(pos, rot, scale);
            if mirror_x {
                m.mirror_copy('x');
            }
            m.flat_shading = flat;
            let (nv, nt) = (m.positions.len(), m.indices.len());
            if nt == 0 || nv == 0 {
                warnings.push(format!("ZERO_TRIS: add_part '{name}' ({kind}) produced empty mesh — check schema!"));
            }
            state.push_undo(&format!("add_part:{name}"));
            insert_or_replace_part(state, &name, m, &tag, cmd, had_explicit_color, is_card_kind, &mut warnings)?;
            let mut resp = json!({ "ok": true, "cmd": "add_part", "part": name, "verts": nv, "tris": nt, "warnings": warnings, "op_ms": ms(t0) });
            if let Some(p) = state.scene.parts.get(&name) {
                attach_bbox(&mut resp, &p.mesh);
            }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "tube" | "ribbon" | "spike" => {
            let name = match cmd.get("name").or_else(|| cmd.get("part")) {
                Some(v) => {
                    let s = v.as_str().ok_or("part 'name' must be a string")?;
                    if s.trim().is_empty() { return Err("part name cannot be empty".into()); }
                    s.to_string()
                }
                None => action.to_string(),
            };
            if let Some(existing) = state.scene.parts.get(&name) {
                if existing.locked { return Err(format!("part '{name}' is locked")); }
            }
            let had_explicit_color = cmd.get("color").filter(|v| !v.is_null()).is_some();
            let color = color_arg_strict(cmd.get("color"), [0.78, 0.78, 0.80], "color")?;
            let flat = b1(cmd.get("flat"), true);
            let mirror_x = b1(cmd.get("mirror_x"), false);
            let up_hint = cmd.get("up_hint").and_then(|v| v.as_array()).and_then(|a| {
                if a.len() >= 3 {
                    Some(Vec3::new(a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32))
                } else { None }
            });
            let mut m = match action {
                "tube" => {
                    let def_r = f1(cmd.get("radius"), 0.025).max(0.001);
                    let def_rx = f1(cmd.get("rx"), def_r).max(0.001);
                    let def_ry = f1(cmd.get("ry"), def_rx).max(0.001);
                    let pts_arr = cmd.get("points").and_then(|v| v.as_array()).ok_or("tube requires points: [[x,y,z],...] or [[x,y,z,r],...]")?;
                    let mut spts = Vec::with_capacity(pts_arr.len());
                    for item in pts_arr {
                        if let Some(a) = item.as_array() {
                            if a.len() >= 3 {
                                let rx = a.get(3).and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(def_rx).max(0.0005);
                                let ry = a.get(4).and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(if a.len() >= 4 { rx * (def_ry / def_rx) } else { def_ry }).max(0.0005);
                                let tw = a.get(5).and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(0.0);
                                spts.push(StrandPoint {
                                    pos: [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32],
                                    rx, ry, twist_deg: tw,
                                });
                            }
                        }
                    }
                    // Deduplicate consecutive identical control points (prevents zero-length non-manifold rings!)
                    let mut dedup_pts: Vec<StrandPoint> = Vec::with_capacity(spts.len());
                    for sp in spts {
                        if let Some(prev) = dedup_pts.last() {
                            if Vec3::from_arr(prev.pos).dist(Vec3::from_arr(sp.pos)) < 1e-6 {
                                continue;
                            }
                        }
                        dedup_pts.push(sp);
                    }
                    if dedup_pts.len() < 2 {
                        return Err("tube path is degenerate (fewer than 2 distinct control points)".into());
                    }
                    let samples = u1(cmd.get("samples"), (dedup_pts.len() * 3).clamp(6, 48) as u64) as usize;
                    let sides = u1(cmd.get("sides"), 8) as usize;
                    let profile = s1(cmd.get("profile"), "circle");
                    let closed = b1(cmd.get("closed"), false);
                    let cap_start = b1(cmd.get("cap_start"), !closed);
                    let cap_end = b1(cmd.get("cap_end"), !closed);
                    make_strand_ext(&dedup_pts, samples, sides, profile, cap_start, cap_end, closed, color, up_hint)
                }
                "ribbon" => {
                    let w_half = (f1(cmd.get("width"), 0.05) * 0.5).max(0.001);
                    let t_half = (f1(cmd.get("thickness"), 0.012) * 0.5).max(0.0005);
                    let base_tw = f1(cmd.get("twist_deg"), 0.0);
                    let pts_arr = cmd.get("points").and_then(|v| v.as_array()).ok_or("ribbon requires points: [[x,y,z],...]")?;
                    let mut spts = Vec::with_capacity(pts_arr.len());
                    for item in pts_arr {
                        if let Some(a) = item.as_array() {
                            if a.len() >= 3 {
                                let rx = a.get(3).and_then(|v| v.as_f64()).map(|v| (v as f32) * 0.5).unwrap_or(w_half).max(0.001);
                                let ry = a.get(4).and_then(|v| v.as_f64()).map(|v| (v as f32) * 0.5).unwrap_or(t_half).max(0.0005);
                                let tw = a.get(5).and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(base_tw);
                                spts.push(StrandPoint {
                                    pos: [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32],
                                    rx, ry, twist_deg: tw,
                                });
                            }
                        }
                    }
                    let mut dedup_pts: Vec<StrandPoint> = Vec::with_capacity(spts.len());
                    for sp in spts {
                        if let Some(prev) = dedup_pts.last() {
                            if Vec3::from_arr(prev.pos).dist(Vec3::from_arr(sp.pos)) < 1e-6 {
                                continue;
                            }
                        }
                        dedup_pts.push(sp);
                    }
                    if dedup_pts.len() < 2 {
                        return Err("ribbon path is degenerate (fewer than 2 distinct control points)".into());
                    }
                    let samples = u1(cmd.get("samples"), (dedup_pts.len() * 3).clamp(6, 48) as u64) as usize;
                    let closed = b1(cmd.get("closed"), false);
                    make_strand_ext(&dedup_pts, samples, 4, "rect", !closed, !closed, closed, color, up_hint)
                }
                _ => {
                    // "spike": ergonomic curved hair lock / grass blade / horn / fang from base -> mid -> tip
                    let base = Vec3::from_arr(f3_strict(cmd.get("base").or_else(|| cmd.get("pos")), [0.0, 0.0, 0.0], "base", false)?);
                    let tip = Vec3::from_arr(f3_strict(cmd.get("tip"), [base.x, base.y + 0.18, base.z], "tip", false)?);
                    let bend = Vec3::from_arr(f3_strict(cmd.get("bend"), [0.0, 0.0, 0.0], "bend", false)?);
                    let mid = if let Some(ma) = cmd.get("mid") {
                        Vec3::from_arr(f3_strict(Some(ma), ((base + tip) * 0.5).to_arr(), "mid", false)?)
                    } else {
                        (base + tip) * 0.5 + bend
                    };
                    if base.dist(mid) + mid.dist(tip) < 1e-6 {
                        return Err("spike is degenerate (base and tip coincide with zero length)".into());
                    }
                    let r_base = f1(cmd.get("r_base").or_else(|| cmd.get("radius")), 0.045).max(0.002);
                    let rx_base = f1(cmd.get("width"), r_base * 2.0) * 0.5;
                    let ry_base = f1(cmd.get("thickness"), r_base * 1.4) * 0.5;
                    let r_mid_scale = f1(cmd.get("r_mid"), r_base * 0.65) / r_base;
                    let r_tip = f1(cmd.get("r_tip"), 0.002).max(0.0005);
                    let tw = f1(cmd.get("twist_deg"), 0.0);
                    let spts = vec![
                        StrandPoint { pos: base.to_arr(), rx: rx_base, ry: ry_base, twist_deg: 0.0 },
                        StrandPoint { pos: mid.to_arr(), rx: (rx_base * r_mid_scale).max(0.001), ry: (ry_base * r_mid_scale).max(0.001), twist_deg: tw * 0.5 },
                        StrandPoint { pos: tip.to_arr(), rx: r_tip, ry: r_tip, twist_deg: tw },
                    ];
                    let samples = u1(cmd.get("samples"), 6) as usize;
                    let sides = u1(cmd.get("sides"), 5) as usize;
                    let profile = s1(cmd.get("profile"), "blade");
                    make_strand_ext(&spts, samples, sides, profile, true, true, false, color, up_hint)
                }
            };
            m.flat_shading = flat;
            if mirror_x {
                m.mirror_copy('x');
            }
            m.compute_normals();
            let (nv, nt) = (m.positions.len(), m.indices.len());
            state.push_undo(&format!("{action}:{name}"));
            let mut warnings = Vec::new();
            insert_or_replace_part(state, &name, m, action, cmd, had_explicit_color, false, &mut warnings)?;
            let mut resp = json!({ "ok": true, "cmd": action, "part": name, "verts": nv, "tris": nt, "op_ms": ms(t0) });
            if !warnings.is_empty() { resp["warnings"] = json!(warnings); }
            if let Some(p) = state.scene.parts.get(&name) { attach_bbox(&mut resp, &p.mesh); }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "sweep" => {
            let name = match cmd.get("name").or_else(|| cmd.get("part")) {
                Some(v) => {
                    let s = v.as_str().ok_or("sweep 'name' must be a string")?;
                    if s.trim().is_empty() { return Err("sweep part name cannot be empty".into()); }
                    s.to_string()
                }
                None => "sweep".to_string(),
            };
            if let Some(existing) = state.scene.parts.get(&name) {
                if existing.locked { return Err(format!("part '{name}' is locked")); }
                if !b1(cmd.get("overwrite"), true) {
                    return Err(format!("part '{name}' already exists"));
                }
            }
            let path_arr = cmd.get("path").or_else(|| cmd.get("points")).and_then(|v| v.as_array())
                .ok_or("sweep requires 'path' (or 'points'): [[x,y,z],...] or [[x,y,z,scale],...]")?;
            let mut path_pts: Vec<(Vec3, f32)> = Vec::with_capacity(path_arr.len());
            for (idx, item) in path_arr.iter().enumerate() {
                let a = item.as_array().ok_or_else(|| format!("sweep path[{idx}] must be [x,y,z] or [x,y,z,scale]"))?;
                if a.len() < 3 {
                    return Err(format!("sweep path[{idx}] requires at least 3 coordinates"));
                }
                let x = a[0].as_f64().ok_or_else(|| format!("sweep path[{idx}][0] must be a number"))? as f32;
                let y = a[1].as_f64().ok_or_else(|| format!("sweep path[{idx}][1] must be a number"))? as f32;
                let z = a[2].as_f64().ok_or_else(|| format!("sweep path[{idx}][2] must be a number"))? as f32;
                let sc = a.get(3).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                if !(x.is_finite() && y.is_finite() && z.is_finite() && sc.is_finite()) {
                    return Err(format!("sweep path[{idx}] contains non-finite coordinates"));
                }
                path_pts.push((Vec3::new(x, y, z), sc.max(1e-3)));
            }
            let (profile_pts, preset_closed) = if let Some(prof_v) = cmd.get("profile").filter(|v| !v.is_null()) {
                let arr = prof_v.as_array().ok_or("sweep 'profile' must be [[x,y],...]")?;
                let mut pts = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let a = item.as_array().ok_or_else(|| format!("sweep profile[{idx}] must be [x,y]"))?;
                    if a.len() < 2 { return Err(format!("sweep profile[{idx}] requires [x,y]")); }
                    let px = a[0].as_f64().ok_or_else(|| format!("sweep profile[{idx}][0] must be number"))? as f32;
                    let py = a[1].as_f64().ok_or_else(|| format!("sweep profile[{idx}][1] must be number"))? as f32;
                    if !px.is_finite() || !py.is_finite() {
                        return Err(format!("sweep profile[{idx}] contains non-finite coordinates"));
                    }
                    pts.push([px, py]);
                }
                (pts, true)
            } else {
                let pr = s1(cmd.get("profile_preset").or_else(|| cmd.get("preset")), "diamond");
                let w = finite_f1(cmd.get("width"), 0.06, "width")?;
                let h = finite_f1(cmd.get("height"), 0.025, "height")?;
                crate::modeling::sweep_profile_preset(pr, w, h)?
            };
            let closed_profile = b1(cmd.get("closed_profile"), preset_closed);
            let closed_path = b1(cmd.get("closed_path").or_else(|| cmd.get("closed")), false);
            let default_samples = (path_pts.len() * 4).clamp(8, 96);
            let samples = pos_usize_arg(cmd.get("samples"), default_samples, "samples")?.clamp(2, 256);
            let smooth = b1(cmd.get("smooth"), true);
            let sag = finite_f1(cmd.get("sag"), 0.0, "sag")?;
            let scale_start = finite_f1(cmd.get("scale_start"), 1.0, "scale_start")?;
            let scale_end = finite_f1(cmd.get("scale_end"), 1.0, "scale_end")?;
            let twist_deg = finite_f1(cmd.get("twist_deg"), 0.0, "twist_deg")?;
            let taper = finite_f1(cmd.get("taper"), 0.0, "taper")?;
            let cap = b1(cmd.get("cap"), closed_profile && !closed_path);
            let had_explicit_color = cmd.get("color").filter(|v| !v.is_null()).is_some();
            let color = color_arg_strict(cmd.get("color"), [0.78, 0.78, 0.80], "color")?;
            let flat = b1(cmd.get("flat"), false);
            let mirror_x = b1(cmd.get("mirror_x"), false);

            let mut m = crate::modeling::build_sweep_mesh(
                &profile_pts, &path_pts, samples, smooth, sag, closed_path, closed_profile,
                scale_start, scale_end, twist_deg, taper, cap, color, flat,
            )?;
            if mirror_x {
                m.mirror_copy('x');
                m.compute_normals();
            }
            let (nv, nt) = (m.positions.len(), m.indices.len());
            state.push_undo(&format!("sweep:{name}"));
            let mut warnings = Vec::new();
            insert_or_replace_part(state, &name, m, "sweep", cmd, had_explicit_color, !closed_profile, &mut warnings)?;
            let mut resp = json!({
                "ok": true, "cmd": "sweep", "part": name,
                "verts": nv, "tris": nt, "samples": samples,
                "closed_path": closed_path, "closed_profile": closed_profile, "op_ms": ms(t0)
            });
            if !warnings.is_empty() { resp["warnings"] = json!(warnings); }
            if let Some(p) = state.scene.parts.get(&name) { attach_bbox(&mut resp, &p.mesh); }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "body" | "body_hull" | "silhouette_body" => {
            let name = match cmd.get("name").or_else(|| cmd.get("part")) {
                Some(v) => {
                    let s = v.as_str().ok_or("body 'name' must be a string")?;
                    if s.trim().is_empty() { return Err("body part name cannot be empty".into()); }
                    s.to_string()
                }
                None => "body".to_string(),
            };
            if let Some(existing) = state.scene.parts.get(&name) {
                if existing.locked { return Err(format!("part '{name}' is locked")); }
                if !b1(cmd.get("overwrite"), true) {
                    return Err(format!("part '{name}' already exists"));
                }
            }
            let parse_sil = |key: &str, allow_scalar: bool, default_val: Option<f32>| -> Result<Vec<[f32; 2]>, String> {
                match cmd.get(key) {
                    None | Some(Value::Null) => {
                        if let Some(dv) = default_val {
                            Ok(vec![[0.0, dv]])
                        } else {
                            Err(format!("body requires '{key}' silhouette [[s, val], ...]"))
                        }
                    }
                    Some(v) if allow_scalar && v.is_number() => {
                        let c = v.as_f64().unwrap() as f32;
                        if !c.is_finite() { return Err(format!("body '{key}' must be finite")); }
                        Ok(vec![[0.0, c]])
                    }
                    Some(v) => {
                        let arr = v.as_array().ok_or_else(|| format!("body '{key}' must be [[s, val], ...]"))?;
                        let mut out = Vec::with_capacity(arr.len());
                        for (idx, it) in arr.iter().enumerate() {
                            let a = it.as_array().ok_or_else(|| format!("body {key}[{idx}] must be [s, val]"))?;
                            if a.len() < 2 { return Err(format!("body {key}[{idx}] requires [s, val]")); }
                            let s = a[0].as_f64().ok_or_else(|| format!("body {key}[{idx}][0] must be number"))? as f32;
                            let val = a[1].as_f64().ok_or_else(|| format!("body {key}[{idx}][1] must be number"))? as f32;
                            if !s.is_finite() || !val.is_finite() {
                                return Err(format!("body {key}[{idx}] contains non-finite value"));
                            }
                            out.push([s, val]);
                        }
                        Ok(out)
                    }
                }
            };
            let plan = parse_sil("plan", false, None)?;
            let top = parse_sil("top", true, None)?;
            let bottom = parse_sil("bottom", true, Some(0.0))?;
            let powers = if cmd.get("powers").filter(|v| !v.is_null()).is_some() {
                parse_sil("powers", true, Some(2.0))?
            } else {
                let p = finite_f1(cmd.get("power"), 2.0, "power")?;
                vec![[0.0, p]]
            };
            let axis = parse_axis_strict(cmd.get("axis"), 'z', "axis")?;
            let samples = pos_usize_arg(cmd.get("samples"), 24, "samples")?.clamp(3, 128);
            let sides = pos_usize_arg(cmd.get("sides"), 20, "sides")?.clamp(4, 64);
            let smooth = b1(cmd.get("smooth"), true);
            let cap = b1(cmd.get("cap"), true);
            let had_explicit_color = cmd.get("color").filter(|v| !v.is_null()).is_some();
            let color = color_arg_strict(cmd.get("color"), [0.78, 0.78, 0.80], "color")?;
            let flat = b1(cmd.get("flat"), false);
            let mirror_x = b1(cmd.get("mirror_x"), false);
            if mirror_x && axis != 'x' {
                return Err(format!("body mirror_x=true is only valid when axis='x' (axis='{axis}' hulls are already X-symmetric; shift off-center and use mirror_part for left/right pairs)"));
            }

            let mut m = crate::modeling::build_body_hull(
                &plan, &top, &bottom, &powers, axis, samples, sides, smooth, cap, color, flat,
            )?;
            if mirror_x {
                m.mirror_copy('x');
                m.compute_normals();
            }
            let (nv, nt) = (m.positions.len(), m.indices.len());
            state.push_undo(&format!("body:{name}"));
            let mut warnings = Vec::new();
            insert_or_replace_part(state, &name, m, "body", cmd, had_explicit_color, false, &mut warnings)?;
            let mut resp = json!({
                "ok": true, "cmd": "body", "part": name,
                "verts": nv, "tris": nt, "axis": axis.to_string(),
                "samples": samples, "sides": sides, "op_ms": ms(t0)
            });
            if !warnings.is_empty() { resp["warnings"] = json!(warnings); }
            if let Some(p) = state.scene.parts.get(&name) { attach_bbox(&mut resp, &p.mesh); }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "align_part" | "align" | "snap_align" => {
            let target_str = s1(cmd.get("target"), "ground").trim().to_string();
            let target_lc = target_str.to_ascii_lowercase();
            let is_ground = target_lc == "ground" || target_lc == "floor" || target_lc == "y0";
            let is_origin = target_lc == "origin";
            let socket_target = target_str.strip_prefix("socket:").or_else(|| target_str.strip_prefix("SOCKET:")).map(|s| s.trim());

            let mut targets = resolve_target_parts(state, cmd)?;
            if !is_ground && !is_origin && socket_target.is_none() {
                if targets.len() == 1 && targets[0] == target_str {
                    return Err(format!("align_part cannot align '{target_str}' to itself"));
                }
                targets.retain(|t| t != &target_str);
                if targets.is_empty() {
                    return Err(format!("align_part has no source parts left after excluding target '{target_str}'"));
                }
            }
            let mut src_bb = crate::math::Aabb::empty();
            for tn in &targets {
                if let Some(p) = state.scene.parts.get(tn) {
                    let pb = p.mesh.bbox();
                    if pb.is_valid() {
                        src_bb.expand(pb.min);
                        src_bb.expand(pb.max);
                    }
                }
            }
            if !src_bb.is_valid() {
                return Err("align_part source parts contain no geometry".into());
            }
            let parse_anchor = |raw: &str, label: &str| -> Result<(Option<i8>, Option<i8>, Option<i8>, bool), String> {
                let s = raw.trim().to_ascii_lowercase()
                    .replace("min_x", "minx").replace("max_x", "maxx")
                    .replace("min_y", "miny").replace("max_y", "maxy")
                    .replace("min_z", "minz").replace("max_z", "maxz");
                if s.is_empty() {
                    return Err(format!("align_part '{label}' anchor cannot be empty"));
                }
                let mut ax: Option<i8> = None;
                let mut ay: Option<i8> = None;
                let mut az: Option<i8> = None;
                let mut is_center = false;
                // Tokenize while keeping signed axes like "-y+z" or "bottom_front"
                let mut toks: Vec<String> = Vec::new();
                let mut cur = String::new();
                for ch in s.chars() {
                    if ch == '_' || ch == ' ' || ch == ',' {
                        if !cur.is_empty() { toks.push(cur.clone()); cur.clear(); }
                    } else if (ch == '+' || ch == '-') && !cur.is_empty() {
                        toks.push(cur.clone());
                        cur.clear();
                        cur.push(ch);
                    } else {
                        cur.push(ch);
                    }
                }
                if !cur.is_empty() { toks.push(cur); }
                for tok in &toks {
                    match tok.as_str() {
                        "bottom" | "bot" | "min_y" | "miny" | "-y" => ay = Some(-1),
                        "top" | "max_y" | "maxy" | "+y" => ay = Some(1),
                        "left" | "min_x" | "minx" | "-x" => ax = Some(-1),
                        "right" | "max_x" | "maxx" | "+x" => ax = Some(1),
                        "back" | "rear" | "min_z" | "minz" | "-z" => az = Some(-1),
                        "front" | "max_z" | "maxz" | "+z" => az = Some(1),
                        "center" | "mid" | "middle" => is_center = true,
                        other => return Err(format!("unknown {label} anchor '{other}'; valid: bottom, top, left, right, front, back, center, -x/+x/-y/+y/-z/+z")),
                    }
                }
                Ok((ax, ay, az, is_center))
            };

            let my_raw = s1(cmd.get("my").filter(|v| !v.is_null()).or_else(|| cmd.get("anchor")), if is_origin || socket_target.is_some() { "center" } else { "bottom" });
            let (mx, my, mz, m_cen) = parse_anchor(my_raw, "my")?;
            let (tx, ty, tz, t_cen) = if let Some(to_v) = cmd.get("to").filter(|v| !v.is_null()).or_else(|| cmd.get("target_anchor")).and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
                parse_anchor(to_v, "to")?
            } else if is_ground {
                (None, Some(1), None, false)
            } else if is_origin || socket_target.is_some() {
                (None, None, None, true)
            } else {
                // Natural opposite face: bottom->top, left->right, front->back!
                (mx.map(|v| -v), my.map(|v| -v), mz.map(|v| -v), m_cen)
            };

            let dst_bb = if is_ground || is_origin {
                crate::math::Aabb { min: Vec3::ZERO, max: Vec3::ZERO }
            } else if let Some(sname) = socket_target {
                let rig = state.scene.rig.as_ref().ok_or("align_part target 'socket:...' requires an active rig")?;
                let sock = rig.sockets.iter().find(|s| s.name == sname)
                    .ok_or_else(|| format!("socket '{sname}' not found in rig"))?;
                let bone = rig.bones.iter().find(|b| b.name == sock.bone)
                    .ok_or_else(|| format!("socket '{sname}' references missing bone '{}'", sock.bone))?;
                let wp = Vec3::from_arr(bone.head) + Vec3::from_arr(sock.offset);
                crate::math::Aabb { min: wp, max: wp }
            } else {
                let tp = state.scene.parts.get(&target_str)
                    .ok_or_else(|| format!("align_part target '{target_str}' not found"))?;
                let pb = tp.mesh.bbox();
                if !pb.is_valid() {
                    return Err(format!("align_part target '{target_str}' has no geometry"));
                }
                pb
            };

            let match_center = b1(cmd.get("match_center"), false);
            let (mut use_x, mut use_y, mut use_z) = if let Some(ax_s) = cmd.get("axes").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
                let al = ax_s.to_ascii_lowercase();
                if !al.chars().all(|c| matches!(c, 'x' | 'y' | 'z')) {
                    return Err(format!("invalid align_part axes '{ax_s}'; use subset of 'xyz'"));
                }
                (al.contains('x'), al.contains('y'), al.contains('z'))
            } else if is_ground {
                (mx.is_some() || match_center, true, mz.is_some() || match_center)
            } else if is_origin || m_cen || t_cen || match_center {
                (true, true, true)
            } else {
                (mx.is_some() || tx.is_some(), my.is_some() || ty.is_some(), mz.is_some() || tz.is_some())
            };
            if !(use_x || use_y || use_z) {
                use_x = true; use_y = true; use_z = true;
            }

            let pick_coord = |bb: &crate::math::Aabb, axis_idx: usize, side: Option<i8>| -> f32 {
                let (lo, hi) = match axis_idx {
                    0 => (bb.min.x, bb.max.x),
                    1 => (bb.min.y, bb.max.y),
                    _ => (bb.min.z, bb.max.z),
                };
                match side {
                    Some(-1) => lo,
                    Some(1) => hi,
                    _ => (lo + hi) * 0.5,
                }
            };
            let src_pt = Vec3::new(pick_coord(&src_bb, 0, mx), pick_coord(&src_bb, 1, my), pick_coord(&src_bb, 2, mz));
            let dst_pt = Vec3::new(pick_coord(&dst_bb, 0, tx), pick_coord(&dst_bb, 1, ty), pick_coord(&dst_bb, 2, tz));

            let offset_vec = match cmd.get("offset") {
                None | Some(Value::Null) => Vec3::ZERO,
                Some(v) if v.is_number() => {
                    let s = v.as_f64().unwrap() as f32;
                    if !s.is_finite() { return Err("align_part offset must be finite".into()); }
                    let nrm = Vec3::new(tx.unwrap_or(0) as f32, ty.unwrap_or(0) as f32, tz.unwrap_or(0) as f32);
                    if nrm.len_sq() > 1e-6 { nrm.norm() * s } else { Vec3::new(0.0, s, 0.0) }
                }
                Some(v) => Vec3::from_arr(f3_strict(Some(v), [0.0; 3], "offset", false)?),
            };
            let delta = Vec3::new(
                if use_x { dst_pt.x - src_pt.x } else { 0.0 } + offset_vec.x,
                if use_y { dst_pt.y - src_pt.y } else { 0.0 } + offset_vec.y,
                if use_z { dst_pt.z - src_pt.z } else { 0.0 } + offset_vec.z,
            );
            let move_rig = b1(cmd.get("move_rig"), false);
            state.push_undo(&format!("align_part:{}", targets.len()));
            let mut new_bb = crate::math::Aabb::empty();
            for tn in &targets {
                let p = state.scene.parts.get_mut(tn).unwrap();
                for v in &mut p.mesh.positions {
                    *v = *v + delta;
                }
                if let Some(ref mut lat) = p.lattice {
                    lat.bounds.min = lat.bounds.min + delta;
                    lat.bounds.max = lat.bounds.max + delta;
                    for pt in &mut lat.points { *pt = *pt + delta; }
                    for rp in &mut lat.rest_positions { *rp = *rp + delta; }
                }
                for hh in &mut p.handles {
                    hh.pos = hh.pos + delta;
                }
                let pb = p.mesh.bbox();
                if pb.is_valid() {
                    new_bb.expand(pb.min);
                    new_bb.expand(pb.max);
                }
            }
            if move_rig {
                if let Some(ref mut rig) = state.scene.rig {
                    crate::rig::transform_rig(rig, Vec3::ZERO, delta, Vec3::ZERO, Vec3::ONE);
                }
            }
            let resp = json!({
                "ok": true, "cmd": "align_part", "parts": targets, "target": target_str,
                "delta": delta.to_arr(), "new_min": new_bb.min.to_arr(), "new_max": new_bb.max.to_arr(),
                "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "mirror_part" => {
            let src_name = s1(cmd.get("part").or_else(|| cmd.get("from")), "");
            if src_name.is_empty() { return Err("mirror_part requires part".into()); }
            let axis = parse_axis_strict(cmd.get("axis"), 'x', "axis")?;
            let dst_name = {
                let explicit = s1(cmd.get("to").or_else(|| cmd.get("name")), "");
                if !explicit.is_empty() {
                    explicit.to_string()
                } else if axis == 'x' {
                    if let Some(stem) = src_name.strip_suffix("_L") {
                        format!("{stem}_R")
                    } else if let Some(stem) = src_name.strip_suffix("_R") {
                        format!("{stem}_L")
                    } else if let Some(stem) = src_name.strip_suffix("_l") {
                        format!("{stem}_r")
                    } else if let Some(stem) = src_name.strip_suffix("_r") {
                        format!("{stem}_l")
                    } else {
                        format!("{src_name}_mirror")
                    }
                } else {
                    format!("{src_name}_mirror_{axis}")
                }
            };
            if let Some(existing_dst) = state.scene.parts.get(&dst_name) {
                if existing_dst.locked { return Err(format!("destination part '{dst_name}' is locked")); }
                if !b1(cmd.get("overwrite"), true) {
                    return Err(format!("part '{dst_name}' already exists"));
                }
            }
            let src = state.scene.parts.get(src_name).ok_or_else(|| format!("part '{src_name}' not found"))?.clone();
            let mut copy = src;
            copy.name = dst_name.clone();
            copy.locked = false;
            copy.lattice = None;
            copy.handles.clear();
            copy.mesh = copy.mesh.mirrored(axis);
            if cmd.get("color").is_some() {
                copy.mesh.set_color(color_arg_strict(cmd.get("color"), [0.8, 0.8, 0.8], "color")?);
            }
            if let Some(g) = cmd.get("group").and_then(|v| v.as_str()) {
                copy.group = g.to_string();
            }
            // Remap _L <-> _R skin joints & rigid bone binding when mirroring across X!
            let mut remapped_bone: Option<String> = None;
            if axis == 'x' {
                if let Some(ref rig) = state.scene.rig {
                    let remap = crate::rig::build_lr_bone_remap(rig);
                    crate::rig::remap_skin_joints_slice(&mut copy.mesh.skin_joints, 0, &remap);
                    if let Some(src_bone) = rig.part_bindings.get(src_name) {
                        if let Some(swapped) = crate::rig::swap_lr_bone_name(src_bone) {
                            if rig.bones.iter().any(|b| b.name == swapped) {
                                remapped_bone = Some(swapped);
                            } else {
                                remapped_bone = Some(src_bone.clone());
                            }
                        } else {
                            remapped_bone = Some(src_bone.clone());
                        }
                    }
                }
            }
            state.push_undo(&format!("mirror_part:{src_name}->{dst_name}"));
            let (nv, nt) = (copy.mesh.positions.len(), copy.mesh.indices.len());
            let mut resp = json!({ "ok": true, "cmd": "mirror_part", "from": src_name, "to": dst_name, "axis": axis.to_string(), "verts": nv, "tris": nt, "op_ms": ms(t0) });
            attach_bbox(&mut resp, &copy.mesh);
            if let Some(ref mut am) = state.active_module {
                if copy.group.is_empty() { copy.group = am.group.clone(); }
                am.touched_parts.insert(dst_name.clone());
            }
            state.scene.parts.insert(dst_name.clone(), copy);
            if let Some(rig) = &mut state.scene.rig {
                if let Some(bn) = remapped_bone {
                    rig.part_bindings.insert(dst_name.clone(), bn);
                } else if dst_name != src_name {
                    rig.part_bindings.remove(&dst_name);
                }
            }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "duplicate" | "dup" => {
            let src_name = s1(cmd.get("part").or_else(|| cmd.get("from")), "");
            let dst_name = s1(cmd.get("to").or_else(|| cmd.get("name")), "").to_string();
            if src_name.is_empty() || dst_name.is_empty() {
                return Err("duplicate requires part and to/name".into());
            }
            let def_ow = state.active_module.is_some();
            if let Some(existing_dst) = state.scene.parts.get(&dst_name) {
                if existing_dst.locked { return Err(format!("destination part '{dst_name}' is locked")); }
                if !b1(cmd.get("overwrite"), def_ow) {
                    return Err(format!("destination part '{dst_name}' already exists (pass overwrite=true to replace)"));
                }
            }
            let src = state.scene.parts.get(src_name).ok_or_else(|| format!("part '{src_name}' not found"))?.clone();
            let mut copy = src;
            copy.name = dst_name.clone();
            let do_mx = b1(cmd.get("mirror_x"), false);
            if do_mx {
                copy.mesh = copy.mesh.mirrored('x');
                if let Some(ref rig) = state.scene.rig {
                    let remap = crate::rig::build_lr_bone_remap(rig);
                    crate::rig::remap_skin_joints_slice(&mut copy.mesh.skin_joints, 0, &remap);
                }
            }
            if b1(cmd.get("mirror_y"), false) {
                copy.mesh = copy.mesh.mirrored('y');
            }
            if b1(cmd.get("mirror_z"), false) {
                copy.mesh = copy.mesh.mirrored('z');
            }
            let t = Vec3::from_arr(f3_strict(cmd.get("offset").or_else(|| cmd.get("translate")), [0.0, 0.0, 0.0], "offset", false)?);
            let r = parse_rot_deg(cmd)?;
            let s = Vec3::from_arr(f3_strict(cmd.get("scale"), [1.0, 1.0, 1.0], "scale", true)?);
            check_nonzero_scale(s)?;
            copy.mesh.transform(t, r, s);
            copy.handles.clear();
            copy.lattice = None;
            if cmd.get("color").is_some() {
                copy.mesh.set_color(color_arg_strict(cmd.get("color"), [0.8, 0.8, 0.8], "color")?);
            }
            if let Some(g) = cmd.get("group").and_then(|v| v.as_str()) {
                copy.group = g.to_string();
            }
            copy.locked = false;
            state.push_undo(&format!("duplicate:{src_name}->{dst_name}"));
            let mut resp = json!({ "ok": true, "cmd": "duplicate", "from": src_name, "to": dst_name, "op_ms": ms(t0) });
            attach_bbox(&mut resp, &copy.mesh);
            if let Some(ref mut am) = state.active_module {
                if copy.group.is_empty() { copy.group = am.group.clone(); }
                am.touched_parts.insert(dst_name.clone());
            }
            state.scene.parts.insert(dst_name.clone(), copy);
            attach_optional_render(state, cmd, resp, false, true)
        }
        "merge" | "join" => {
            let into = s1(cmd.get("into").or_else(|| cmd.get("part")), "merged").to_string();
            let parts_arr = cmd.get("parts").and_then(|v| v.as_array()).ok_or("merge requires parts array")?;
            let names: Vec<String> = parts_arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect();
            if names.is_empty() { return Err("empty parts list".into()); }
            {
                let mut seen = std::collections::HashSet::new();
                for n in &names {
                    if !seen.insert(n.as_str()) {
                        return Err(format!("duplicate part '{n}' in merge parts list"));
                    }
                    if !state.scene.parts.contains_key(n) {
                        return Err(format!("part '{n}' not found"));
                    }
                }
            }
            let keep = b1(cmd.get("keep"), false);
            let weld_eps = f1(cmd.get("weld"), 0.0);
            let overwrite = b1(cmd.get("overwrite"), state.active_module.is_some());
            if let Some(dst) = state.scene.parts.get(&into) {
                if dst.locked { return Err(format!("destination part '{into}' is locked")); }
                if !names.iter().any(|n| n == &into) && !overwrite {
                    return Err(format!(
                        "destination part '{into}' already exists and is not in 'parts'; include '{into}' in 'parts' to combine with it, or pass overwrite=true to replace it"
                    ));
                }
            }
            for n in &names {
                if let Some(p) = state.scene.parts.get(n) {
                    if p.locked && (!keep || n == &into) {
                        return Err(format!("part '{n}' is locked"));
                    }
                }
            }

            state.push_undo(&format!("merge:{into}"));
            let mut merged = crate::mesh::Mesh::new();
            let mut flat = true;
            for n in &names {
                if let Some(p) = state.scene.parts.get(n) {
                    merged.merge(&p.mesh);
                    flat = p.mesh.flat_shading;
                }
            }
            let mut warnings: Vec<String> = Vec::new();
            if weld_eps > 0.0 {
                merged.weld(weld_eps);
                // Detect non-manifold interior seams when welding closed solids together
                let mut e_cnt: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
                for &[a, b, c] in &merged.indices {
                    for (u, v) in [(a, b), (b, c), (c, a)] {
                        *e_cnt.entry(if u < v { (u, v) } else { (v, u) }).or_insert(0) += 1;
                    }
                }
                let nm = e_cnt.values().filter(|&&c| c > 2).count();
                if nm > 0 {
                    warnings.push(format!("merge(weld={weld_eps}) produced {nm} non-manifold edge(s) (e.g. coplanar touching interior faces); use boolean(op='union') to fuse closed solids cleanly"));
                }
            }
            merged.flat_shading = flat;
            merged.compute_normals();
            // Preserve material & group from existing target part (or first source part) and clean stale rig/approved refs!
            let inherited_mat = state.scene.parts.get(&into)
                .or_else(|| names.first().and_then(|n| state.scene.parts.get(n)))
                .map(|p| p.material.clone())
                .unwrap_or_default();
            let inherited_grp = state.scene.parts.get(&into)
                .or_else(|| names.first().and_then(|n| state.scene.parts.get(n)))
                .map(|p| p.group.clone())
                .unwrap_or_default();
            if !keep {
                for n in &names {
                    if n != &into {
                        state.scene.parts.remove(n);
                        state.scene.approved_parts.remove(n);
                        if let Some(ref mut rig) = state.scene.rig {
                            rig.part_bindings.remove(n);
                            rig.floating_parts.retain(|fp| fp != n);
                        }
                    }
                }
            }
            let (nv, nt) = (merged.positions.len(), merged.indices.len());
            let mut merged_part = Part::new(&into, merged, "merged");
            merged_part.material = inherited_mat;
            merged_part.group = inherited_grp;
            let mut resp = json!({ "ok": true, "cmd": "merge", "part": into, "merged": names, "verts": nv, "tris": nt, "op_ms": ms(t0) });
            attach_bbox(&mut resp, &merged_part.mesh);
            if let Some(ref mut am) = state.active_module {
                if merged_part.group.is_empty() { merged_part.group = am.group.clone(); }
                am.touched_parts.insert(into.clone());
            }
            state.scene.parts.insert(into.clone(), merged_part);
            if !warnings.is_empty() {
                resp["warnings"] = json!(warnings);
            }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "mirror" => {
            let name = s1(cmd.get("part"), "");
            let axis = parse_axis_strict(cmd.get("axis"), 'x', "axis")?;
            {
                let chk = state.scene.parts.get(name).ok_or("part not found")?;
                if chk.locked { return Err(format!("part '{name}' is locked")); }
            }
            let lr_remap = if axis == 'x' {
                state.scene.rig.as_ref().map(crate::rig::build_lr_bone_remap)
            } else {
                None
            };
            state.push_undo(&format!("mirror:{name}"));
            let p = state.scene.parts.get_mut(name).unwrap();
            let old_nv = p.mesh.positions.len();
            p.mesh.mirror_copy(axis);
            if let Some(ref remap) = lr_remap {
                if p.mesh.skin_joints.len() > old_nv {
                    crate::rig::remap_skin_joints_slice(&mut p.mesh.skin_joints, old_nv, remap);
                }
            }
            p.lattice = None;
            p.handles.clear();
            let (nv, nt) = (p.mesh.positions.len(), p.mesh.indices.len());
            let mut resp = json!({ "ok": true, "cmd": "mirror", "part": name, "verts": nv, "tris": nt, "op_ms": ms(t0) });
            attach_bbox(&mut resp, &p.mesh);
            attach_optional_render(state, cmd, resp, false, true)
        }
        "symmetrize" => {
            let name = s1(cmd.get("part"), "");
            let axis = s1(cmd.get("axis"), "x").chars().next().unwrap_or('x');
            {
                let chk = state.scene.parts.get(name).ok_or("part not found")?;
                if chk.locked { return Err(format!("part '{name}' is locked")); }
            }
            let skin_snap = snapshot_part_skin(state, name);
            state.push_undo(&format!("symmetrize:{name}"));
            let pre_tex = state.scene.parts.get(name).and_then(|p| p.material.albedo_tex.clone()).and_then(|k| state.scene.textures.get(&k).cloned());
            let p = state.scene.parts.get_mut(name).unwrap();
            let had_tex = p.material.has_textures();
            if let Some(ref tex) = pre_tex {
                crate::import::bake_tex_into_mesh(&mut p.mesh, tex);
            }
            symmetrize_mesh(&mut p.mesh, axis);
            restore_part_skin(&mut p.mesh, skin_snap);
            let mut warnings: Vec<String> = Vec::new();
            if had_tex && p.mesh.uvs.len() != p.mesh.positions.len() {
                p.material.clear_textures();
                warnings.push("symmetrize rebuilt topology without UVs; baked albedo texture to vertex colors and detached UV maps".into());
            }
            p.lattice = None;
            p.handles.clear();
            let (nv, nt) = (p.mesh.positions.len(), p.mesh.indices.len());
            let mut resp = json!({ "ok": true, "cmd": "symmetrize", "part": name, "verts": nv, "tris": nt, "op_ms": ms(t0) });
            if !warnings.is_empty() { resp["warnings"] = json!(warnings); }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "conform" | "shrinkwrap" | "wrap" => {
            let part_name = s1(cmd.get("part"), "");
            let target_name = s1(cmd.get("target"), "");
            let mode = s1(cmd.get("mode"), "decal");
            let dir = Vec3::from_arr(f3(cmd.get("dir"), [0.0, 0.0, -1.0]));
            let offset = f1(cmd.get("surface_offset").or_else(|| cmd.get("offset")), 0.004);
            let strength = f1(cmd.get("strength"), 1.0);
            let target_mesh = state
                .scene
                .parts
                .get(target_name)
                .ok_or_else(|| format!("target part '{target_name}' not found"))?
                .mesh
                .clone();
            {
                let chk = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
            }
            state.push_undo(&format!("conform:{part_name}->{target_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            let changed = conform_to_target(&mut p.mesh, &target_mesh, mode, dir, offset, strength);
            p.lattice = None;
            let resp = json!({ "ok": true, "cmd": "conform", "part": part_name, "target": target_name, "mode": mode, "changed_verts": changed, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "conform_group" => {
            let target_name = s1(cmd.get("target"), "");
            let parts_arr = cmd.get("parts").and_then(|v| v.as_array()).ok_or("conform_group requires parts array")?;
            let names: Vec<String> = parts_arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect();
            let dir = Vec3::from_arr(f3(cmd.get("dir"), [0.0, 0.0, -1.0])).norm_or(Vec3::new(0.0, 0.0, -1.0));
            let base_offset = f1(cmd.get("surface_offset").or_else(|| cmd.get("offset")), 0.004);
            let layer_step = f1(cmd.get("layer_step"), 0.003);
            let target_mesh = state
                .scene
                .parts
                .get(target_name)
                .ok_or_else(|| format!("target part '{target_name}' not found"))?
                .mesh
                .clone();
            for pn in &names {
                if let Some(p) = state.scene.parts.get(pn) {
                    if p.locked {
                        return Err(format!("part '{pn}' is locked"));
                    }
                }
            }
            state.push_undo(&format!("conform_group->{target_name}"));
            for (idx, pn) in names.iter().enumerate() {
                if let Some(p) = state.scene.parts.get_mut(pn) {
                    conform_to_target(&mut p.mesh, &target_mesh, "decal", dir, base_offset + idx as f32 * layer_step, 1.0);
                    p.lattice = None;
                }
            }
            let resp = json!({ "ok": true, "cmd": "conform_group", "target": target_name, "count": names.len(), "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "group_transform" => {
            let grp = s1(cmd.get("group"), "");
            let names_opt: Option<Vec<String>> = cmd.get("parts").and_then(|v| v.as_array()).map(|a| {
                a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()
            });
            let t = Vec3::from_arr(f3_strict(cmd.get("translate").or_else(|| cmd.get("offset")), [0.0, 0.0, 0.0], "translate", false)?);
            let r = parse_rot_deg(cmd)?;
            let s = Vec3::from_arr(f3_strict(cmd.get("scale"), [1.0, 1.0, 1.0], "scale", true)?);
            check_nonzero_scale(s)?;
            // Compute shared pivot from matching parts (or explicit pivot)
            let mut bb = crate::math::Aabb::empty();
            let mut targets = Vec::new();
            for (k, p) in &state.scene.parts {
                let hit = if let Some(ref nl) = names_opt {
                    nl.iter().any(|pat| pat == k || ((pat.contains('*') || pat.contains('?')) && glob_match(pat, k)))
                } else {
                    !grp.is_empty() && p.group == grp
                };
                if hit {
                    if p.locked { return Err(format!("part '{k}' is locked")); }
                    bb = bb.union(&p.mesh.bbox());
                    targets.push(k.clone());
                }
            }
            if targets.is_empty() { return Err("no parts matched group_transform".into()); }
            let pivot = if let Some(pv) = cmd.get("pivot") {
                Vec3::from_arr(f3_strict(Some(pv), [0.0; 3], "pivot", false)?)
            } else {
                bb.center()
            };
            // Check how many rigged parts are being moved so we auto-transform the skeleton when the full character moves!
            let rigged_parts: Vec<String> = if let Some(ref rig) = state.scene.rig {
                state.scene.parts.iter()
                    .filter(|(n, p)| rig.part_bindings.contains_key(*n) || !p.mesh.skin_joints.is_empty())
                    .map(|(n, _)| n.clone())
                    .collect()
            } else {
                Vec::new()
            };
            let moved_rigged = rigged_parts.iter().filter(|n| targets.contains(n)).count();
            let auto_move_rig = b1(cmd.get("move_rig"), true) && !rigged_parts.is_empty() && moved_rigged == rigged_parts.len();
            let mut warnings: Vec<String> = Vec::new();
            state.push_undo(&format!("group_transform:{grp}"));
            for k in &targets {
                if let Some(p) = state.scene.parts.get_mut(k) {
                    for v in &mut p.mesh.positions {
                        *v = (*v - pivot).mul_comp(s).rotate_euler_deg(r) + pivot + t;
                    }
                    let inv_s = Vec3::new(1.0 / s.x, 1.0 / s.y, 1.0 / s.z);
                    for hh in &mut p.handles {
                        hh.pos = (hh.pos - pivot).mul_comp(s).rotate_euler_deg(r) + pivot + t;
                        hh.normal = hh.normal.mul_comp(inv_s).rotate_euler_deg(r).norm_or(hh.normal);
                    }
                    p.mesh.transform_morphs(r, s);
                    if s.x * s.y * s.z < 0.0 {
                        for tri in &mut p.mesh.indices { tri.swap(1, 2); }
                    }
                    p.mesh.compute_normals();
                    p.lattice = None;
                }
            }
            if auto_move_rig {
                if let Some(ref mut rig) = state.scene.rig {
                    crate::rig::transform_rig(rig, pivot, t, r, s);
                }
            } else if moved_rigged > 0 {
                warnings.push(format!(
                    "moved {moved_rigged}/{} rigged parts without transforming skeleton; call rig_transform or rig_template if bone alignment changed",
                    rigged_parts.len()
                ));
            }
            let resp = json!({
                "ok": true, "cmd": "group_transform", "group": grp, "moved_parts": targets.len(),
                "rig_transformed": auto_move_rig, "warnings": warnings, "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "wrap_band" | "band" => {
            let name = s1(cmd.get("name").or_else(|| cmd.get("part")), "band").to_string();
            if state.scene.parts.get(&name).map(|p| p.locked).unwrap_or(false) {
                return Err(format!("part '{name}' is locked"));
            }
            let target_name = s1(cmd.get("target"), "");
            let target_mesh = state
                .scene
                .parts
                .get(target_name)
                .ok_or_else(|| format!("target part '{target_name}' not found"))?
                .mesh
                .clone();
            let y = f1(cmd.get("y"), target_mesh.bbox().center().y);
            let height = f1(cmd.get("height"), 0.05);
            let thickness = f1(cmd.get("thickness"), 0.02);
            let sides = u1(cmd.get("sides"), 18) as usize;
            let offset = f1(cmd.get("surface_offset").or_else(|| cmd.get("offset")), 0.002);
            let tilt = f1(cmd.get("tilt_x_deg"), 0.0);
            let color = color_arg_strict(cmd.get("color"), [0.42, 0.28, 0.18], "color")?;
            let had_col = cmd.get("color").filter(|v| !v.is_null()).is_some();
            let mut m = make_wrapped_band(&target_mesh, y, height, thickness, sides, offset, tilt, color);
            m.flat_shading = b1(cmd.get("flat"), true);
            let (nv, nt) = (m.positions.len(), m.indices.len());
            let mut warnings: Vec<String> = Vec::new();
            state.push_undo(&format!("wrap_band:{name}"));
            insert_or_replace_part(state, &name, m, "band", cmd, had_col, false, &mut warnings)?;
            let mut resp = json!({ "ok": true, "cmd": "wrap_band", "part": name, "target": target_name, "verts": nv, "tris": nt, "op_ms": ms(t0) });
            if let Some(p) = state.scene.parts.get(&name) { attach_bbox(&mut resp, &p.mesh); }
            if !warnings.is_empty() { resp["warnings"] = json!(warnings); }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "transform" | "move" => {
            let targets = resolve_target_parts(state, cmd)?;
            let t = Vec3::from_arr(f3_strict(cmd.get("translate").or_else(|| cmd.get("delta")).or_else(|| cmd.get("offset")), [0.0, 0.0, 0.0], "translate", false)?);
            let r = parse_rot_deg(cmd)?;
            let s = Vec3::from_arr(f3_strict(cmd.get("scale"), [1.0, 1.0, 1.0], "scale", true)?);
            check_nonzero_scale(s)?;
            let around_center = b1(cmd.get("local"), true);
            let rigged_parts: Vec<String> = if let Some(ref rig) = state.scene.rig {
                state.scene.parts.iter()
                    .filter(|(n, p)| rig.part_bindings.contains_key(*n) || !p.mesh.skin_joints.is_empty())
                    .map(|(n, _)| n.clone())
                    .collect()
            } else { Vec::new() };
            let moved_rigged = rigged_parts.iter().filter(|n| targets.contains(n)).count();
            let move_all_rigged = !rigged_parts.is_empty() && moved_rigged == rigged_parts.len();
            let mut union_bb = crate::math::Aabb::empty();
            for tn in &targets {
                if let Some(p) = state.scene.parts.get(tn) { union_bb = union_bb.union(&p.mesh.bbox()); }
            }
            let shared_c = if union_bb.is_valid() { union_bb.center() } else { Vec3::ZERO };
            let pivot = if around_center && (r.len_sq() > 1e-6 || (s - Vec3::ONE).len_sq() > 1e-6) { shared_c } else { Vec3::ZERO };
            let has_zone_mask = cmd.get("mask_zone").and_then(|v| v.as_str()).map(|s| !s.trim().is_empty()).unwrap_or(false);
            let zone_masks_per_part: Vec<Option<Vec<f32>>> = if has_zone_mask {
                let mut v = Vec::with_capacity(targets.len());
                for tn in &targets {
                    let p = state.scene.parts.get(tn).unwrap();
                    v.push(parse_zone_weights_opt(&p.mesh, cmd)?);
                }
                v
            } else {
                vec![None; targets.len()]
            };
            state.push_undo(&format!("transform:{}", targets.len()));
            let inv_s = Vec3::new(1.0 / s.x, 1.0 / s.y, 1.0 / s.z);
            for (ti, tn) in targets.iter().enumerate() {
                let p = state.scene.parts.get_mut(tn).unwrap();
                if let Some(ref zw) = zone_masks_per_part[ti] {
                    // Masked zone transform: compute pivot over the masked zone itself so scaling/moving waist/hips/bust stays centered!
                    let mut zbb = crate::math::Aabb::empty();
                    for (vi, &vp) in p.mesh.positions.iter().enumerate() {
                        if zw.get(vi).copied().unwrap_or(0.0) > 0.2 { zbb.expand(vp); }
                    }
                    let c = if around_center && zbb.is_valid() { zbb.center() } else if around_center { p.mesh.bbox().center() } else { Vec3::ZERO };
                    for (vi, vp) in p.mesh.positions.iter_mut().enumerate() {
                        let w = zw.get(vi).copied().unwrap_or(0.0);
                        if w <= 1e-5 { continue; }
                        let target_p = (*vp - c).mul_comp(s).rotate_euler_deg(r) + c + t;
                        *vp = vp.lerp(target_p, w);
                    }
                    p.mesh.compute_normals();
                    p.lattice = None;
                    p.handles.clear();
                    continue;
                }
                let c = if targets.len() == 1 { p.mesh.bbox().center() } else { shared_c };
                if around_center && (r.len_sq() > 1e-6 || (s - Vec3::ONE).len_sq() > 1e-6) {
                    for v in &mut p.mesh.positions {
                        *v = (*v - c).mul_comp(s).rotate_euler_deg(r) + c + t;
                    }
                    for hh in &mut p.handles {
                        hh.pos = (hh.pos - c).mul_comp(s).rotate_euler_deg(r) + c + t;
                        hh.normal = hh.normal.mul_comp(inv_s).rotate_euler_deg(r).norm_or(hh.normal);
                    }
                    p.mesh.transform_morphs(r, s);
                    if (s.x * s.y * s.z) < 0.0 {
                        for tri in &mut p.mesh.indices { tri.swap(1, 2); }
                    }
                    p.mesh.compute_normals();
                } else {
                    p.mesh.transform(t, r, s);
                    for hh in &mut p.handles {
                        hh.pos = hh.pos.mul_comp(s).rotate_euler_deg(r) + t;
                        hh.normal = hh.normal.mul_comp(inv_s).rotate_euler_deg(r).norm_or(hh.normal);
                    }
                }
                p.lattice = None;
            }
            let mut rig_moved = false;
            let mut warnings: Vec<String> = Vec::new();
            if !has_zone_mask && move_all_rigged && b1(cmd.get("move_rig"), true) {
                if let Some(ref mut rig) = state.scene.rig {
                    crate::rig::transform_rig(rig, pivot, t, r, s);
                    rig_moved = true;
                }
            } else if !has_zone_mask && moved_rigged > 0 {
                warnings.push(format!("transformed {moved_rigged}/{} rigged part(s) without moving skeleton; call rig_transform if bone alignment changed", rigged_parts.len()));
            }
            let mut resp = json!({
                "ok": true, "cmd": "transform", "part": targets.first().cloned().unwrap_or_default(),
                "parts": targets, "affected": targets.len(), "rig_transformed": rig_moved, "warnings": warnings, "op_ms": ms(t0)
            });
            if targets.len() == 1 {
                if let Some(p) = state.scene.parts.get(&targets[0]) { attach_bbox(&mut resp, &p.mesh); }
            }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "delete" | "remove" => {
            let targets = resolve_target_parts(state, cmd)?;
            state.push_undo(&format!("delete:{}", targets.len()));
            for name in &targets {
                state.scene.parts.remove(name);
                state.scene.approved_parts.remove(name);
                if let Some(ref mut rig) = state.scene.rig {
                    rig.part_bindings.remove(name);
                    rig.floating_parts.retain(|n| n != name);
                }
            }
            let resp = json!({
                "ok": true, "cmd": "delete", "part": targets.first().cloned().unwrap_or_default(),
                "parts": targets, "removed_count": targets.len(), "removed": true, "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "rename" => {
            let from = s1(cmd.get("part").or_else(|| cmd.get("from")), "");
            let to = s1(cmd.get("to"), "").to_string();
            if to.trim().is_empty() { return Err("rename requires non-empty 'to'".into()); }
            if !b1(cmd.get("overwrite"), state.active_module.is_some()) && state.scene.parts.contains_key(&to) && to != from {
                return Err(format!("part '{to}' already exists (pass overwrite=true)"));
            }
            let Some(chk) = state.scene.parts.get(from) else { return Err(format!("part '{from}' not found")); };
            if chk.locked { return Err(format!("part '{from}' is locked")); }
            if to != from {
                if let Some(dst_chk) = state.scene.parts.get(&to) {
                    if dst_chk.locked { return Err(format!("destination part '{to}' is locked")); }
                }
            }
            state.push_undo(&format!("rename:{from}->{to}"));
            let mut p = state.scene.parts.remove(from).unwrap();
            p.name = to.clone();
            if let Some(ref mut am) = state.active_module {
                am.touched_parts.insert(to.clone());
            }
            state.scene.parts.insert(to.clone(), p);
            if let Some(iou) = state.scene.approved_parts.remove(from) {
                state.scene.approved_parts.insert(to.clone(), iou);
            }
            if let Some(ref mut rig) = state.scene.rig {
                if let Some(bn) = rig.part_bindings.remove(from) {
                    rig.part_bindings.insert(to.clone(), bn);
                }
                for fp in &mut rig.floating_parts {
                    if fp == from { *fp = to.clone(); }
                }
            }
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "rename", "from": from, "to": to, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "measure_gap" | "contact" => {
            let part_name = s1(cmd.get("part"), "");
            let target_name = s1(cmd.get("target"), "");
            let pm = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
            let tm = state.scene.parts.get(target_name).ok_or_else(|| format!("target '{target_name}' not found"))?;
            if pm.mesh.positions.is_empty() { return Err("part has no vertices".into()); }
            if tm.mesh.is_empty() { return Err("target has no triangles".into()); }
            // Check whether target mesh is watertight/closed so we use exact volumetric SDF for closed solids
            // and oriented closest-point distance for open 1-sided sheets (e.g. flat terrain grids).
            let tm_closed = {
                let mut e_cnt: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::with_capacity(tm.mesh.indices.len() * 2);
                for &[a, b, c] in &tm.mesh.indices {
                    for (u, v) in [(a, b), (b, c), (c, a)] {
                        let k = if u < v { (u, v) } else { (v, u) };
                        *e_cnt.entry(k).or_insert(0) += 1;
                    }
                }
                !e_cnt.is_empty() && e_cnt.values().all(|&c| c >= 2)
            };
            let bvh = crate::modeling::MeshBvh::build(&tm.mesh);
            // Sample vertices PLUS subdivided edge interior points & triangle centroids so long edges
            // passing straight through a thin slab (with zero vertices inside) are detected accurately!
            let mut sample_pts: Vec<Vec3> = pm.mesh.positions.clone();
            let pm_bb = pm.mesh.bbox();
            let tm_bb = tm.mesh.bbox();
            let bb_overlap = pm_bb.max.x >= tm_bb.min.x - 0.01 && pm_bb.min.x <= tm_bb.max.x + 0.01
                && pm_bb.max.y >= tm_bb.min.y - 0.01 && pm_bb.min.y <= tm_bb.max.y + 0.01
                && pm_bb.max.z >= tm_bb.min.z - 0.01 && pm_bb.min.z <= tm_bb.max.z + 0.01;
            if bb_overlap && pm.mesh.indices.len() <= 20_000 {
                let mut seen_edges: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::with_capacity(pm.mesh.indices.len() * 2);
                let step_target = (tm_bb.size().x.min(tm_bb.size().y).min(tm_bb.size().z) * 0.45).clamp(0.01, 0.06);
                for &[a, b, c] in &pm.mesh.indices {
                    let pa = pm.mesh.positions[a as usize];
                    let pb = pm.mesh.positions[b as usize];
                    let pc = pm.mesh.positions[c as usize];
                    sample_pts.push((pa + pb + pc) * (1.0 / 3.0));
                    for (u, v, pu, pv) in [(a, b, pa, pb), (b, c, pb, pc), (c, a, pc, pa)] {
                        let k = if u < v { (u, v) } else { (v, u) };
                        if seen_edges.insert(k) {
                            let elen = pu.dist(pv);
                            let segs = ((elen / step_target).ceil() as usize).clamp(2, 16);
                            for s in 1..segs {
                                let t = s as f32 / segs as f32;
                                sample_pts.push(pu.lerp(pv, t));
                            }
                        }
                    }
                }
            }
            let mut gaps = Vec::with_capacity(sample_pts.len());
            let mut pen = 0usize;
            let mut best_d = f32::MAX;
            let mut best_pq = (Vec3::ZERO, Vec3::ZERO);
            for &v in &sample_pts {
                let (d_sq, cp, cn, _) = bvh.closest(v).ok_or("closest point query failed")?;
                let signed = if tm_closed {
                    bvh.signed_distance(v).0
                } else {
                    (v - cp).dot(cn)
                };
                let ad = d_sq.sqrt();
                if ad < best_d { best_d = ad; best_pq = (v, cp); }
                if signed < -0.001 { pen += 1; }
                gaps.push(signed);
            }
            gaps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = gaps.len();
            let p10 = gaps[(n / 10).min(n - 1)];
            let pen_ratio = pen as f32 / n as f32;
            let status = if gaps[0] < -0.025 || pen_ratio > 0.25 {
                "deep_clip"
            } else if gaps[0] < -0.008 || pen_ratio > 0.08 {
                "clipping"
            } else if gaps[0] > 0.004 {
                "floating_gap"
            } else {
                "flush"
            };
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "measure_gap", "part": part_name, "target": target_name,
                    "min_gap_m": round3(gaps[0]), "p10_gap_m": round3(p10), "max_gap_m": round3(gaps[n - 1]),
                    "penetrating_ratio": round3(pen_ratio),
                    "closest_pair": [[round3(best_pq.0.x), round3(best_pq.0.y), round3(best_pq.0.z)],
                                     [round3(best_pq.1.x), round3(best_pq.1.y), round3(best_pq.1.z)]],
                    "status": status, "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "visible" => {
            let targets = resolve_target_parts(state, cmd)?;
            let v = b1(cmd.get("visible"), true);
            for tn in &targets {
                if let Some(p) = state.scene.parts.get_mut(tn) { p.visible = v; }
            }
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "visible", "part": targets.first().cloned().unwrap_or_default(), "parts": targets, "affected": targets.len(), "visible": v, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "group_visible" | "solo_group" => {
            let grp = s1(cmd.get("group"), "");
            let solo = action == "solo_group" || b1(cmd.get("solo"), false);
            let vis = b1(cmd.get("visible"), true);
            let mut affected = 0usize;
            for p in state.scene.parts.values_mut() {
                if p.locked { continue; }
                if solo {
                    p.visible = p.group == grp;
                    affected += 1;
                } else if p.group == grp {
                    p.visible = vis;
                    affected += 1;
                }
            }
            let mut warnings: Vec<String> = Vec::new();
            if affected == 0 {
                warnings.push(format!("{action}: no unlocked parts matched group '{grp}'"));
            }
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": action, "group": grp, "affected": affected, "warnings": warnings, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "shade" => {
            let targets = resolve_target_parts(state, cmd)?;
            let norm_target_opt = match cmd.get("normal_target") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => {
                    let t = s.trim().to_ascii_lowercase();
                    if !matches!(t.as_str(), "" | "auto" | "none" | "ellipsoid" | "sphere") {
                        return Err(format!("unknown normal_target '{t}'; valid: auto, none, ellipsoid, sphere"));
                    }
                    Some(t)
                }
                Some(_) => return Err("shade 'normal_target' must be a string ('auto'|'none'|'ellipsoid'|'sphere')".into()),
            };
            let norm_blend_opt = if let Some(v) = cmd.get("normal_blend").filter(|v| !v.is_null()) {
                let f = v.as_f64().ok_or("shade 'normal_blend' must be a number in [0, 1]")? as f32;
                if !f.is_finite() { return Err("shade 'normal_blend' must be finite".into()); }
                Some(f.clamp(0.0, 1.0))
            } else {
                None
            };
            let mode_str_opt = cmd.get("mode").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty());
            let flat = if let Some(b) = cmd.get("flat").and_then(|v| v.as_bool()) {
                b
            } else if let Some(sm) = cmd.get("smooth").and_then(|v| v.as_bool()) {
                !sm
            } else if let Some(ms_s) = mode_str_opt {
                !ms_s.eq_ignore_ascii_case("smooth")
            } else if matches!(norm_target_opt.as_deref(), Some("ellipsoid" | "sphere")) || norm_blend_opt.is_some() {
                false
            } else {
                true
            };
            state.push_undo(&format!("shade:{}", targets.len()));
            for tn in &targets {
                let p = state.scene.parts.get_mut(tn).unwrap();
                p.mesh.flat_shading = flat;
                if let Some(ref nt) = norm_target_opt {
                    if nt.is_empty() || nt == "auto" || nt == "none" {
                        p.mesh.normal_target.clear();
                        p.mesh.normal_blend = 0.0;
                    } else {
                        p.mesh.normal_target = nt.clone();
                        p.mesh.normal_blend = norm_blend_opt.unwrap_or(0.75);
                    }
                } else if let Some(nb) = norm_blend_opt {
                    p.mesh.normal_blend = nb;
                }
                p.mesh.compute_normals();
            }
            let first_name = targets.first().cloned().unwrap_or_default();
            let (out_nt, out_nb) = if let Some(p) = state.scene.parts.get(&first_name) {
                (p.mesh.normal_target.clone(), p.mesh.normal_blend)
            } else {
                (String::new(), norm_blend_opt.unwrap_or(0.0))
            };
            let resp = json!({
                "ok": true, "cmd": "shade", "part": first_name, "parts": targets, "affected": targets.len(),
                "flat": flat, "mode": if flat { "flat" } else { "smooth" },
                "normal_target": if out_nt.is_empty() { "auto" } else { out_nt.as_str() },
                "normal_blend": (out_nb * 1000.0).round() / 1000.0,
                "op_ms": ms(t0),
            });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "recolor" => {
            if cmd.get("color").is_none() { return Err("recolor requires 'color'".into()); }
            let col = color_arg_strict(cmd.get("color"), [0.8, 0.8, 0.8], "color")?;
            let targets = resolve_target_parts(state, cmd)?;
            state.push_undo(&format!("recolor:{}", targets.len()));
            for tn in &targets {
                state.scene.parts.get_mut(tn).unwrap().mesh.set_color(col);
            }
            let resp = json!({ "ok": true, "cmd": "recolor", "part": targets.first().cloned().unwrap_or_default(), "parts": targets, "affected": targets.len(), "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "subdivide" => {
            let targets = resolve_target_parts(state, cmd)?;
            let req_levels = pos_usize_arg(cmd.get("levels"), 1, "levels")?;
            let levels = req_levels.min(4) as u32;
            let mut warnings: Vec<String> = Vec::new();
            if req_levels > 4 {
                warnings.push(format!("subdivide levels clamped from {req_levels} to {levels} (limit 1..4)"));
            }
            let smooth = b1(cmd.get("smooth"), true);
            let crease_deg = cmd.get("crease_angle_deg").or_else(|| cmd.get("crease_deg")).and_then(|v| v.as_f64()).map(|v| v as f32);
            const MAX_OP_TRIS: usize = 600_000;
            let mult = 4usize.saturating_pow(levels);
            for tn in &targets {
                let chk = state.scene.parts.get(tn).unwrap();
                let est = chk.mesh.indices.len().saturating_mul(mult);
                if est > MAX_OP_TRIS {
                    return Err(format!(
                        "subdivide(levels={levels}) on '{tn}' ({} tris) would produce ~{est} triangles (safety limit {MAX_OP_TRIS}); reduce levels or decimate first",
                        chk.mesh.indices.len()
                    ));
                }
            }
            state.push_undo(&format!("subdivide:{}", targets.len()));
            let mut total_verts = 0usize;
            let mut total_tris = 0usize;
            for tn in &targets {
                let pre_tex = state.scene.parts.get(tn).and_then(|p| p.material.albedo_tex.clone()).and_then(|k| state.scene.textures.get(&k).cloned());
                let p = state.scene.parts.get_mut(tn).unwrap();
                let had_tex = p.material.has_textures();
                if had_tex && p.mesh.uvs.len() == p.mesh.positions.len() {
                    if let Some(ref tex) = pre_tex {
                        crate::import::bake_tex_into_mesh(&mut p.mesh, tex);
                    }
                }
                if let Some(cd) = crease_deg {
                    crate::modeling::subdivide_creased(&mut p.mesh, levels, smooth, cd);
                } else {
                    p.mesh.subdivide(levels, smooth);
                }
                if had_tex && p.mesh.uvs.len() != p.mesh.positions.len() {
                    p.material.clear_textures();
                    warnings.push(format!("subdivide on '{tn}' rebuilt topology without UVs; baked albedo texture to vertex colors and detached UV maps"));
                }
                p.lattice = None;
                p.handles.clear();
                total_verts += p.mesh.positions.len();
                total_tris += p.mesh.indices.len();
            }
            let resp = json!({ "ok": true, "cmd": "subdivide", "part": targets.first().cloned().unwrap_or_default(), "parts": targets, "levels": levels, "verts": total_verts, "tris": total_tris, "crease_angle_deg": crease_deg, "warnings": warnings, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "decimate" => {
            let targets = resolve_target_parts(state, cmd)?;
            let ratio_opt = if let Some(rv) = cmd.get("ratio").filter(|v| !v.is_null()) {
                let r = finite_f1(Some(rv), 0.5, "ratio")?;
                if r <= 0.01 || r > 1.0 {
                    return Err(format!("decimate 'ratio' must be in (0.01, 1.0] (got {r})"));
                }
                Some(r)
            } else {
                None
            };
            let target_explicit = pos_usize_arg(cmd.get("target_tris"), 200, "target_tris")?;
            let snaps: Vec<Option<SkinSnap>> = targets.iter().map(|tn| snapshot_part_skin(state, tn)).collect();
            state.push_undo(&format!("decimate:{}", targets.len()));
            let mut before_total = 0usize;
            let mut after_total = 0usize;
            let mut all_uvs_preserved = true;
            let mut warnings: Vec<String> = Vec::new();
            for (tn, skin_snap) in targets.iter().zip(snaps.into_iter()) {
                let p = state.scene.parts.get_mut(tn).unwrap();
                let had_uvs = p.mesh.uvs.len() == p.mesh.positions.len() && !p.mesh.uvs.is_empty();
                let had_tex = p.material.has_textures();
                let had_morphs = !p.mesh.morph_targets.is_empty();
                let part_before = p.mesh.indices.len();
                before_total += part_before;
                let part_target = if let Some(r) = ratio_opt {
                    ((part_before as f32 * r).round() as usize).max(4).min(part_before)
                } else {
                    target_explicit
                };
                if !had_uvs {
                    let (welded, w_rem) = crate::modeling::weld_positions_for_topology(&p.mesh);
                    if w_rem > 0 { p.mesh = welded; }
                }
                p.mesh.decimate_qem(part_target);
                if p.mesh.skin_weights.len() != p.mesh.positions.len() {
                    restore_part_skin(&mut p.mesh, skin_snap);
                }
                p.lattice = None;
                p.handles.clear();
                after_total += p.mesh.indices.len();
                if !(p.mesh.uvs.len() == p.mesh.positions.len() && had_uvs) { all_uvs_preserved = false; }
                if had_tex && p.mesh.uvs.len() != p.mesh.positions.len() {
                    p.material.clear_textures();
                    warnings.push(format!("decimate on '{tn}' rebuilt topology without UVs; detached UV maps"));
                } else if had_morphs {
                    warnings.push(format!("decimate on '{tn}' changed mesh topology and cleared morph targets; re-run morph_save if needed"));
                }
            }
            let mut resp = json!({ "ok": true, "cmd": "decimate", "part": targets.first().cloned().unwrap_or_default(), "parts": targets, "before_tris": before_total, "after_tris": after_total, "uvs_preserved": all_uvs_preserved, "op_ms": ms(t0) });
            if !warnings.is_empty() { resp["warnings"] = json!(warnings); }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "make_lods" | "lods" => {
            let targets: Vec<String> = if cmd.get("part").is_some() || cmd.get("parts").is_some() || cmd.get("group").is_some() {
                resolve_target_parts_readonly(state, cmd)?
            } else {
                state.scene.parts.iter()
                    .filter(|(_, p)| p.visible && !p.mesh.is_empty())
                    .map(|(n, _)| n.clone())
                    .collect()
            };
            if targets.is_empty() {
                return Err("make_lods found no visible geometry to process".into());
            }
            let mut ratios: Vec<f32> = if let Some(arr) = cmd.get("ratios").or_else(|| cmd.get("levels")).and_then(|v| v.as_array()) {
                let mut v = Vec::new();
                for item in arr {
                    let r = item.as_f64().ok_or("make_lods 'ratios' elements must be numbers in (0.01..=1.0]")? as f32;
                    if !r.is_finite() || r <= 0.01 || r > 1.0 {
                        return Err(format!("make_lods ratio {r} out of valid range (0.01..=1.0]"));
                    }
                    v.push(r);
                }
                if v.is_empty() { vec![1.0, 0.5, 0.2] } else { v }
            } else {
                vec![1.0, 0.5, 0.2]
            };
            let out_dir_s = s1(cmd.get("out_dir").or_else(|| cmd.get("dir")), "");
            let want_export = b1(cmd.get("export_glb"), !out_dir_s.is_empty()) && !out_dir_s.is_empty();
            let prepended_lod0 = want_export && ratios[0] < 0.999;
            if prepended_lod0 {
                ratios.insert(0, 1.0);
            }
            let keep_in_scene = b1(cmd.get("keep_in_scene").or_else(|| cmd.get("keep")), !want_export);
            let default_prefix = if targets.len() == 1 { targets[0].clone() } else { sanitize(&state.scene.name) };
            let prefix = sanitize(s1(cmd.get("prefix"), &default_prefix));
            if prefix.is_empty() {
                return Err("make_lods 'prefix' cannot be empty".into());
            }
            let mut tex_caps: Vec<Option<u32>> = if let Some(arr) = cmd.get("tex_max_sizes").or_else(|| cmd.get("max_tex_sizes")).and_then(|v| v.as_array()) {
                let mut out = Vec::with_capacity(arr.len() + 1);
                for v in arr {
                    if v.is_null() {
                        out.push(None);
                    } else if let Some(f) = v.as_f64() {
                        if !f.is_finite() || f < 0.0 {
                            return Err(format!("make_lods 'tex_max_sizes' entry must be a non-negative number (got {f})"));
                        }
                        let n = f.round() as u32;
                        out.push(if n == 0 { None } else { Some(n.clamp(16, 4096)) });
                    } else {
                        return Err("make_lods 'tex_max_sizes' entries must be numbers or null".into());
                    }
                }
                if prepended_lod0 && out.len() == ratios.len() - 1 {
                    out.insert(0, None);
                }
                out
            } else {
                ratios.iter().enumerate().map(|(i, &r)| {
                    if i == 0 && r >= 0.999 { None } else if r >= 0.45 { Some(512) } else { Some(256) }
                }).collect()
            };
            while tex_caps.len() < ratios.len() {
                tex_caps.push(tex_caps.last().copied().flatten());
            }
            let resolved_dir = if want_export {
                let d = resolve_write_path(state, out_dir_s, true)?;
                std::fs::create_dir_all(&d).map_err(|e| format!("failed to create out_dir: {e}"))?;
                Some(d)
            } else {
                None
            };

            // Flush any edited 2D PBR canvases before snapshotting LOD meshes & textures!
            sync_dirty_applied_textures(state);
            // Pre-check that keep_in_scene won't overwrite any locked existing *_lod{li} part!
            if keep_in_scene {
                for (li, &ratio) in ratios.iter().enumerate() {
                    if li > 0 || ratio < 0.999 {
                        for pn in &targets {
                            let new_name = format!("{pn}_lod{li}");
                            if state.scene.parts.get(&new_name).map(|p| p.locked).unwrap_or(false) {
                                return Err(format!("cannot overwrite locked LOD part '{new_name}'"));
                            }
                        }
                    }
                }
            }

            // Build isolated base scene containing only target parts + shared rig/animations/textures
            let mut base_scene = state.scene.clone();
            let target_set: std::collections::HashSet<&str> = targets.iter().map(|s| s.as_str()).collect();
            base_scene.parts.retain(|k, _| target_set.contains(k.as_str()));
            for p in base_scene.parts.values_mut() {
                p.visible = true;
            }
            let orig_tris = base_scene.total_tris().max(1);

            let mut staged_inserts: Vec<(String, crate::scene::Part)> = Vec::new();
            let mut lod_reports: Vec<Value> = Vec::with_capacity(ratios.len());
            for (li, &ratio) in ratios.iter().enumerate() {
                let mut lod_scene = base_scene.clone();
                if ratio < 0.999 {
                    for (pn, p) in lod_scene.parts.iter_mut() {
                        let t0_part = p.mesh.indices.len();
                        if t0_part <= 8 { continue; }
                        let tgt = ((t0_part as f32 * ratio).round() as usize).max(4).min(t0_part);
                        let has_uvs = p.mesh.uvs.len() == p.mesh.positions.len() && !p.mesh.uvs.is_empty();
                        let skin_snap = snapshot_part_skin(state, pn);
                        if !has_uvs {
                            let (welded, w_rem) = crate::modeling::weld_positions_for_topology(&p.mesh);
                            if w_rem > 0 { p.mesh = welded; }
                        }
                        p.mesh.decimate_qem(tgt);
                        if p.mesh.skin_weights.len() != p.mesh.positions.len() {
                            restore_part_skin(&mut p.mesh, skin_snap);
                        }
                    }
                }
                let lod_tris = lod_scene.total_tris();
                let lod_verts = lod_scene.total_verts();
                let max_tex_dim = tex_caps.get(li).copied().flatten();
                let mut entry = json!({
                    "level": li,
                    "ratio": (ratio * 1000.0).round() / 1000.0,
                    "tris": lod_tris,
                    "verts": lod_verts,
                    "reduction_pct": ((1.0 - lod_tris as f64 / orig_tris as f64) * 1000.0).round() / 10.0,
                    "max_tex_dim": max_tex_dim,
                });
                if let Some(ref dir) = resolved_dir {
                    let glb_path = dir.join(format!("{prefix}_LOD{li}.glb"));
                    let bytes = crate::io::export_glb_ex(&glb_path, &lod_scene, max_tex_dim)?;
                    entry["path"] = json!(glb_path.display().to_string());
                    entry["glb_bytes"] = json!(bytes);
                }
                if keep_in_scene && (li > 0 || ratio < 0.999) {
                    let grp = format!("lod{li}");
                    let mut created_names = Vec::new();
                    for (pn, mut part) in lod_scene.parts {
                        let new_name = format!("{pn}_lod{li}");
                        part.name = new_name.clone();
                        part.group = grp.clone();
                        part.visible = false; // Keep LOD copies hidden by default so main viewport stays clean!
                        part.locked = false;
                        part.handles.clear();
                        part.lattice = None;
                        part.sdf = None;
                        created_names.push(new_name.clone());
                        staged_inserts.push((new_name, part));
                    }
                    entry["group"] = json!(grp);
                    entry["parts"] = json!(created_names);
                }
                lod_reports.push(entry);
            }
            if !staged_inserts.is_empty() {
                state.push_undo(&format!("make_lods:{prefix}"));
                for (new_name, mut part) in staged_inserts {
                    track_active_module_part(state, &mut part);
                    state.scene.parts.insert(new_name, part);
                }
            }
            let resp = json!({
                "ok": true,
                "cmd": "make_lods",
                "prefix": prefix,
                "base_tris": orig_tris,
                "lods": lod_reports,
                "op_ms": ms(t0),
            });
            attach_optional_render(state, cmd, resp, false, false)
        }
        "bake_ao" => {
            let targets = resolve_target_parts(state, cmd)?;
            let strength = f1(cmd.get("strength"), 0.03);
            let radius = f1(cmd.get("radius"), 0.0);
            state.push_undo(&format!("bake_ao:{}", targets.len()));
            for tn in &targets {
                if let Some(p) = state.scene.parts.get_mut(tn) {
                    bake_vertex_ao(&mut p.mesh, strength, radius);
                }
            }
            let resp = json!({ "ok": true, "cmd": "bake_ao", "part": targets.first().cloned().unwrap_or_default(), "parts": targets, "affected": targets.len(), "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }

        // ==================== DIRECT ORGANIC SCULPT BRUSHES & TEXTURED PAINTING ====================
        "paint_fill" | "paint_faces" | "paint_region" | "sculpt" | "grab" | "inflate" | "deflate" | "smooth" | "flatten" | "pinch" | "crease" | "stroke" | "noise" | "paint" | "deform" => {
            let brush = if action == "sculpt" {
                s1(cmd.get("brush").or_else(|| cmd.get("op")), "grab")
            } else {
                action
            }
            .to_ascii_lowercase();
            let part_name = s1(cmd.get("part"), "");
            let mask = parse_mask(cmd);
            let falloff = Falloff::from_str(s1(cmd.get("falloff"), "smooth"));
            let pos = Vec3::from_arr(f3(cmd.get("pos").or_else(|| cmd.get("center")), [0.0, 0.0, 0.0]));
            let radius = f1(cmd.get("radius"), 0.25);

            // Multi-part fill helper: allow `part: "all"` or `parts: [...]` on paint_fill!
            if matches!(brush.as_str(), "paint_fill" | "paint_faces" | "paint_region")
                || (brush == "paint" && (cmd.get("jitter").is_some() || cmd.get("faces").is_some() || cmd.get("color2").is_some() || b1(cmd.get("per_face"), false)))
            {
                let mut faces_vec: Option<Vec<usize>> = None;
                if let Some(arr) = cmd.get("faces").and_then(|v| v.as_array()) {
                    let mut fv = Vec::new();
                    for item in arr {
                        if let Some(n) = item.as_u64() {
                            fv.push(n as usize);
                        } else if let Some(rs) = item.as_str() {
                            if let Some((a, b)) = rs.split_once("..") {
                                if let (Ok(ia), Ok(ib)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                                    for k in ia..=ib { fv.push(k); }
                                }
                            }
                        }
                    }
                    faces_vec = Some(fv);
                }
                let pp = PaintParams {
                    color: color_arg_strict(cmd.get("color"), [0.30, 0.56, 0.84], "color")?,
                    color2: if let Some(v) = cmd.get("color2").filter(|v| !v.is_null()) {
                        Some(color_arg_strict(Some(v), [0.20, 0.40, 0.68], "color2")?)
                    } else {
                        None
                    },
                    mix_mode: s1(cmd.get("mix_mode").or_else(|| cmd.get("mix")), "random").to_string(),
                    jitter: f1(cmd.get("jitter"), 0.0),
                    hue_jitter: f1(cmd.get("hue_jitter"), 0.0),
                    sat_jitter: f1(cmd.get("sat_jitter"), 0.0),
                    noise_freq: f1(cmd.get("noise_freq").or_else(|| cmd.get("freq")), 6.0),
                    seed: u1(cmd.get("seed"), 42) as u32,
                    strength: f1(cmd.get("strength"), 1.0),
                    faces: faces_vec,
                    sphere: if cmd.get("pos").or_else(|| cmd.get("center")).is_some() && cmd.get("radius").is_some() {
                        Some((pos, radius))
                    } else {
                        None
                    },
                    box_range: if cmd.get("box_min").is_some() && cmd.get("box_max").is_some() {
                        Some((f3(cmd.get("box_min"), [-10.0; 3]), f3(cmd.get("box_max"), [10.0; 3])))
                    } else {
                        None
                    },
                    normal_dir: cmd.get("normal_dir").map(|nd| {
                        (
                            Vec3::from_arr(f3(Some(nd), [0.0, 1.0, 0.0])),
                            f1(cmd.get("min_dot"), 0.2),
                            f1(cmd.get("max_dot"), 0.8),
                        )
                    }),
                };
                let targets = resolve_target_parts(state, cmd)?;
                let has_zm = cmd.get("mask_zone").and_then(|v| v.as_str()).map(|s| !s.trim().is_empty()).unwrap_or(false);
                let zms: Vec<Option<Vec<f32>>> = if has_zm {
                    let mut v = Vec::with_capacity(targets.len());
                    for pn in &targets {
                        let pt = state.scene.parts.get(pn).unwrap();
                        v.push(parse_zone_weights_opt(&pt.mesh, cmd)?);
                    }
                    v
                } else {
                    vec![None; targets.len()]
                };
                state.push_undo(&format!("paint:{}", targets.len()));
                let mut total_changed = 0usize;
                let mut low_poly_checker_warns: Vec<String> = Vec::new();
                let is_checker = pp.mix_mode.eq_ignore_ascii_case("checker");
                for (ti, pn) in targets.iter().enumerate() {
                    if let Some(pt) = state.scene.parts.get_mut(pn) {
                        if is_checker && pt.mesh.indices.len() <= 48 {
                            low_poly_checker_warns.push(format!("mix_mode='checker' colors per triangle; part '{pn}' has only {} faces (run subdivide first for square checkerboard tiles)", pt.mesh.indices.len()));
                        }
                        let mut pm = mask.clone();
                        pm.vert_weights = zms[ti].clone();
                        total_changed += paint_faces_textured(&mut pt.mesh, &pp, &pm);
                    }
                }
                let mut resp = json!({ "ok": true, "cmd": "paint", "part": targets.first().cloned().unwrap_or_default(), "parts": targets, "changed_faces": total_changed, "jitter": pp.jitter, "op_ms": ms(t0) });
                if !low_poly_checker_warns.is_empty() {
                    resp["warnings"] = json!(low_poly_checker_warns);
                }
                return attach_optional_render(state, cmd, resp, false, true);
            }

            let mask_zw = {
                let chk = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
                parse_zone_weights_opt(&chk.mesh, cmd)?
            };
            let mut mask = mask;
            mask.vert_weights = mask_zw;
            // Validate brush & parameters strictly BEFORE push_undo so failed calls NEVER wipe redo_stack!
            let validated_delta = if matches!(brush.as_str(), "grab" | "pull" | "push") {
                Some(Vec3::from_arr(f3_strict(cmd.get("delta"), [0.0, 0.0, 0.0], "delta", false)?))
            } else {
                None
            };
            let validated_paint_col = if brush.as_str() == "paint" {
                Some(color_arg_strict(cmd.get("color"), [0.9, 0.4, 0.3], "color")?)
            } else {
                None
            };
            let validated_deform_axis = if matches!(brush.as_str(), "deform" | "bend" | "twist" | "taper" | "squash" | "shear") {
                Some(parse_axis_strict(cmd.get("axis"), 'y', "axis")?)
            } else {
                None
            };
            if !matches!(
                brush.as_str(),
                "grab" | "pull" | "push" | "inflate" | "puff" | "deflate" | "carve" | "smooth" | "flatten"
                | "pinch" | "crease" | "stroke" | "noise" | "paint" | "deform" | "bend" | "twist" | "taper" | "squash" | "shear"
            ) {
                return Err(format!("unknown sculpt brush: {brush}"));
            }
            state.push_undo(&format!("sculpt:{brush}:{part_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            let changed = match brush.as_str() {
                "grab" | "pull" | "push" => {
                    let delta = validated_delta.unwrap();
                    brush_grab(&mut p.mesh, pos, radius, delta, falloff, &mask)
                }
                "inflate" | "puff" => {
                    let amt = f1(cmd.get("amount").or_else(|| cmd.get("strength")), 0.03);
                    brush_inflate(&mut p.mesh, pos, radius, amt, falloff, &mask)
                }
                "deflate" | "carve" => {
                    let amt = f1(cmd.get("amount").or_else(|| cmd.get("strength")), 0.03).abs();
                    brush_inflate(&mut p.mesh, pos, radius, -amt, falloff, &mask)
                }
                "smooth" => {
                    let no_region = cmd.get("pos").is_none() && cmd.get("center").is_none() && cmd.get("radius").is_none();
                    let r = if cmd.get("global").and_then(|v| v.as_bool()).unwrap_or(no_region) { -1.0 } else { radius };
                    let lam = f1(cmd.get("lambda").or_else(|| cmd.get("strength")).or_else(|| cmd.get("amount")), 0.45);
                    brush_smooth(
                        &mut p.mesh,
                        pos,
                        r,
                        u1(cmd.get("iters"), 3) as u32,
                        lam,
                        b1(cmd.get("taubin"), false),
                        falloff,
                        &mask,
                    )
                }
                "flatten" => {
                    let cn = cmd.get("normal").map(|n| Vec3::from_arr(f3(Some(n), [0.0, 1.0, 0.0])));
                    let st = f1(cmd.get("strength").or_else(|| cmd.get("amount")), 0.8);
                    brush_flatten(&mut p.mesh, pos, radius, st, cn, falloff, &mask)
                }
                "pinch" => {
                    let st = f1(cmd.get("strength").or_else(|| cmd.get("amount")), 0.5);
                    brush_pinch(&mut p.mesh, pos, radius, st, falloff, &mask)
                }
                "crease" | "stroke" => {
                    let mut pts = Vec::new();
                    if let Some(arr) = cmd.get("points").and_then(|v| v.as_array()) {
                        for item in arr {
                            pts.push(Vec3::from_arr(f3(Some(item), [0.0, 0.0, 0.0])));
                        }
                    } else if cmd.get("from").is_some() && cmd.get("to").is_some() {
                        pts.push(Vec3::from_arr(f3(cmd.get("from"), [0.0, 0.0, 0.0])));
                        pts.push(Vec3::from_arr(f3(cmd.get("to"), [0.0, 0.0, 0.0])));
                    } else if cmd.get("pos").or_else(|| cmd.get("center")).is_some() {
                        pts.push(pos);
                    }
                    let depth = f1(cmd.get("depth").or_else(|| cmd.get("amount")).or_else(|| cmd.get("strength")), 0.03);
                    brush_crease_stroke(&mut p.mesh, &pts, radius, depth, f1(cmd.get("pinch"), 0.4), &mask)
                }
                "noise" => {
                    let center = cmd.get("pos").or_else(|| cmd.get("center")).map(|v| Vec3::from_arr(f3(Some(v), [0.0, 0.0, 0.0])));
                    let amp = f1(cmd.get("amp").or_else(|| cmd.get("amount")).or_else(|| cmd.get("strength")), 0.02);
                    brush_noise(
                        &mut p.mesh,
                        center,
                        radius,
                        amp,
                        f1(cmd.get("freq"), 6.0),
                        u1(cmd.get("seed"), 17) as u32,
                        u1(cmd.get("octaves"), 2) as u32,
                        falloff,
                        &mask,
                    )
                }
                "paint" => {
                    let col = validated_paint_col.unwrap();
                    if let Some(dir) = cmd.get("normal_dir") {
                        paint_normal(
                            &mut p.mesh,
                            Vec3::from_arr(f3(Some(dir), [0.0, 1.0, 0.0])),
                            f1(cmd.get("min_dot"), 0.2),
                            f1(cmd.get("max_dot"), 0.8),
                            col,
                            f1(cmd.get("strength").or_else(|| cmd.get("amount")), 0.85),
                        )
                    } else {
                        paint_sphere(&mut p.mesh, pos, radius, col, f1(cmd.get("strength").or_else(|| cmd.get("amount")), 1.0), falloff, &mask)
                    }
                }
                "deform" | "bend" | "twist" | "taper" | "squash" | "shear" => {
                    let kind = s1(cmd.get("kind").or_else(|| cmd.get("modifier")), &brush);
                    let axis = validated_deform_axis.unwrap();
                    let pivot = cmd.get("pivot").map(|v| Vec3::from_arr(f3(Some(v), [0.0, 0.0, 0.0])));
                    let is_angular = matches!(kind.to_ascii_lowercase().as_str(), "bend" | "twist");
                    let amt = if is_angular {
                        f1(cmd.get("angle_deg").or_else(|| cmd.get("amount")).or_else(|| cmd.get("strength")), 0.2)
                    } else {
                        f1(cmd.get("amount").or_else(|| cmd.get("strength")), 0.2)
                    };
                    deform_modifier(&mut p.mesh, kind, axis, amt, pivot, &mask)
                }
                _ => return Err(format!("unknown sculpt brush: {brush}")),
            };
            p.lattice = None;
            let mut warnings: Vec<String> = Vec::new();
            if matches!(brush.as_str(), "deform" | "taper" | "squash" | "shear") {
                let kind_chk = s1(cmd.get("kind").or_else(|| cmd.get("modifier")), &brush).to_ascii_lowercase();
                if !matches!(kind_chk.as_str(), "bend" | "twist") && cmd.get("angle_deg").is_some() {
                    warnings.push(format!("angle_deg is ignored by non-angular deformer '{kind_chk}'; use amount/strength"));
                }
            }
            if changed == 0 {
                warnings.push(format!("sculpt '{brush}' affected 0 vertices on '{part_name}' (check pos, radius, points, or mask)"));
            }
            let resp = json!({ "ok": true, "cmd": "sculpt", "brush": brush, "part": part_name, "changed_verts": changed, "warnings": warnings, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }

        // ==================== FFD LATTICE CAGE (PUSH/PULL NUMBERED BOXES!) ====================
        "lattice_init" => {
            let name = s1(cmd.get("part"), "");
            let nx = u1(cmd.get("nx"), 3) as usize;
            let ny = u1(cmd.get("ny"), 3) as usize;
            let nz = u1(cmd.get("nz"), 3) as usize;
            let pad = f1(cmd.get("pad"), 0.03);
            {
                let chk = state.scene.parts.get(name).ok_or("part not found")?;
                if chk.locked { return Err(format!("part '{name}' is locked")); }
            }
            let p = state.scene.parts.get_mut(name).unwrap();
            let lat = LatticeCage::from_mesh(&p.mesh, nx, ny, nz, pad);
            let actual_dims = lat.dims;
            let nodes: Vec<_> = lat.points.iter().enumerate().map(|(id, pt)| {
                let (i, j, k) = lat.ijk(id);
                json!({ "id": id, "label": format!("L{id}"), "ijk": [i, j, k], "pos": [round3(pt.x), round3(pt.y), round3(pt.z)] })
            }).collect();
            p.lattice = Some(lat);
            let resp = json!({ "ok": true, "cmd": "lattice_init", "part": name, "dims": actual_dims, "nodes": nodes, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "lattice_move" => {
            let name = s1(cmd.get("part"), "");
            let sym_x = b1(cmd.get("sym_x"), false);
            let (max_nodes, dims) = {
                let chk = state.scene.parts.get(name).ok_or("part not found")?;
                let lat = chk.lattice.as_ref().ok_or("part has no lattice; call lattice_init first")?;
                if chk.locked { return Err(format!("part '{name}' is locked")); }
                (lat.points.len(), lat.dims)
            };
            let resolve_node_id = |m: &Value| -> Result<usize, String> {
                if let Some(id_v) = m.get("id") {
                    let parsed_i = id_v.as_i64().or_else(|| {
                        let s = id_v.as_str()?.trim();
                        let stripped = s.strip_prefix('L').or_else(|| s.strip_prefix('l')).unwrap_or(s);
                        stripped.parse::<i64>().ok()
                    });
                    let Some(id_i) = parsed_i else {
                        return Err(format!("lattice_move invalid id {id_v}: expected integer or 'L0'..'L{}'", max_nodes.saturating_sub(1)));
                    };
                    if id_i < 0 || (id_i as usize) >= max_nodes {
                        return Err(format!("lattice_move id {id_i} out of range (valid: 0..{})", max_nodes.saturating_sub(1)));
                    }
                    return Ok(id_i as usize);
                }
                if let Some(ijk_v) = m.get("ijk") {
                    let Some(ijk) = ijk_v.as_array() else {
                        return Err(format!("lattice_move invalid ijk {ijk_v}: expected [i,j,k]"));
                    };
                    if ijk.len() != 3 {
                        return Err(format!("lattice_move invalid ijk: expected 3 indices [i,j,k], got {}", ijk.len()));
                    }
                    let ix = ijk[0].as_i64().ok_or("lattice_move ijk[0] must be integer")?;
                    let iy = ijk[1].as_i64().ok_or("lattice_move ijk[1] must be integer")?;
                    let iz = ijk[2].as_i64().ok_or("lattice_move ijk[2] must be integer")?;
                    if ix < 0 || iy < 0 || iz < 0 || (ix as usize) >= dims[0] || (iy as usize) >= dims[1] || (iz as usize) >= dims[2] {
                        return Err(format!("lattice_move ijk [{ix},{iy},{iz}] out of bounds ({}x{}x{})", dims[0], dims[1], dims[2]));
                    }
                    return Ok((iz as usize) * dims[1] * dims[0] + (iy as usize) * dims[0] + (ix as usize));
                }
                Err("lattice_move requires 'id' or 'ijk'".into())
            };
            // Validate ALL requested moves before pushing undo or mutating!
            let mut resolved_moves: Vec<(usize, Vec3, bool)> = Vec::new();
            if let Some(moves) = cmd.get("moves").and_then(|v| v.as_array()) {
                for m in moves {
                    let id = resolve_node_id(m)?;
                    let delta = Vec3::from_arr(f3_strict(m.get("delta"), [0.0, 0.0, 0.0], "delta", false)?);
                    resolved_moves.push((id, delta, b1(m.get("sym_x"), sym_x)));
                }
            } else {
                let id = resolve_node_id(cmd)?;
                let delta = Vec3::from_arr(f3_strict(cmd.get("delta"), [0.0, 0.0, 0.0], "delta", false)?);
                resolved_moves.push((id, delta, sym_x));
            }
            state.push_undo(&format!("lattice_move:{name}"));
            let p = state.scene.parts.get_mut(name).unwrap();
            let lat = p.lattice.as_mut().unwrap();
            let mut moved = 0usize;
            for (id, delta, sx) in resolved_moves {
                moved += lat.move_node(id, delta, sx);
            }
            lat.apply(&mut p.mesh);
            let resp = json!({ "ok": true, "cmd": "lattice_move", "part": name, "moved_nodes": moved, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "lattice_bake" | "lattice_clear" => {
            let name = s1(cmd.get("part"), "");
            {
                let chk = state.scene.parts.get(name).ok_or("part not found")?;
                if chk.locked { return Err(format!("part '{name}' is locked")); }
            }
            let p = state.scene.parts.get_mut(name).unwrap();
            p.lattice = None;
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": action, "part": name, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }

        // ==================== NUMBERED SURFACE HANDLES (#0..#N) ====================
        "handles_init" | "handles_list" => {
            let name = s1(cmd.get("part"), "");
            let count = u1(cmd.get("count"), 16) as usize;
            if action == "handles_init" {
                let chk = state.scene.parts.get(name).ok_or("part not found")?;
                if chk.locked { return Err(format!("part '{name}' is locked")); }
            }
            let p = state.scene.parts.get_mut(name).ok_or("part not found")?;
            if action == "handles_init" || p.handles.is_empty() {
                p.refresh_handles(count);
            }
            let list: Vec<_> = p.handles.iter().map(|h| {
                let wp = p.mesh.positions.get(h.vertex as usize).copied().unwrap_or(h.pos);
                json!({
                    "id": h.id,
                    "label": format!("#{}", h.id),
                    "region": h.label,
                    "pos": [round3(wp.x), round3(wp.y), round3(wp.z)],
                    "normal": [round3(h.normal.x), round3(h.normal.y), round3(h.normal.z)],
                })
            }).collect();
            let resp = json!({ "ok": true, "cmd": action, "part": name, "handles": list, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "handle_move" => {
            let name = s1(cmd.get("part"), "");
            let id = u1(cmd.get("id"), 0) as usize;
            let radius = f1(cmd.get("radius"), 0.16);
            let along = f1(cmd.get("along_normal"), 0.0);
            let falloff = Falloff::from_str(s1(cmd.get("falloff"), "smooth"));
            let mask = parse_mask(cmd);
            {
                let chk = state.scene.parts.get(name).ok_or("part not found")?;
                if !chk.handles.iter().any(|h| h.id == id) { return Err("handle id not found".into()); }
                if chk.locked { return Err(format!("part '{name}' is locked")); }
            }
            state.push_undo(&format!("handle_move:{name}:#{id}"));
            let p = state.scene.parts.get_mut(name).unwrap();
            let h = p.handles.iter().find(|h| h.id == id).cloned().unwrap();
            let pos = p.mesh.positions.get(h.vertex as usize).copied().unwrap_or(h.pos);
            let delta = if along.abs() > 1e-6 {
                h.normal * along
            } else {
                Vec3::from_arr(f3(cmd.get("delta"), [0.0, 0.0, 0.0]))
            };
            let changed = brush_grab(&mut p.mesh, pos, radius, delta, falloff, &mask);
            // Update stored handle positions
            for hh in &mut p.handles {
                if let Some(&np) = p.mesh.positions.get(hh.vertex as usize) {
                    hh.pos = np;
                }
                if let Some(&nn) = p.mesh.normals.get(hh.vertex as usize) {
                    hh.normal = nn;
                }
            }
            let resp = json!({ "ok": true, "cmd": "handle_move", "part": name, "handle": id, "changed_verts": changed, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }

        // ==================== REFERENCE VISION HELPERS (ZERO PYTHON NEEDED!) ====================
        "move_verts" | "nudge_verts" => {
            let name = s1(cmd.get("part"), "");
            let ids: Vec<usize> = cmd.get("ids").and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                .unwrap_or_default();
            let delta = Vec3::from_arr(f3_strict(cmd.get("delta"), [0.0, 0.0, 0.0], "delta", false)?);
            let sym_x = b1(cmd.get("sym_x"), false);
            {
                let chk = state.scene.parts.get(name).ok_or("part not found")?;
                if chk.locked {
                    return Err(format!("part '{name}' is locked"));
                }
                let nv = chk.mesh.positions.len();
                if let Some(&bad) = ids.iter().find(|&&id| id >= nv) {
                    return Err(format!("move_verts vertex id {bad} out of range (part '{name}' has {nv} vertices: 0..{})", nv.saturating_sub(1)));
                }
            }
            state.push_undo(&format!("move_verts:{name}"));
            let p = state.scene.parts.get_mut(name).ok_or("part not found")?;
            let bb = p.mesh.bbox();
            let diag = (bb.max - bb.min).len().max(0.01);
            let tol2 = (diag * 0.025).clamp(0.002, 0.04).powi(2);
            let orig = p.mesh.positions.clone();
            let mut moved_set = std::collections::HashSet::<usize>::new();
            for id in ids {
                if id >= orig.len() { continue; }
                if moved_set.insert(id) {
                    p.mesh.positions[id] += delta;
                }
                if sym_x && orig[id].x.abs() > 1e-4 {
                    let mirror_target = orig[id].mirror_axis('x');
                    if let Some((mi, _)) = orig.iter().enumerate()
                        .filter(|&(j, _)| j != id)
                        .map(|(j, &q)| (j, q.dist_sq(mirror_target)))
                        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .filter(|&(_, d2)| d2 < tol2)
                    {
                        if moved_set.insert(mi) {
                            p.mesh.positions[mi] += delta.mirror_axis('x');
                        }
                    }
                }
            }
            let moved = moved_set.len();
            p.mesh.compute_normals();
            p.lattice = None;
            p.handles.clear();
            let resp = json!({ "ok": true, "cmd": "move_verts", "part": name, "moved_verts": moved, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        // ==================== v5 VISION-GUIDED MATHEMATICAL SCULPTING ====================
        "ref_calibrate" | "calibrate" => {
            if state.ref_image.is_none() {
                return Err("no reference image loaded".into());
            }
            if b1(cmd.get("reset"), false) {
                state.scene.ref_calib_crop = None;
                state.scene.ref_center_x = None;
                state.scene.ref_unit_height = 0.0;
                state.scene.ref_world_height = 2.0;
            }
            let h = f1(cmd.get("height").or_else(|| cmd.get("world_height")), state.scene.ref_world_height).max(0.001);
            state.scene.ref_world_height = h;
            if let Some(arr) = cmd.get("crop").and_then(|v| v.as_array()) {
                if arr.len() >= 4 {
                    state.scene.ref_calib_crop = Some([
                        arr[0].as_f64().unwrap_or(0.0) as f32,
                        arr[1].as_f64().unwrap_or(0.0) as f32,
                        arr[2].as_f64().unwrap_or(1.0) as f32,
                        arr[3].as_f64().unwrap_or(1.0) as f32,
                    ]);
                }
            }
            if let Some(cx) = cmd.get("center_x").and_then(|v| v.as_f64()) {
                state.scene.ref_center_x = Some(cx as f32);
            }
            let img = state.ref_image.as_ref().ok_or("no reference image loaded")?;
            let cal = RefCalibration::from_scene(img, &state.scene);
            if let Some(uh) = cmd.get("unit_height").and_then(|v| v.as_f64()) {
                state.scene.ref_unit_height = uh.max(0.0) as f32;
            } else if let Some(uy) = cmd.get("unit_y").and_then(|v| v.as_array()) {
                if uy.len() >= 2 {
                    let (_, wy0) = cal.norm_to_world(img, 0.5, uy[0].as_f64().unwrap_or(0.0) as f32);
                    let (_, wy1) = cal.norm_to_world(img, 0.5, uy[1].as_f64().unwrap_or(0.0) as f32);
                    state.scene.ref_unit_height = (wy1 - wy0).abs();
                }
            }
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "ref_calibrate", "world_height": round3(h),
                    "x_min": round3(cal.x_min_world), "x_max": round3(cal.x_max_world),
                    "y_bot": round3(cal.y_bot_world), "y_top": round3(cal.y_top_world),
                    "scale_m_per_px": (cal.scale_m_per_px() * 100000.0).round() / 100000.0,
                    "unit_height": if state.scene.ref_unit_height > 0.01 { json!(round3(state.scene.ref_unit_height)) } else { Value::Null },
                    "center_x": state.scene.ref_center_x,
                    "crop": state.scene.ref_calib_crop,
                    "fg_px": cal.fg_px, "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "ref_point" | "world_point" | "point" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded")?;
            let cal = RefCalibration::from_scene(img, &state.scene);
            let x = cmd.get("x").and_then(|v| v.as_f64()).ok_or("ref_point requires numeric x")? as f32;
            let y = cmd.get("y").and_then(|v| v.as_f64()).ok_or("ref_point requires numeric y")? as f32;
            let (wx, wy) = cal.norm_to_world(img, x, y);
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "ref_point", "world_xy": [round3(wx), round3(wy)], "x": round3(wx), "y": round3(wy), "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "ref_ruler" | "ruler" | "caliper" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded")?;
            let cal = RefCalibration::from_scene(img, &state.scene);
            let mut spans: Vec<([f32; 2], [f32; 2], String)> = Vec::new();
            if let Some(arr) = cmd.get("spans").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(sp) = item.as_array() {
                        if let (Some(a), Some(b)) = (sp.first().and_then(|v| v.as_array()), sp.get(1).and_then(|v| v.as_array())) {
                            if a.len() >= 2 && b.len() >= 2 {
                                let p0 = [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32];
                                let p1 = [b[0].as_f64().unwrap_or(0.0) as f32, b[1].as_f64().unwrap_or(0.0) as f32];
                                let lbl = sp.get(2).and_then(|v| v.as_str()).unwrap_or("").to_string();
                                spans.push((p0, p1, lbl));
                            }
                        } else if sp.len() >= 4 {
                            let p0 = [sp[0].as_f64().unwrap_or(0.0) as f32, sp[1].as_f64().unwrap_or(0.0) as f32];
                            let p1 = [sp[2].as_f64().unwrap_or(0.0) as f32, sp[3].as_f64().unwrap_or(0.0) as f32];
                            let lbl = sp.get(4).and_then(|v| v.as_str()).unwrap_or("").to_string();
                            spans.push((p0, p1, lbl));
                        }
                    } else if let Some(obj) = item.as_object() {
                        if let (Some(a), Some(b)) = (obj.get("p0").and_then(|v| v.as_array()), obj.get("p1").and_then(|v| v.as_array())) {
                            if a.len() >= 2 && b.len() >= 2 {
                                let p0 = [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32];
                                let p1 = [b[0].as_f64().unwrap_or(0.0) as f32, b[1].as_f64().unwrap_or(0.0) as f32];
                                let lbl = obj.get("label").and_then(|v| v.as_str()).unwrap_or("").to_string();
                                spans.push((p0, p1, lbl));
                            }
                        }
                    }
                }
            } else if let (Some(a), Some(b)) = (cmd.get("p0").and_then(|v| v.as_array()), cmd.get("p1").and_then(|v| v.as_array())) {
                if a.len() >= 2 && b.len() >= 2 {
                    spans.push((
                        [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32],
                        [b[0].as_f64().unwrap_or(0.0) as f32, b[1].as_f64().unwrap_or(0.0) as f32],
                        s1(cmd.get("label"), "").to_string(),
                    ));
                }
            }
            if spans.is_empty() {
                return Err("ref_ruler requires p0:[x0,y0], p1:[x1,y1] OR spans:[[x0,y0,x1,y1,label],...]".into());
            }
            let crop = cmd.get("crop").and_then(|v| v.as_array()).and_then(|a| {
                if a.len() < 4 { None } else {
                    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32, a[3].as_f64()? as f32])
                }
            });
            let out_path = cmd.get("out").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
            let (w, h, dim_warn) = clamp_dims_preserve_aspect(u1(cmd.get("width"), 640) as u32, u1(cmd.get("height"), 760) as u32, 240, 1600, 1600);
            let unit_h = f1(cmd.get("unit_height"), state.scene.ref_unit_height);
            let bg = s1(cmd.get("bg"), "photo");
            let (png_opt, mut meta) = ref_ruler_render(img, &cal, unit_h, &spans, crop, w, h, out_path.is_some() || b1(cmd.get("render"), false), bg)?;
            if let (Some(p), Some(png)) = (out_path, &png_opt) {
                let resolved = resolve_write_path(state, p, false)?;
                std::fs::write(&resolved, png).map_err(|e| e.to_string())?;
                meta["saved_image"] = json!(resolved.display().to_string());
            }
            if let Some(wm) = dim_warn { meta["warnings"] = json!([wm]); }
            meta["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: meta, png_bytes: png_opt })
        }
        "ref_solve_camera" | "solve_camera" => {
            if b1(cmd.get("reset"), false) {
                state.scene.ref_camera = None;
                return Ok(ExecResult { json: json!({ "ok": true, "cmd": "ref_solve_camera", "reset": true, "op_ms": ms(t0) }), png_bytes: None });
            }
            let img = state.ref_image.as_ref().ok_or("no reference image loaded; call ref_set first")?.clone();
            let aspect = img.width.max(1) as f32 / img.height.max(1) as f32;
            let bounds = state.scene.bbox(None);
            let center = bounds.center();
            let radius = (bounds.size().len() * 0.5).max(0.5);
            let default_dist = radius * 3.2;
            let existing = state.scene.ref_camera.clone();
            let init_fov = cmd.get("fov_deg").or_else(|| cmd.get("fov")).and_then(|v| v.as_f64()).map(|v| v as f32)
                .or_else(|| existing.as_ref().map(|c| c.fov_deg)).unwrap_or(32.0);
            let fix_fov = b1(cmd.get("fix_fov"), cmd.get("fov_deg").or_else(|| cmd.get("fov")).is_some());
            let ortho = b1(cmd.get("ortho"), existing.as_ref().map(|c| c.ortho).unwrap_or(false));
            let mut init_cam = crate::scene::RefCamera {
                yaw_deg: cmd.get("yaw").and_then(|v| v.as_f64()).map(|v| v as f32)
                    .or_else(|| existing.as_ref().map(|c| c.yaw_deg)).unwrap_or(0.0),
                pitch_deg: cmd.get("pitch").and_then(|v| v.as_f64()).map(|v| v as f32)
                    .or_else(|| existing.as_ref().map(|c| c.pitch_deg)).unwrap_or(8.0),
                fov_deg: init_fov,
                dist: cmd.get("dist").and_then(|v| v.as_f64()).map(|v| v as f32)
                    .or_else(|| existing.as_ref().map(|c| c.dist)).unwrap_or(default_dist),
                target: cmd.get("target").map(|v| f3(Some(v), center.to_arr()))
                    .or_else(|| existing.as_ref().map(|c| c.target)).unwrap_or(center.to_arr()),
                ortho,
                aspect,
                ortho_half_h: cmd.get("ortho_half_h").and_then(|v| v.as_f64()).map(|v| v as f32)
                    .or_else(|| existing.as_ref().map(|c| c.ortho_half_h)).unwrap_or((bounds.size().y * 0.62).max(0.5)),
            };

            // Optional ground ellipse pitch hint: [cx, cy, rx, ry] -> pitch = asin(ry/rx)
            let mut ellipse_pitch: Option<f32> = None;
            if let Some(el) = cmd.get("ground_ellipse").and_then(|v| v.as_array()) {
                if el.len() >= 4 {
                    let rx = el[2].as_f64().unwrap_or(1.0).abs() as f32;
                    let ry = el[3].as_f64().unwrap_or(0.0).abs() as f32;
                    if rx > 1e-4 {
                        let p = (ry / rx).clamp(0.0, 0.99).asin().to_degrees();
                        ellipse_pitch = Some(p);
                        init_cam.pitch_deg = p;
                    }
                }
            } else if let Some(ratio) = cmd.get("ellipse_ratio").and_then(|v| v.as_f64()) {
                let p = (ratio.abs() as f32).clamp(0.0, 0.99).asin().to_degrees();
                ellipse_pitch = Some(p);
                init_cam.pitch_deg = p;
            }

            // Collect 2D↔3D point correspondences if provided
            let norm_uv = |u: f32, v: f32| -> [f32; 2] {
                let nu = if u > 1.0001 { u / img.width.max(1) as f32 } else { u };
                let nv = if v > 1.0001 { v / img.height.max(1) as f32 } else { v };
                [nu, nv]
            };
            let mut pairs: Vec<([f32; 2], Vec3)> = Vec::new();
            if let Some(arr) = cmd.get("pairs").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(a) = item.as_array() {
                        if a.len() >= 5 {
                            let uv = norm_uv(a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32);
                            let pt = Vec3::new(a[2].as_f64().unwrap_or(0.0) as f32, a[3].as_f64().unwrap_or(0.0) as f32, a[4].as_f64().unwrap_or(0.0) as f32);
                            pairs.push((uv, pt));
                        }
                    }
                }
            }
            let mut unresolved_parts: Vec<String> = Vec::new();
            if let Some(arr) = cmd.get("part_pairs").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(a) = item.as_array() {
                        if a.len() >= 3 {
                            if let Some(pname) = a[2].as_str() {
                                if let Some(part) = state.scene.parts.get(pname) {
                                    let uv = norm_uv(a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32);
                                    pairs.push((uv, part.mesh.bbox().center()));
                                } else {
                                    unresolved_parts.push(pname.to_string());
                                }
                            }
                        }
                    }
                }
            }

            let apply = b1(cmd.get("apply"), true);
            let want_sil = b1(cmd.get("fit_silhouette"), false) || b1(cmd.get("auto"), false);
            let has_manual_pose = cmd.get("yaw").is_some()
                || cmd.get("pitch").is_some()
                || cmd.get("dist").is_some()
                || cmd.get("target").is_some();
            let manual_only = pairs.is_empty() && !want_sil
                && (ellipse_pitch.is_some()
                    || (has_manual_pose && b1(cmd.get("manual"), true)));

            let (solved, method, extra) = if pairs.len() >= 3 {
                // Seed target & dist from the 3D pair centroid/span unless explicitly provided
                if cmd.get("target").is_none() {
                    let mut c3 = Vec3::ZERO;
                    for &(_, pt) in &pairs { c3 += pt; }
                    c3 = c3 * (1.0 / pairs.len() as f32);
                    init_cam.target = c3.to_arr();
                    let mut max_r = 0.25f32;
                    for &(_, pt) in &pairs { max_r = max_r.max((pt - c3).len()); }
                    if cmd.get("dist").is_none() {
                        init_cam.dist = (max_r * 3.5).max(1.2);
                    }
                }
                if cmd.get("yaw").is_none() { init_cam.yaw_deg = 0.0; }
                if cmd.get("pitch").is_none() && ellipse_pitch.is_none() { init_cam.pitch_deg = 5.0; }
                let (cam, err_norm, per_pt) = crate::ref_vision::solve_camera_from_pairs(&pairs, aspect, init_cam, fix_fov, ortho);
                let err_px = err_norm * img.height as f32;
                let per_px: Vec<f32> = per_pt.into_iter().map(|e| e * img.height as f32).collect();
                (cam, "pairs_pnp", json!({ "pair_count": pairs.len(), "reproj_err_norm": err_norm, "reproj_err_px": err_px, "per_point_err_px": per_px }))
            } else if manual_only || state.scene.parts.is_empty() {
                (init_cam, if ellipse_pitch.is_some() { "ellipse_hint" } else { "manual" }, json!({ "ellipse_pitch_deg": ellipse_pitch }))
            } else {
                let custom_mask = cmd.get("mask").or_else(|| cmd.get("ref_mask")).and_then(|v| v.as_str()).filter(|s| !s.is_empty())
                    .and_then(|mp| resolve_read_path(state, mp).ok().and_then(|p| load_image_rgba(&p).ok()));
                let shadow_reject = b1(cmd.get("shadow_reject"), true);
                let ex_groups: Vec<String> = cmd.get("exclude_groups").and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
                let ex_parts: Vec<String> = cmd.get("exclude_parts").and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
                let filter_parts: Option<Vec<String>> = if let Some(pa) = cmd.get("parts").and_then(|v| v.as_array()) {
                    Some(pa.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                } else if !ex_groups.is_empty() || !ex_parts.is_empty() {
                    Some(state.scene.parts.iter()
                        .filter(|(n, p)| p.visible && !ex_parts.iter().any(|e| e == *n) && !ex_groups.iter().any(|g| g == &p.group))
                        .map(|(n, _)| n.clone()).collect())
                } else {
                    None
                };
                let (cam, iou) = crate::render::solve_camera_by_silhouette(
                    &state.scene,
                    &img,
                    custom_mask.as_ref(),
                    shadow_reject,
                    init_cam,
                    fix_fov,
                    filter_parts.as_deref(),
                );
                (cam, "silhouette_fit", json!({ "silhouette_iou": iou, "ellipse_pitch_deg": ellipse_pitch }))
            };

            if apply {
                state.scene.ref_camera = Some(solved.clone());
            }
            let mut resp = json!({
                "ok": true,
                "cmd": "ref_solve_camera",
                "method": method,
                "applied": apply,
                "yaw": solved.yaw_deg,
                "pitch": solved.pitch_deg,
                "fov_deg": solved.fov_deg,
                "dist": solved.dist,
                "target": solved.target,
                "ortho": solved.ortho,
                "aspect": solved.aspect,
                "op_ms": ms(t0),
            });
            if let Some(m) = extra.as_object() {
                for (k, v) in m { resp[k] = v.clone(); }
            }
            if !unresolved_parts.is_empty() {
                resp["unresolved_parts"] = json!(unresolved_parts);
                resp["warnings"] = json!([format!("part_pairs skipped {} unresolved part(s): {:?}", unresolved_parts.len(), unresolved_parts)]);
            }
            Ok(ExecResult { json: resp, png_bytes: None })
        }
        "ref_unproject" | "unproject" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded; call ref_set first")?;
            let cal = RefCalibration::from_scene(img, &state.scene);
            let cam_opt = state.scene.ref_camera.clone();
            let norm_uv = |u: f32, v: f32| -> (f32, f32) {
                let nu = if u > 1.0001 { u / img.width.max(1) as f32 } else { u };
                let nv = if v > 1.0001 { v / img.height.max(1) as f32 } else { v };
                (nu, nv)
            };

            let target_part = cmd.get("part").or_else(|| cmd.get("target")).and_then(|v| v.as_str()).filter(|s| !s.is_empty());
            let bvh_opt = target_part.map(|tp| {
                let only = if tp == "all" || tp == "scene" || tp == "*" { None } else { Some(tp) };
                crate::raytrace::SceneBvh::build(&state.scene, only, None)
            });
            let depth_opt = cmd.get("depth").and_then(|v| v.as_f64()).map(|v| v as f32);
            let plane_x = cmd.get("plane_x").and_then(|v| v.as_f64()).map(|v| v as f32);
            let plane_y = cmd.get("plane_y").and_then(|v| v.as_f64()).map(|v| v as f32);
            let plane_z = cmd.get("plane_z").or_else(|| cmd.get("z")).and_then(|v| v.as_f64()).map(|v| v as f32);

            let solve_one = |u_in: f32, v_in: f32| -> Result<Value, String> {
                let (u, v) = norm_uv(u_in, v_in);
                let (orig, dir) = if let Some(ref cam) = cam_opt {
                    crate::ref_vision::unproject_ref_camera(cam, u, v)
                } else {
                    let (wx, wy) = cal.norm_to_world(img, u, v);
                    (Vec3::new(wx, wy, 10.0), Vec3::new(0.0, 0.0, -1.0))
                };
                if let Some(ref bvh) = bvh_opt {
                    if let Some(hit) = bvh.trace(orig, dir, 1000.0) {
                        return Ok(json!({
                            "uv": [u, v],
                            "world": hit.hp.to_arr(),
                            "normal": hit.sn.to_arr(),
                            "dist": hit.dist,
                            "hit": true,
                            "ray_origin": orig.to_arr(),
                            "ray_dir": dir.to_arr(),
                        }));
                    }
                    return Ok(json!({
                        "uv": [u, v],
                        "world": Value::Null,
                        "hit": false,
                        "ray_origin": orig.to_arr(),
                        "ray_dir": dir.to_arr(),
                    }));
                }
                let pt = if let Some(d) = depth_opt {
                    if d <= 0.0 { return Err(format!("ref_unproject depth must be > 0 (got {d})")); }
                    orig + dir * d
                } else if let Some(px) = plane_x {
                    if dir.x.abs() < 1e-6 { return Err("ray parallel to plane_x".into()); }
                    let t = (px - orig.x) / dir.x;
                    if t <= 1e-5 { return Err(format!("ray intersects plane_x={px} behind camera (t={t:.3})")); }
                    orig + dir * t
                } else if let Some(py) = plane_y {
                    if dir.y.abs() < 1e-6 { return Err("ray parallel to plane_y".into()); }
                    let t = (py - orig.y) / dir.y;
                    if t <= 1e-5 { return Err(format!("ray intersects plane_y={py} behind camera (t={t:.3})")); }
                    orig + dir * t
                } else {
                    let pz = plane_z.unwrap_or_else(|| cam_opt.as_ref().map(|c| c.target[2]).unwrap_or(0.0));
                    if dir.z.abs() < 1e-6 { return Err("ray parallel to plane_z".into()); }
                    let t = (pz - orig.z) / dir.z;
                    if t <= 1e-5 { return Err(format!("ray intersects plane_z={pz} behind camera (t={t:.3})")); }
                    orig + dir * t
                };
                Ok(json!({
                    "uv": [u, v],
                    "world": pt.to_arr(),
                    "ray_origin": orig.to_arr(),
                    "ray_dir": dir.to_arr(),
                }))
            };

            if let Some(pts) = cmd.get("points").and_then(|v| v.as_array()) {
                let mut results = Vec::with_capacity(pts.len());
                for item in pts {
                    if let Some(a) = item.as_array() {
                        if a.len() >= 2 {
                            results.push(solve_one(a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32)?);
                        }
                    }
                }
                return Ok(ExecResult {
                    json: json!({
                        "ok": true,
                        "cmd": "ref_unproject",
                        "camera_source": if cam_opt.is_some() { "ref_camera" } else { "ref_calibration" },
                        "points": results,
                        "op_ms": ms(t0),
                    }),
                    png_bytes: None,
                });
            }

            let u_in = cmd.get("x").or_else(|| cmd.get("u")).and_then(|v| v.as_f64()).ok_or("ref_unproject requires x, y (or points)")? as f32;
            let v_in = cmd.get("y").or_else(|| cmd.get("v")).and_then(|v| v.as_f64()).ok_or("ref_unproject requires x, y (or points)")? as f32;
            let mut one = solve_one(u_in, v_in)?;
            one["ok"] = json!(true);
            one["cmd"] = json!("ref_unproject");
            one["camera_source"] = json!(if cam_opt.is_some() { "ref_camera" } else { "ref_calibration" });
            one["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: one, png_bytes: None })
        }
        "ref_measure_feature" | "measure_feature" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded")?;
            let cal = RefCalibration::from_scene(img, &state.scene);
            let crop_arr = cmd.get("crop").and_then(|v| v.as_array()).ok_or("requires crop [x0,y0,x1,y1]")?;
            if crop_arr.len() < 4 { return Err("crop needs 4 numbers".into()); }
            let crop = [
                crop_arr[0].as_f64().unwrap_or(0.0) as f32,
                crop_arr[1].as_f64().unwrap_or(0.0) as f32,
                crop_arr[2].as_f64().unwrap_or(1.0) as f32,
                crop_arr[3].as_f64().unwrap_or(1.0) as f32,
            ];
            let col = cmd.get("color").and_then(|v| v.as_str());
            let tol = f1(cmd.get("tolerance"), 42.0);
            let slices = u1(cmd.get("slices"), 8) as usize;
            Ok(ExecResult { json: ref_measure_feature(img, &cal, crop, col, tol, slices), png_bytes: None })
        }
        "ref_analyze" | "analyze" | "ref_normals" | "ref_depth" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded")?;
            let cal = RefCalibration::from_scene(img, &state.scene);
            let crop = cmd.get("crop").and_then(|v| v.as_array()).and_then(|a| {
                if a.len() < 4 { None } else {
                    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32, a[3].as_f64()? as f32])
                }
            });
            let (w, h, dim_warn) = clamp_dims_preserve_aspect(u1(cmd.get("width"), 380) as u32, u1(cmd.get("height"), 420) as u32, 180, 720, 720);
            let (png, mut meta) = ref_analyze_render(img, &cal, crop, w, h)?;
            if let Some(out_path) = cmd.get("out").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                let resolved = resolve_write_path(state, out_path, false)?;
                std::fs::write(&resolved, &png).map_err(|e| e.to_string())?;
                meta["saved_image"] = json!(resolved.display().to_string());
            }
            if let Some(wm) = dim_warn { meta["warnings"] = json!([wm]); }
            meta["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: meta, png_bytes: Some(png) })
        }
        "ref_trace_seed" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded")?.clone();
            let cal = RefCalibration::from_scene(&img, &state.scene);
            let name = s1(cmd.get("name"), "trace").to_string();
            let crop_arr = cmd.get("crop").and_then(|v| v.as_array()).ok_or("ref_trace_seed requires crop [x0,y0,x1,y1]")?;
            if crop_arr.len() < 4 { return Err("crop needs 4 numbers".into()); }
            let crop = [
                crop_arr[0].as_f64().unwrap_or(0.0) as f32,
                crop_arr[1].as_f64().unwrap_or(0.0) as f32,
                crop_arr[2].as_f64().unwrap_or(1.0) as f32,
                crop_arr[3].as_f64().unwrap_or(1.0) as f32,
            ];
            let col = cmd.get("color").and_then(|v| v.as_str());
            let tol = f1(cmd.get("tolerance"), 42.0);
            let samples = u1(cmd.get("samples"), 12) as usize;
            let closed = b1(cmd.get("closed"), true);
            let pts = ref_trace_seed_points(&img, crop, col, tol, samples)?;
            let tr = crate::scene::RefTrace {
                name: name.clone(),
                points: pts,
                closed,
                color: s1(cmd.get("line_color"), "#00e5ff").to_string(),
                verified: false,
            };
            state.scene.ref_traces.insert(name.clone(), tr);
            let active = state.scene.ref_traces.get(&name).unwrap();
            let (w, h, dim_warn) = clamp_dims_preserve_aspect(u1(cmd.get("width"), 640) as u32, u1(cmd.get("height"), 640) as u32, 240, 1400, 1400);
            let (png, mut meta) = ref_trace_render(&img, &cal, &[active], Some(&name), Some(crop), w, h, s1(cmd.get("bg"), "photo"))?;
            if let Some(p) = cmd.get("out").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                let resolved = resolve_write_path(state, p, false)?;
                std::fs::write(&resolved, &png).map_err(|e| e.to_string())?;
                meta["saved_image"] = json!(resolved.display().to_string());
            }
            if let Some(wm) = dim_warn { meta["warnings"] = json!([wm]); }
            meta["verified"] = json!(false);
            meta["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: meta, png_bytes: Some(png) })
        }
        "ref_trace_set" | "ref_trace" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded")?.clone();
            let cal = RefCalibration::from_scene(&img, &state.scene);
            let name = s1(cmd.get("name"), "trace").to_string();
            let pts_arr = cmd.get("points").and_then(|v| v.as_array()).ok_or("ref_trace_set requires points: [[x,y], ...]")?;
            let mut pts = Vec::with_capacity(pts_arr.len());
            for item in pts_arr {
                if let Some(a) = item.as_array() {
                    if a.len() >= 2 {
                        pts.push([a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32]);
                    }
                }
            }
            if pts.len() < 2 { return Err("ref_trace_set needs at least 2 points".into()); }
            let tr = crate::scene::RefTrace {
                name: name.clone(),
                points: pts,
                closed: b1(cmd.get("closed"), false),
                color: s1(cmd.get("line_color").or_else(|| cmd.get("color")), "#00e5ff").to_string(),
                verified: b1(cmd.get("verified"), false),
            };
            state.scene.ref_traces.insert(name.clone(), tr);
            let crop = cmd.get("crop").and_then(|v| v.as_array()).and_then(|a| {
                if a.len() < 4 { None } else {
                    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32, a[3].as_f64()? as f32])
                }
            });
            let active = state.scene.ref_traces.get(&name).unwrap();
            let (w, h, dim_warn) = clamp_dims_preserve_aspect(u1(cmd.get("width"), 640) as u32, u1(cmd.get("height"), 640) as u32, 240, 1400, 1400);
            let (png, mut meta) = ref_trace_render(&img, &cal, &[active], Some(&name), crop, w, h, s1(cmd.get("bg"), "photo"))?;
            if let Some(p) = cmd.get("out").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                let resolved = resolve_write_path(state, p, false)?;
                std::fs::write(&resolved, &png).map_err(|e| e.to_string())?;
                meta["saved_image"] = json!(resolved.display().to_string());
            }
            if let Some(wm) = dim_warn { meta["warnings"] = json!([wm]); }
            meta["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: meta, png_bytes: Some(png) })
        }
        "ref_trace_edit" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded")?.clone();
            let cal = RefCalibration::from_scene(&img, &state.scene);
            let name = s1(cmd.get("name"), "");
            let mut tr_work = state.scene.ref_traces.get(name).ok_or_else(|| format!("trace '{name}' not found"))?.clone();
            let tr = &mut tr_work;
            // 1) Move numbered anchor dots: supports {"0": [x,y], ...}, {"index": 0, "point": [x,y]},
            //    [{"index": 0, "point": [x,y]}, ...], or [[0, x, y], ...]; rejects unrecognized/out-of-range edits!
            let parse_pt2 = |v: &Value| -> Option<[f32; 2]> {
                let a = v.as_array()?;
                if a.len() < 2 { return None; }
                let x = a[0].as_f64()? as f32;
                let y = a[1].as_f64()? as f32;
                if x.is_finite() && y.is_finite() { Some([x, y]) } else { None }
            };
            let parse_idx_pt_obj = |o: &serde_json::Map<String, Value>| -> Option<(usize, [f32; 2])> {
                let idx = o.get("index").or_else(|| o.get("idx")).or_else(|| o.get("i")).and_then(|v| v.as_u64())? as usize;
                let pt = o.get("point").or_else(|| o.get("pt")).or_else(|| o.get("pos")).and_then(parse_pt2)?;
                Some((idx, pt))
            };
            if let Some(mv_val) = cmd.get("move") {
                if !mv_val.is_null() {
                    let mut moves: Vec<(usize, [f32; 2])> = Vec::new();
                    if let Some(mv) = mv_val.as_object() {
                        if let Some(pair) = parse_idx_pt_obj(mv) {
                            moves.push(pair);
                        } else if !mv.is_empty() {
                            for (k, val) in mv {
                                let idx = k.parse::<usize>().map_err(|_| {
                                    format!("invalid ref_trace_edit 'move' entry '{k}': expected {{\"0\": [x,y]}} or {{\"index\": 0, \"point\": [x,y]}}")
                                })?;
                                let pt = parse_pt2(val).ok_or_else(|| {
                                    format!("invalid ref_trace_edit 'move' coordinates for index {idx}: expected [x, y]")
                                })?;
                                moves.push((idx, pt));
                            }
                        }
                    } else if let Some(arr) = mv_val.as_array() {
                        for item in arr {
                            if let Some(o) = item.as_object() {
                                let pair = parse_idx_pt_obj(o).ok_or_else(|| {
                                    "invalid ref_trace_edit 'move' item: expected {\"index\": i, \"point\": [x,y]}".to_string()
                                })?;
                                moves.push(pair);
                            } else if let Some(a) = item.as_array() {
                                if a.len() >= 3 {
                                    let idx = a[0].as_u64().ok_or("invalid move index")? as usize;
                                    let x = a[1].as_f64().ok_or("invalid move x")? as f32;
                                    let y = a[2].as_f64().ok_or("invalid move y")? as f32;
                                    moves.push((idx, [x, y]));
                                } else {
                                    return Err("invalid ref_trace_edit 'move' tuple: expected [idx, x, y]".into());
                                }
                            } else {
                                return Err("invalid ref_trace_edit 'move' array entry".into());
                            }
                        }
                    } else {
                        return Err("invalid ref_trace_edit 'move' format: expected {\"0\": [x,y]}, {\"index\": i, \"point\": [x,y]}, or array".into());
                    }
                    for (idx, pt) in moves {
                        if idx >= tr.points.len() {
                            return Err(format!("ref_trace_edit 'move' index {idx} out of range (trace '{name}' has {} points)", tr.points.len()));
                        }
                        tr.points[idx] = pt;
                    }
                }
            }
            // 2) Delete indices (sorted descending so indices stay valid!)
            if let Some(del_val) = cmd.get("delete") {
                if !del_val.is_null() {
                    let del = del_val.as_array().ok_or("ref_trace_edit 'delete' must be an array of indices")?;
                    let mut idxs: Vec<usize> = Vec::with_capacity(del.len());
                    for v in del {
                        let idx = v.as_u64().ok_or("ref_trace_edit 'delete' entries must be non-negative integer indices")? as usize;
                        if idx >= tr.points.len() {
                            return Err(format!("ref_trace_edit 'delete' index {idx} out of range (trace '{name}' has {} points)", tr.points.len()));
                        }
                        idxs.push(idx);
                    }
                    idxs.sort_unstable_by(|a, b| b.cmp(a));
                    idxs.dedup();
                    if tr.points.len().saturating_sub(idxs.len()) < 2 {
                        return Err(format!(
                            "cannot delete {} point(s) from trace '{}' ({} points): trace must keep at least 2 points (use ref_trace_clear to remove it)",
                            idxs.len(), name, tr.points.len()
                        ));
                    }
                    for idx in idxs {
                        if idx < tr.points.len() {
                            tr.points.remove(idx);
                        }
                    }
                }
            }
            // 3) Insert new anchor dots: supports [[idx, x, y], ...], {"index": idx, "point": [x,y]}, or [{"index": idx, "point": [x,y]}, ...]
            if let Some(ins_val) = cmd.get("insert") {
                if !ins_val.is_null() {
                    let mut items: Vec<(usize, [f32; 2])> = Vec::new();
                    if let Some(o) = ins_val.as_object() {
                        let pair = parse_idx_pt_obj(o).ok_or_else(|| {
                            "invalid ref_trace_edit 'insert' object: expected {\"index\": i, \"point\": [x,y]}".to_string()
                        })?;
                        items.push(pair);
                    } else if let Some(ins) = ins_val.as_array() {
                        for item in ins {
                            if let Some(o) = item.as_object() {
                                let pair = parse_idx_pt_obj(o).ok_or_else(|| {
                                    "invalid ref_trace_edit 'insert' item: expected {\"index\": i, \"point\": [x,y]}".to_string()
                                })?;
                                items.push(pair);
                            } else if let Some(a) = item.as_array() {
                                if a.len() >= 3 {
                                    let idx = a[0].as_u64().ok_or("invalid insert index")? as usize;
                                    let x = a[1].as_f64().ok_or("invalid insert x")? as f32;
                                    let y = a[2].as_f64().ok_or("invalid insert y")? as f32;
                                    if !x.is_finite() || !y.is_finite() {
                                        return Err("invalid non-finite ref_trace_edit 'insert' coordinate".into());
                                    }
                                    items.push((idx, [x, y]));
                                } else {
                                    return Err("invalid ref_trace_edit 'insert' tuple: expected [idx, x, y]".into());
                                }
                            } else {
                                return Err("invalid ref_trace_edit 'insert' entry: expected [idx, x, y] or {\"index\": i, \"point\": [x,y]}".into());
                            }
                        }
                    } else {
                        return Err("invalid ref_trace_edit 'insert' format: expected [[idx, x, y], ...] or {\"index\": i, \"point\": [x,y]}".into());
                    }
                    items.sort_by_key(|x| x.0);
                    for (idx, pt) in items.into_iter().rev() {
                        let pos = idx.min(tr.points.len());
                        tr.points.insert(pos, pt);
                    }
                }
            }
            if let Some(cl) = cmd.get("closed").and_then(|v| v.as_bool()) { tr.closed = cl; }
            if let Some(vf) = cmd.get("verified").and_then(|v| v.as_bool()) { tr.verified = vf; }
            state.scene.ref_traces.insert(name.to_string(), tr_work);
            let crop = cmd.get("crop").and_then(|v| v.as_array()).and_then(|a| {
                if a.len() < 4 { None } else {
                    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32, a[3].as_f64()? as f32])
                }
            });
            let active = state.scene.ref_traces.get(name).unwrap();
            let (w, h, dim_warn) = clamp_dims_preserve_aspect(u1(cmd.get("width"), 640) as u32, u1(cmd.get("height"), 640) as u32, 240, 1400, 1400);
            let (png, mut meta) = ref_trace_render(&img, &cal, &[active], Some(name), crop, w, h, s1(cmd.get("bg"), "photo"))?;
            if let Some(p) = cmd.get("out").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                let resolved = resolve_write_path(state, p, false)?;
                std::fs::write(&resolved, &png).map_err(|e| e.to_string())?;
                meta["saved_image"] = json!(resolved.display().to_string());
            }
            if let Some(wm) = dim_warn { meta["warnings"] = json!([wm]); }
            meta["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: meta, png_bytes: Some(png) })
        }
        "ref_trace_clear" => {
            let name = s1(cmd.get("name"), "");
            if name.is_empty() || name == "all" || name == "*" {
                let n = state.scene.ref_traces.len();
                state.scene.ref_traces.clear();
                Ok(ExecResult { json: json!({ "ok": true, "cmd": "ref_trace_clear", "removed": n, "op_ms": ms(t0) }), png_bytes: None })
            } else {
                let existed = state.scene.ref_traces.remove(name).is_some();
                Ok(ExecResult { json: json!({ "ok": true, "cmd": "ref_trace_clear", "name": name, "removed": if existed { 1 } else { 0 }, "op_ms": ms(t0) }), png_bytes: None })
            }
        }
        "ref_trace_view" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded")?.clone();
            let cal = RefCalibration::from_scene(&img, &state.scene);
            let filter: Option<Vec<String>> = cmd.get("names").and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect());
            let list: Vec<&crate::scene::RefTrace> = state.scene.ref_traces.values().filter(|t| {
                filter.as_ref().map(|f| f.iter().any(|n| n == &t.name)).unwrap_or(true)
            }).collect();
            let active = cmd.get("active").and_then(|v| v.as_str());
            let crop = cmd.get("crop").and_then(|v| v.as_array()).and_then(|a| {
                if a.len() < 4 { None } else {
                    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32, a[3].as_f64()? as f32])
                }
            });
            let (w, h, dim_warn) = clamp_dims_preserve_aspect(u1(cmd.get("width"), 680) as u32, u1(cmd.get("height"), 680) as u32, 240, 1400, 1400);
            let (png, mut meta) = ref_trace_render(&img, &cal, &list, active, crop, w, h, s1(cmd.get("bg"), "photo"))?;
            if let Some(p) = cmd.get("out").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                let resolved = resolve_write_path(state, p, false)?;
                std::fs::write(&resolved, &png).map_err(|e| e.to_string())?;
                meta["saved_image"] = json!(resolved.display().to_string());
            }
            if let Some(wm) = dim_warn { meta["warnings"] = json!([wm]); }
            meta["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: meta, png_bytes: Some(png) })
        }
        "ref_trace_to_3d" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded")?.clone();
            let cal = RefCalibration::from_scene(&img, &state.scene);
            let name = s1(cmd.get("name"), "");
            let tr = state.scene.ref_traces.get(name).ok_or_else(|| format!("trace '{name}' not found"))?.clone();
            let kind = s1(cmd.get("kind"), "loft_sym");
            let z_ratio = f1(cmd.get("z_ratio"), 0.88);
            let z_pos = f1(cmd.get("z"), 0.0);
            let rings_n = u1(cmd.get("rings"), 8) as usize;
            let center_on_trace = b1(cmd.get("center_on_trace"), true);
            let mut info = ref_trace_to_3d_data(&tr, &img, &cal, kind, z_ratio, z_pos, rings_n, center_on_trace)?;
            if !tr.verified {
                info["warning"] = json!(format!("trace '{name}' is unverified (verified=false)"));
            }
            if b1(cmd.get("build"), false) {
                let part_name = s1(cmd.get("part"), name).to_string();
                if state.scene.parts.get(&part_name).map(|p| p.locked).unwrap_or(false) {
                    return Err(format!("part '{part_name}' is locked"));
                }
                let color = color_arg_strict(cmd.get("color"), [0.85, 0.71, 0.60], "color")?;
                let had_col = cmd.get("color").filter(|v| !v.is_null()).is_some();
                let flat = b1(cmd.get("flat"), true);
                let mut mesh = match kind {
                    "extrude" | "polygon" => {
                        let poly_pts: Vec<[f32; 2]> = info["polygon"].as_array().unwrap_or(&vec![]).iter().filter_map(|v| {
                            let a = v.as_array()?;
                            Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32])
                        }).collect();
                        let depth = f1(cmd.get("depth"), 0.04);
                        let bevel = f1(cmd.get("bevel"), 0.008);
                        let mut m = make_extrude(&poly_pts, depth, bevel, color);
                        let cw = info["center_world"].as_array().unwrap();
                        m.transform(Vec3::new(cw[0].as_f64().unwrap() as f32, cw[1].as_f64().unwrap() as f32, z_pos), Vec3::ZERO, Vec3::ONE);
                        m
                    }
                    "strand" | "curve" => {
                        let rad = f1(cmd.get("radius"), 0.018);
                        let spts: Vec<StrandPoint> = info["points"].as_array().unwrap_or(&vec![]).iter().filter_map(|v| {
                            let a = v.as_array()?;
                            Some(StrandPoint {
                                pos: [a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32],
                                rx: rad, ry: rad * 0.65, twist_deg: 0.0,
                            })
                        }).collect();
                        let samples = spts.len().max(8);
                        make_strand_ext(&spts, samples, u1(cmd.get("sides"), 8) as usize, s1(cmd.get("profile"), "circle"), true, true, tr.closed, color, None)
                    }
                    _ => {
                        let rings: Vec<[f32; 8]> = info["suggested_loft_rings"].as_array().unwrap_or(&vec![]).iter().filter_map(|v| {
                            let a = v.as_array()?;
                            Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32, a[3].as_f64()? as f32, a[4].as_f64()? as f32, f1(cmd.get("flat_front"), 0.0), 0.0, 0.0])
                        }).collect();
                        make_param_loft(&rings, u1(cmd.get("sides"), 16) as usize, true, true, color)
                    }
                };
                mesh.flat_shading = flat;
                let mut warnings: Vec<String> = Vec::new();
                state.push_undo(&format!("ref_trace_to_3d:{part_name}"));
                let verts = mesh.positions.len();
                let tris = mesh.indices.len();
                insert_or_replace_part(state, &part_name, mesh, "trace", cmd, had_col, false, &mut warnings)?;
                info["built_part"] = json!(part_name);
                info["verts"] = json!(verts);
                info["tris"] = json!(tris);
                if let Some(p) = state.scene.parts.get(&part_name) { attach_bbox(&mut info, &p.mesh); }
                if !warnings.is_empty() { info["warnings"] = json!(warnings); }
            }
            info["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: info, png_bytes: None })
        }
        "fit_to_ref" | "fit_part_to_ref" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded")?.clone();
            let part_name = cmd.get("part").or_else(|| cmd.get("name")).and_then(|v| v.as_str()).unwrap_or("");
            let crop_arr = cmd.get("ref_crop").or_else(|| cmd.get("crop")).and_then(|v| v.as_array()).ok_or("fit_to_ref requires ref_crop [x0,y0,x1,y1]")?;
            if crop_arr.len() < 4 { return Err("ref_crop needs 4 numbers".into()); }
            let crop = [
                crop_arr[0].as_f64().unwrap_or(0.0) as f32,
                crop_arr[1].as_f64().unwrap_or(0.0) as f32,
                crop_arr[2].as_f64().unwrap_or(1.0) as f32,
                crop_arr[3].as_f64().unwrap_or(1.0) as f32,
            ];
            let col = cmd.get("color").and_then(|v| v.as_str());
            let tol = f1(cmd.get("tolerance"), 42.0);
            let strength = f1(cmd.get("strength"), 1.0);
            let sym_x = b1(cmd.get("sym_x"), true);
            let scale_z = b1(cmd.get("scale_z"), true);
            let mut work_mesh = {
                let chk = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
                chk.mesh.clone()
            };
            let mut info = fit_part_to_ref(&mut work_mesh, &img, crop, col, tol, strength, sym_x, scale_z)?;
            state.push_undo(&format!("fit_to_ref:{part_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            p.mesh = work_mesh;
            p.lattice = None;
            info["part"] = json!(part_name);
            info["op_ms"] = json!(ms(t0));
            attach_optional_render(state, cmd, info, false, true)
        }

        "ref_contour" | "contour" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded; call ref_set first")?;
            let crop_arr = cmd.get("crop").and_then(|v| v.as_array()).ok_or("ref_contour requires crop [x0,y0,x1,y1]")?;
            if crop_arr.len() < 4 { return Err("crop needs 4 numbers".into()); }
            let crop = [
                crop_arr[0].as_f64().unwrap_or(0.0) as f32,
                crop_arr[1].as_f64().unwrap_or(0.0) as f32,
                crop_arr[2].as_f64().unwrap_or(1.0) as f32,
                crop_arr[3].as_f64().unwrap_or(1.0) as f32,
            ];
            let target_rgb = cmd.get("color").and_then(|v| v.as_str()).map(|s| {
                let c = parse_color(s);
                [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8]
            });
            let tol = f1(cmd.get("tolerance"), 42.0);
            let samples = u1(cmd.get("samples"), 24) as usize;
            let map_box = cmd.get("map_box").and_then(|v| v.as_array()).and_then(|a| {
                if a.len() < 4 { None } else {
                    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32, a[3].as_f64()? as f32])
                }
            });
            Ok(ExecResult { json: ref_contour(img, crop, target_rgb, tol, samples, map_box), png_bytes: None })
        }
        "ref_pick" | "pick_color" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded; call ref_set first")?;
            let x = cmd.get("x").and_then(|v| v.as_f64()).ok_or("ref_pick requires numeric x")? as f32;
            let y = cmd.get("y").and_then(|v| v.as_f64()).ok_or("ref_pick requires numeric y")? as f32;
            if x < 0.0 || y < 0.0 || x >= img.width as f32 || y >= img.height as f32 {
                return Err(format!(
                    "ref_pick coordinates ({x}, {y}) out of image bounds ({}x{}; valid x: 0..{}, y: 0..{} or normalized 0..1)",
                    img.width, img.height, img.width.saturating_sub(1), img.height.saturating_sub(1)
                ));
            }
            let x1 = cmd.get("x1").and_then(|v| v.as_f64()).map(|v| v as f32);
            let y1 = cmd.get("y1").and_then(|v| v.as_f64()).map(|v| v as f32);
            if let (Some(bx1), Some(by1)) = (x1, y1) {
                if bx1 < 0.0 || by1 < 0.0 || bx1 >= img.width as f32 || by1 >= img.height as f32 {
                    return Err(format!("ref_pick box corner ({bx1}, {by1}) out of image bounds ({}x{})", img.width, img.height));
                }
            }
            let radius = u1(cmd.get("radius"), 3) as u32;
            Ok(ExecResult { json: ref_pick(img, x, y, x1, y1, radius), png_bytes: None })
        }
        "ref_palette" | "palette" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded; call ref_set first")?;
            let count = u1(cmd.get("count"), 12) as usize;
            Ok(ExecResult { json: ref_palette(img, count), png_bytes: None })
        }
        "ref_measure" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded; call ref_set first")?;
            let crop = if let Some(a) = cmd.get("crop").and_then(|v| v.as_array()) {
                if a.len() < 4 { return Err("crop requires 4 numbers [x0, y0, x1, y1]".into()); }
                let raw_c = [
                    a[0].as_f64().ok_or("crop entries must be numbers")? as f32,
                    a[1].as_f64().ok_or("crop entries must be numbers")? as f32,
                    a[2].as_f64().ok_or("crop entries must be numbers")? as f32,
                    a[3].as_f64().ok_or("crop entries must be numbers")? as f32,
                ];
                Some(validate_crop_rect(raw_c, img.width, img.height)?)
            } else {
                None
            };
            Ok(ExecResult { json: ref_measure(img, crop), png_bytes: None })
        }
        "ref_grid" | "ref_crop" => {
            let img = state.ref_image.as_ref().ok_or("no reference image loaded; call ref_set first")?;
            let crop = if let Some(a) = cmd.get("crop").and_then(|v| v.as_array()) {
                if a.len() < 4 { return Err("crop requires 4 numbers [x0, y0, x1, y1]".into()); }
                let raw_c = [
                    a[0].as_f64().ok_or("crop entries must be numbers")? as f32,
                    a[1].as_f64().ok_or("crop entries must be numbers")? as f32,
                    a[2].as_f64().ok_or("crop entries must be numbers")? as f32,
                    a[3].as_f64().ok_or("crop entries must be numbers")? as f32,
                ];
                Some(validate_crop_rect(raw_c, img.width, img.height)?)
            } else {
                None
            };
            let divs = u1(cmd.get("divisions"), if action == "ref_crop" { 8 } else { 10 }) as u32;
            let (w, h, dim_warn) = clamp_dims_preserve_aspect(u1(cmd.get("width"), 640) as u32, u1(cmd.get("height"), 760) as u32, 200, 1600, 1600);
            let show_pal = b1(cmd.get("palette"), action == "ref_grid");
            let (png, mut meta) = ref_grid_render(img, crop, divs, w, h, show_pal)?;
            if let Some(out_path) = cmd.get("out").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                let resolved = resolve_write_path(state, out_path, false)?;
                std::fs::write(&resolved, &png).map_err(|e| e.to_string())?;
                meta["saved_image"] = json!(resolved.display().to_string());
            }
            if let Some(wm) = dim_warn { meta["warnings"] = json!([wm]); }
            if b1(cmd.get("include_base64"), false) {
                meta["image_base64"] = json!(base64_encode(&png));
            }
            meta["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: meta, png_bytes: Some(png) })
        }

        // ==================== SANDBOXED EMBEDDED PYTHON-STYLE SCRIPT RUNTIME ====================
        "script" | "eval" | "py" => {
            let no_prelude = b1(cmd.get("no_prelude"), false);
            let do_rollback = b1(cmd.get("rollback"), true);
            let prev_params = state.script_params.clone();
            let prev_sdir = state.script_dir.clone();

            // Load and validate ALL script paths BEFORE mutating state.script_params (zero leak on read error!)
            let mut entries: Vec<(String, Option<PathBuf>, String)> = Vec::new();
            if let Some(arr) = cmd.get("paths").and_then(|v| v.as_array()) {
                if arr.is_empty() {
                    return Err("script 'paths' array cannot be empty".into());
                }
                for (idx, item) in arr.iter().enumerate() {
                    let raw_p = item.as_str().ok_or_else(|| format!("script paths[{idx}] must be a file path string"))?;
                    let rp = resolve_read_path(state, raw_p)?;
                    let src = std::fs::read_to_string(&rp)
                        .map_err(|e| format!("failed to read script '{}': {e}", rp.display()))?;
                    entries.push((src, rp.parent().map(|p| p.to_path_buf()), rp.display().to_string()));
                }
            } else if let Some(raw_p) = cmd.get("path").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
                let rp = resolve_read_path(state, raw_p)?;
                let src = std::fs::read_to_string(&rp)
                    .map_err(|e| format!("failed to read script '{}': {e}", rp.display()))?;
                entries.push((src, rp.parent().map(|p| p.to_path_buf()), rp.display().to_string()));
            } else {
                let raw_code = s1(cmd.get("code"), "");
                if raw_code.is_empty() {
                    return Err("script requires 'code', 'path', or 'paths'".into());
                }
                entries.push((raw_code.to_string(), prev_sdir.clone(), "<inline>".into()));
            }

            if let Some(pobj) = cmd.get("params").and_then(|v| v.as_object()) {
                for (k, v) in pobj {
                    state.script_params.insert(k.clone(), v.clone());
                }
            }

            // For multi-file pipelines (`paths[]`), run all files inside one outer atomic transaction!
            let multi = entries.len() > 1;
            let outer_bk = if multi && do_rollback {
                Some((
                    state.scene.clone(),
                    state.ref_image.clone(),
                    state.tex_canvases.clone(),
                    state.undo_stack.clone(),
                    state.redo_stack.clone(),
                    state.snapshots.clone(),
                    state.last_baseline.clone(),
                    state.active_file.clone(),
                    state.scene_epoch,
                    state.history_epoch,
                    state.stage_cache.clone(),
                    state.active_stage.clone(),
                    state.active_module.clone(),
                    state.stage_chain_hash.clone(),
                ))
            } else {
                None
            };
            if multi {
                state.stage_chain_hash.clear();
                state.active_stage = None;
                state.active_module = None;
            }
            let mut all_stdout: Vec<String> = Vec::new();
            let mut all_warnings: Vec<String> = Vec::new();
            let mut last_png: Option<Vec<u8>> = None;
            let mut total_calls = 0usize;
            let mut files_ran: Vec<String> = Vec::new();

            let mut run_err: Option<String> = None;
            for (raw_code, sdir, label) in entries {
                let use_prelude = !no_prelude && !state.scene.script_prelude.is_empty();
                let (full_code, prelude_lines) = if use_prelude {
                    let pl = state.scene.script_prelude.bytes().filter(|&b| b == b'\n').count() + 1;
                    (format!("{}\n{}", state.scene.script_prelude, raw_code), pl)
                } else {
                    (raw_code, 0)
                };
                state.script_dir = sdir;
                let opts = py_sandbox::ScriptRunOpts {
                    rollback: if multi { false } else { do_rollback },
                    nested: false,
                    external_tx: multi && do_rollback,
                };
                match py_sandbox::run_script_ex(state, &full_code, prelude_lines, opts) {
                    Ok(sb) => {
                        for l in sb.stdout {
                            if all_stdout.len() < 200 { all_stdout.push(l); }
                        }
                        for w in sb.warnings {
                            if all_warnings.len() < 32 && !all_warnings.contains(&w) { all_warnings.push(w); }
                        }
                        if let Some(png) = sb.last_png { last_png = Some(png); }
                        total_calls += sb.calls;
                        files_ran.push(label);
                    }
                    Err(e) => {
                        run_err = Some(if multi { format!("in '{label}': {e}") } else { e });
                        break;
                    }
                }
            }
            state.script_params = prev_params;
            state.script_dir = prev_sdir;

            if let Some(mut e) = run_err {
                if let Some((sc, rf, tc, ul, rd, sn, bl, af, se, he, scache, act_st, act_mod, sch)) = outer_bk {
                    state.scene = sc;
                    state.ref_image = rf;
                    state.tex_canvases = tc;
                    state.undo_stack = ul;
                    state.redo_stack = rd;
                    state.snapshots = sn;
                    state.last_baseline = bl;
                    state.active_file = af;
                    state.scene_epoch = se;
                    state.history_epoch = he;
                    state.stage_cache = scache;
                    state.active_stage = act_st;
                    state.active_module = act_mod;
                    state.stage_chain_hash = sch;
                    e.push_str(" (rolled back)");
                } else {
                    state.active_stage = None;
                    state.active_module = None;
                }
                return Err(e);
            }
            if multi {
                state.active_stage = None;
                state.active_module = None;
            }

            let mut summary = state.scene.summary_json();
            if let Some(sobj) = summary.as_object_mut() {
                let tc_list: Vec<Value> = state.tex_canvases.values()
                    .map(|c| json!({ "name": c.name, "width": c.width, "height": c.height, "dirty": c.dirty }))
                    .collect();
                sobj.insert("tex_canvases".into(), json!(tc_list));
            }
            let mut resp = json!({
                "ok": true,
                "cmd": "script",
                "stdout": all_stdout,
                "steps": total_calls,
                "engine_calls": total_calls,
                "summary": summary,
                "op_ms": ms(t0),
            });
            if !all_warnings.is_empty() {
                resp["warnings"] = json!(all_warnings);
            }
            if files_ran.len() > 1 || files_ran.first().map(|s| s != "<inline>").unwrap_or(false) {
                resp["files"] = json!(files_ran);
            }
            if let Some(png) = last_png {
                if let Some(out_path) = cmd.get("out").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                    let resolved = resolve_write_path(state, out_path, false)?;
                    std::fs::write(&resolved, &png).map_err(|e| e.to_string())?;
                    resp["saved_image"] = json!(resolved.display().to_string());
                }
                return Ok(ExecResult { json: resp, png_bytes: Some(png) });
            }
            attach_optional_render(state, cmd, resp, false, true)
        }

        // ==================== RENDER / INSPECT / DIFF / REF COMPARE / PART COMPARE ====================
        "render" | "inspect" | "diff" | "ref_compare" | "part_compare" => {
            if (action == "ref_compare" || action == "part_compare") && state.ref_image.is_none() {
                return Err("no reference image loaded; call ref_set first".into());
            }
            let mut local_cmd = cmd.clone();
            if action == "diff" {
                local_cmd["mode"] = json!("diff");
            }
            if action == "ref_compare" {
                local_cmd["ref_compare"] = json!(true);
                local_cmd["sheet"] = json!(false);
            }
            if action == "part_compare" {
                local_cmd["part_compare"] = json!(true);
                local_cmd["sheet"] = json!(false);
            }
            let ex_groups: Vec<String> = local_cmd.get("exclude_groups").and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
            let ex_parts: Vec<String> = local_cmd.get("exclude_parts").and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
            if (!ex_groups.is_empty() || !ex_parts.is_empty()) && local_cmd.get("parts").is_none() {
                let keep: Vec<String> = state.scene.parts.iter()
                    .filter(|(n, p)| p.visible && !ex_parts.iter().any(|e| e == *n) && !ex_groups.iter().any(|g| g == &p.group))
                    .map(|(n, _)| n.clone())
                    .collect();
                local_cmd["parts"] = json!(keep);
            }
            let verbose = b1(local_cmd.get("verbose"), false);
            let mut resp = json!({
                "ok": true,
                "cmd": action,
                "part_count": state.scene.parts.len(),
                "total_tris": state.scene.total_tris(),
                "op_ms": ms(t0),
            });
            if verbose {
                resp["stats"] = state.scene.stats_json();
            }
            let default_sheet = b1(local_cmd.get("sheet"), action != "ref_compare" && action != "part_compare");
            attach_optional_render(state, &local_cmd, resp, true, default_sheet)
        }

        // ==================== PACKAGE C: MATERIAL PALETTE, QUERIES & PARAMETRIC ASSEMBLY ====================
        "define_material" => {
            let name = s1(cmd.get("name"), "").trim().to_string();
            if name.is_empty() { return Err("define_material requires non-empty 'name'".into()); }
            let preset_opt = cmd.get("preset").or_else(|| cmd.get("type")).and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty());
            if let Some(pr) = preset_opt {
                if !crate::scene::Material::is_valid_preset(pr) {
                    return Err(format!("unknown material preset '{pr}'"));
                }
            }
            let explicit_col = if let Some(cv) = cmd.get("color").filter(|v| !v.is_null()) {
                Some(color_arg_strict(Some(cv), [0.8, 0.8, 0.8], "color")?)
            } else {
                None
            };
            let explicit_sss_col = if let Some(sv) = cmd.get("subsurface_color").or_else(|| cmd.get("sss_color")).filter(|v| !v.is_null()) {
                Some(color_arg_strict(Some(sv), [0.92, 0.34, 0.22], "subsurface_color")?)
            } else {
                None
            };
            if let Some(bt) = cmd.get("bump_type").and_then(|x| x.as_str()) {
                if !is_valid_bump_type(bt) {
                    return Err(format!("unknown bump_type '{bt}'"));
                }
            }
            let mut m = if let Some(pr) = preset_opt {
                crate::scene::Material::from_preset(pr)
            } else {
                state.scene.materials.get(&name).cloned().unwrap_or_default()
            };
            if let Some(v) = cmd.get("metallic").and_then(|x| x.as_f64()) { m.metallic = (v as f32).clamp(0.0, 1.0); }
            if let Some(v) = cmd.get("roughness").and_then(|x| x.as_f64()) { m.roughness = (v as f32).clamp(0.02, 1.0); }
            if let Some(v) = cmd.get("opacity").and_then(|x| x.as_f64()) { m.opacity = (v as f32).clamp(0.02, 1.0); }
            if let Some(v) = cmd.get("ior").and_then(|x| x.as_f64()) { m.ior = (v as f32).clamp(1.0, 2.6); }
            if let Some(v) = cmd.get("clearcoat").and_then(|x| x.as_f64()) { m.clearcoat = (v as f32).clamp(0.0, 1.0); }
            if let Some(v) = cmd.get("clearcoat_roughness").and_then(|x| x.as_f64()) { m.clearcoat_roughness = (v as f32).clamp(0.02, 0.9); }
            if let Some(v) = cmd.get("subsurface").and_then(|x| x.as_f64()) { m.subsurface = (v as f32).clamp(0.0, 1.0); }
            if let Some(sc) = explicit_sss_col { m.subsurface_color = sc; }
            if let Some(av) = cmd.get("anisotropy").or_else(|| cmd.get("aniso")).and_then(|x| x.as_f64()) { m.anisotropy = (av as f32).clamp(-0.95, 0.95); }
            if let Some(rv) = cmd.get("anisotropy_rotation").or_else(|| cmd.get("aniso_rot")).and_then(|x| x.as_f64()) { m.anisotropy_rotation = (rv as f32).rem_euclid(360.0); }
            if let Some(v) = cmd.get("sheen").and_then(|x| x.as_f64()) { m.sheen = (v as f32).clamp(0.0, 1.0); }
            if let Some(v) = cmd.get("emissive_strength").and_then(|x| x.as_f64()) { m.emissive_strength = (v as f32).max(0.0); }
            if let Some(ev) = cmd.get("emissive").filter(|v| !v.is_null()) {
                m.emissive = color_arg_strict(Some(ev), [1.0, 1.0, 1.0], "emissive")?;
                if cmd.get("emissive_strength").is_none() && m.emissive_strength <= 0.0 { m.emissive_strength = 1.5; }
            }
            if let Some(bt) = cmd.get("bump_type").and_then(|x| x.as_str()) {
                m.bump_type = if bt.eq_ignore_ascii_case("none") { String::new() } else { bt.to_ascii_lowercase() };
                if !m.bump_type.is_empty() && cmd.get("bump_strength").is_none() && m.bump_strength <= 1e-4 { m.bump_strength = 0.28; }
            }
            if let Some(v) = cmd.get("bump_scale").and_then(|x| x.as_f64()) { m.bump_scale = (v as f32).max(0.1); }
            if let Some(v) = cmd.get("bump_strength").and_then(|x| x.as_f64()) { m.bump_strength = (v as f32).clamp(0.0, 1.5); }
            if let Some(v) = cmd.get("normal_scale").and_then(|x| x.as_f64()) { m.normal_scale = (v as f32).clamp(0.0, 4.0); }
            if let Some(v) = cmd.get("roughness_var").and_then(|x| x.as_f64()) { m.roughness_var = (v as f32).clamp(0.0, 0.5); }
            if let Some(ds) = cmd.get("double_sided").and_then(|x| x.as_bool()) { m.double_sided = ds; }
            let tex_opt = cmd.get("tex").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty()).map(|s| s.to_string());
            let use_preset_col = b1(cmd.get("use_preset_color"), true);
            state.push_undo(&format!("define_material:{name}"));
            state.scene.materials.insert(name.clone(), m.clone());
            if let Some(c) = explicit_col {
                state.scene.material_colors.insert(name.clone(), c);
            } else if let Some(pr) = preset_opt {
                if use_preset_col {
                    if let Some(pc) = crate::scene::Material::preset_default_color(pr) {
                        state.scene.material_colors.insert(name.clone(), pc);
                    } else {
                        state.scene.material_colors.remove(&name);
                    }
                } else {
                    state.scene.material_colors.remove(&name);
                }
            }
            if let Some(tn) = tex_opt {
                state.scene.material_tex.insert(name.clone(), tn);
            } else if preset_opt.is_some() || cmd.get("tex").map(|v| v.is_null() || v.as_str() == Some("")).unwrap_or(false) {
                state.scene.material_tex.remove(&name);
            }
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "define_material", "name": name,
                    "material": m, "color": state.scene.material_colors.get(&name),
                    "tex": state.scene.material_tex.get(&name), "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "set_group" => {
            let new_group = s1(cmd.get("to").or_else(|| cmd.get("group")), "").to_string();
            let has_explicit_part = cmd.get("part").and_then(|v| v.as_str()).map(|s| !s.trim().is_empty()).unwrap_or(false)
                || cmd.get("parts").and_then(|v| v.as_array()).map(|a| !a.is_empty()).unwrap_or(false);
            let targets = if cmd.get("to").is_some() {
                if !has_explicit_part && cmd.get("group").and_then(|v| v.as_str()).map(|s| s.trim().is_empty()).unwrap_or(true) {
                    return Err("set_group requires 'part', 'parts', or source 'group' (with 'to')".into());
                }
                resolve_target_parts(state, cmd)?
            } else {
                if !has_explicit_part {
                    return Err("set_group requires explicit 'part' or 'parts' when setting 'group' (pass part='all' explicitly to reassign all parts)".into());
                }
                let mut sel_cmd = cmd.clone();
                if let Some(obj) = sel_cmd.as_object_mut() { obj.remove("group"); }
                resolve_target_parts(state, &sel_cmd)?
            };
            state.push_undo(&format!("set_group:{new_group}"));
            for tn in &targets {
                if let Some(p) = state.scene.parts.get_mut(tn) {
                    p.group = new_group.clone();
                }
            }
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "set_group", "group": new_group, "parts": targets, "affected": targets.len(), "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "bbox" => {
            let targets = resolve_target_parts_readonly(state, cmd)?;
            let mut bb = crate::math::Aabb::empty();
            let mut verts = 0usize;
            let mut tris = 0usize;
            for tn in &targets {
                if let Some(p) = state.scene.parts.get(tn) {
                    bb = bb.union(&p.mesh.bbox());
                    verts += p.mesh.positions.len();
                    tris += p.mesh.indices.len();
                }
            }
            if !bb.is_valid() {
                return Err("bbox target(s) contain no geometry".into());
            }
            let c = bb.center();
            let s = bb.size();
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "bbox",
                    "part": if targets.len() == 1 { json!(targets[0]) } else { Value::Null },
                    "parts": targets,
                    "min": [round3(bb.min.x), round3(bb.min.y), round3(bb.min.z)],
                    "max": [round3(bb.max.x), round3(bb.max.y), round3(bb.max.z)],
                    "center": [round3(c.x), round3(c.y), round3(c.z)],
                    "size": [round3(s.x), round3(s.y), round3(s.z)],
                    "verts": verts, "tris": tris, "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "part_info" => {
            let pname = s1(cmd.get("part"), "");
            let p = state.scene.parts.get(pname).ok_or_else(|| format!("part '{pname}' not found"))?;
            let rigid_bone = state.scene.rig.as_ref().and_then(|r| r.part_bindings.get(pname).cloned());
            let zones_map: serde_json::Map<String, Value> = p.mesh.zones.iter()
                .map(|(k, v)| (k.clone(), json!(v.len())))
                .collect();
            let mut resp = json!({
                "ok": true, "cmd": "part_info", "part": p.name, "group": p.group, "parent": p.parent,
                "kind": p.tag, "visible": p.visible, "locked": p.locked,
                "approved": state.scene.approved_parts.contains_key(&p.name),
                "verts": p.mesh.positions.len(), "tris": p.mesh.indices.len(),
                "has_uvs": !p.mesh.uvs.is_empty() && p.mesh.uvs.len() == p.mesh.positions.len(),
                "uv_recipe": p.uv_recipe,
                "zones": zones_map,
                "flat_shading": p.mesh.flat_shading,
                "normal_target": if p.mesh.normal_target.is_empty() { "auto" } else { p.mesh.normal_target.as_str() },
                "normal_blend": p.mesh.normal_blend,
                "material": p.material,
                "morphs": p.mesh.morph_targets.keys().collect::<Vec<_>>(),
                "has_skin": !p.mesh.skin_joints.is_empty(),
                "rigid_bone": rigid_bone,
                "handle_count": p.handles.len(),
                "has_lattice": p.lattice.is_some(),
                "has_sdf": p.sdf.is_some(),
                "op_ms": ms(t0),
            });
            attach_bbox(&mut resp, &p.mesh);
            Ok(ExecResult { json: resp, png_bytes: None })
        }
        "bone_pos" => {
            let bname = s1(cmd.get("bone").or_else(|| cmd.get("name")), "");
            let posed = b1(cmd.get("posed"), !state.scene.active_pose.is_empty());
            let rig = state.scene.rig.as_ref().ok_or("no rig in scene; call rig_template first")?;
            let bi = rig.bones.iter().position(|b| b.name == bname)
                .ok_or_else(|| format!("bone '{bname}' not found in rig"))?;
            let b = &rig.bones[bi];
            let (head, tail) = if posed && !state.scene.active_pose.is_empty() {
                let xforms = crate::rig::compute_bone_transforms(rig, &state.scene.active_pose);
                let xf = xforms[bi];
                (xf.world_head, xf.world_tail)
            } else {
                (Vec3::from_arr(b.head), Vec3::from_arr(b.tail))
            };
            let mid = (head + tail) * 0.5;
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "bone_pos", "bone": bname, "parent": b.parent, "posed": posed,
                    "head": [round4(head.x), round4(head.y), round4(head.z)],
                    "tail": [round4(tail.x), round4(tail.y), round4(tail.z)],
                    "mid": [round4(mid.x), round4(mid.y), round4(mid.z)],
                    "length": round4(head.dist(tail)), "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "socket_pos" => {
            let sname = s1(cmd.get("socket").or_else(|| cmd.get("name")), "");
            let posed = b1(cmd.get("posed"), !state.scene.active_pose.is_empty());
            let rig = state.scene.rig.as_ref().ok_or("no rig in scene; call rig_template first")?;
            let sock = rig.sockets.iter().find(|s| s.name == sname)
                .ok_or_else(|| format!("socket '{sname}' not found in rig"))?;
            let bi = rig.bones.iter().position(|b| b.name == sock.bone)
                .ok_or_else(|| format!("socket '{sname}' references missing bone '{}'", sock.bone))?;
            let rest_pos = Vec3::from_arr(rig.bones[bi].head) + Vec3::from_arr(sock.offset);
            let world_pos = if posed && !state.scene.active_pose.is_empty() {
                let xforms = crate::rig::compute_bone_transforms(rig, &state.scene.active_pose);
                xforms[bi].transform_point(rest_pos)
            } else {
                rest_pos
            };
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "socket_pos", "socket": sname, "bone": sock.bone, "posed": posed,
                    "pos": [round4(world_pos.x), round4(world_pos.y), round4(world_pos.z)],
                    "offset": sock.offset, "rot_deg": sock.rot_deg, "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "surface_point" => {
            let target_name = s1(cmd.get("target").or_else(|| cmd.get("part")), "");
            let tp = state.scene.parts.get(target_name).ok_or_else(|| format!("target part '{target_name}' not found"))?;
            if tp.mesh.indices.is_empty() { return Err(format!("target part '{target_name}' has no geometry")); }
            let bvh = crate::modeling::MeshBvh::build(&tp.mesh);
            let (hit_p, hit_n, dist, hit_col) = if let Some(rf_v) = cmd.get("ray_from").filter(|v| !v.is_null()) {
                let ro = Vec3::from_arr(f3_strict(Some(rf_v), [0.0; 3], "ray_from", false)?);
                let rd = Vec3::from_arr(f3_strict(cmd.get("ray_dir").or_else(|| cmd.get("dir")), [0.0, -1.0, 0.0], "ray_dir", false)?).norm_or(Vec3::new(0.0, -1.0, 0.0));
                let (t_hit, hit_pos, nrm, col) = bvh.raycast(ro, rd, 1e6).ok_or("surface_point raycast missed target mesh")?;
                (hit_pos, nrm, t_hit, col)
            } else {
                let pt = Vec3::from_arr(f3_strict(cmd.get("point").or_else(|| cmd.get("pos")), tp.mesh.bbox().center().to_arr(), "point", false)?);
                let (d_sq, cp, cn, col) = bvh.closest(pt).ok_or("surface_point closest query failed")?;
                (cp, cn, d_sq.sqrt(), col)
            };
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "surface_point", "target": target_name,
                    "pos": [round4(hit_p.x), round4(hit_p.y), round4(hit_p.z)],
                    "normal": [round4(hit_n.x), round4(hit_n.y), round4(hit_n.z)],
                    "color": [round3(hit_col[0]), round3(hit_col[1]), round3(hit_col[2])],
                    "dist": round4(dist), "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "attach_to_socket" => {
            let sname = s1(cmd.get("socket"), "").trim().to_string();
            if sname.is_empty() { return Err("attach_to_socket requires 'socket'".into()); }
            let (sock_bone, sock_world, sock_rot) = {
                let rig = state.scene.rig.as_ref().ok_or("no rig in scene; call rig_template first")?;
                let sock = rig.sockets.iter().find(|s| s.name == sname)
                    .ok_or_else(|| format!("socket '{sname}' not found in rig"))?;
                let bone = rig.bones.iter().find(|b| b.name == sock.bone)
                    .ok_or_else(|| format!("socket '{sname}' references missing bone '{}'", sock.bone))?;
                (sock.bone.clone(), Vec3::from_arr(bone.head) + Vec3::from_arr(sock.offset), Vec3::from_arr(sock.rot_deg))
            };
            let targets = resolve_target_parts(state, cmd)?;
            let anchor = s1(cmd.get("anchor").or_else(|| cmd.get("my")), "center").trim().to_ascii_lowercase();
            let extra_off = Vec3::from_arr(f3_strict(cmd.get("offset"), [0.0; 3], "offset", false)?);
            let extra_rot = parse_rot_deg(cmd)?;
            let total_rot = sock_rot + extra_rot;
            let do_bind = b1(cmd.get("bind"), true);
            let mut src_bb = crate::math::Aabb::empty();
            for tn in &targets {
                if let Some(p) = state.scene.parts.get(tn) { src_bb = src_bb.union(&p.mesh.bbox()); }
            }
            if !src_bb.is_valid() { return Err("attach_to_socket target part(s) have no geometry".into()); }
            let c = src_bb.center();
            let src_anchor = match anchor.as_str() {
                "bottom" | "bot" | "-y" => Vec3::new(c.x, src_bb.min.y, c.z),
                "top" | "+y" => Vec3::new(c.x, src_bb.max.y, c.z),
                "left" | "-x" => Vec3::new(src_bb.min.x, c.y, c.z),
                "right" | "+x" => Vec3::new(src_bb.max.x, c.y, c.z),
                "back" | "-z" => Vec3::new(c.x, c.y, src_bb.min.z),
                "front" | "+z" => Vec3::new(c.x, c.y, src_bb.max.z),
                "origin" => Vec3::ZERO,
                _ => c,
            };
            let dst = sock_world + extra_off;
            state.push_undo(&format!("attach_to_socket:{sname}"));
            for tn in &targets {
                let p = state.scene.parts.get_mut(tn).unwrap();
                for v in &mut p.mesh.positions {
                    *v = (*v - src_anchor).rotate_euler_deg(total_rot) + dst;
                }
                for hh in &mut p.handles {
                    hh.pos = (hh.pos - src_anchor).rotate_euler_deg(total_rot) + dst;
                    hh.normal = hh.normal.rotate_euler_deg(total_rot).norm_or(hh.normal);
                }
                p.mesh.transform_morphs(total_rot, Vec3::ONE);
                p.mesh.compute_normals();
                p.lattice = None;
            }
            if do_bind {
                for tn in &targets {
                    crate::rig::bind_part_rigid(&mut state.scene, tn, &sock_bone)?;
                }
            }
            let resp = json!({
                "ok": true, "cmd": "attach_to_socket", "socket": sname, "bone": sock_bone,
                "parts": targets, "world_pos": [round4(dst.x), round4(dst.y), round4(dst.z)],
                "rot_deg": [round3(total_rot.x), round3(total_rot.y), round3(total_rot.z)],
                "bound": do_bind, "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, true)
        }

        // ==================== AAA MODELING: ZONES, CURVE SCULPT, ARAP, SUBDIVIDE_ZONE, FIT_2D, INFLATE, HAIR, CLOTH ====================
        "zone_set" => {
            let part_name = s1(cmd.get("part"), "");
            let zone_name = s1(cmd.get("zone").or_else(|| cmd.get("name")), "").trim().to_string();
            if zone_name.is_empty() { return Err("zone_set requires non-empty 'zone' name".into()); }
            let mode = s1(cmd.get("mode"), "replace").trim().to_ascii_lowercase();
            if !matches!(mode.as_str(), "replace" | "add" | "remove" | "clear") {
                return Err(format!("unknown zone_set mode '{mode}'; valid: replace, add, remove, clear"));
            }
            let sym_ax = cmd.get("sym").and_then(|v| v.as_str()).and_then(|s| s.chars().next()).and_then(|c| {
                let lc = c.to_ascii_lowercase();
                if matches!(lc, 'x' | 'y' | 'z') { Some(lc) } else { None }
            });
            let (nv, selected, sym_selected) = {
                let p = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if p.locked { return Err(format!("part '{part_name}' is locked")); }
                let nv = p.mesh.positions.len();
                let mut sel: Vec<u32> = Vec::new();
                let mut ssel: Vec<u32> = Vec::new();
                if mode != "clear" {
                    let has_verts = cmd.get("verts").and_then(|v| v.as_array()).is_some();
                    let box_min = cmd.get("box_min").filter(|v| !v.is_null()).map(|v| f3_strict(Some(v), [-1e6; 3], "box_min", false)).transpose()?;
                    let box_max = cmd.get("box_max").filter(|v| !v.is_null()).map(|v| f3_strict(Some(v), [1e6; 3], "box_max", false)).transpose()?;
                    let center = cmd.get("center").or_else(|| cmd.get("pos")).filter(|v| !v.is_null()).map(|v| f3_strict(Some(v), [0.0; 3], "center", false)).transpose()?;
                    let radius = finite_f1(cmd.get("radius"), 0.15, "radius")?;
                    let parse_r = |k: &str| -> Result<Option<[f32; 2]>, String> {
                        let Some(v) = cmd.get(k).filter(|v| !v.is_null()) else { return Ok(None); };
                        let a = v.as_array().filter(|a| a.len() >= 2).ok_or_else(|| format!("zone_set '{k}' expects [min, max]"))?;
                        let lo = a[0].as_f64().ok_or("range min must be number")? as f32;
                        let hi = a[1].as_f64().ok_or("range max must be number")? as f32;
                        Ok(Some([lo.min(hi), lo.max(hi)]))
                    };
                    let xr = parse_r("x_range")?;
                    let yr = parse_r("y_range")?;
                    let zr = parse_r("z_range")?;
                    if has_verts {
                        for item in cmd.get("verts").unwrap().as_array().unwrap() {
                            if let Some(i) = item.as_u64() {
                                if (i as usize) < nv { sel.push(i as u32); }
                            }
                        }
                    } else {
                        let matches_pt = |vp: Vec3| -> bool {
                            if let Some(b0) = box_min {
                                if vp.x < b0[0] || vp.y < b0[1] || vp.z < b0[2] { return false; }
                            }
                            if let Some(b1) = box_max {
                                if vp.x > b1[0] || vp.y > b1[1] || vp.z > b1[2] { return false; }
                            }
                            if let Some(c) = center {
                                if vp.dist(Vec3::from_arr(c)) > radius { return false; }
                            }
                            if let Some([lo, hi]) = xr { if vp.x < lo || vp.x > hi { return false; } }
                            if let Some([lo, hi]) = yr { if vp.y < lo || vp.y > hi { return false; } }
                            if let Some([lo, hi]) = zr { if vp.z < lo || vp.z > hi { return false; } }
                            true
                        };
                        for (vi, &vp) in p.mesh.positions.iter().enumerate() {
                            if matches_pt(vp) { sel.push(vi as u32); }
                            if let Some(ax) = sym_ax {
                                if matches_pt(vp.mirror_axis(ax)) { ssel.push(vi as u32); }
                            }
                        }
                    }
                }
                (nv, sel, ssel)
            };
            state.push_undo(&format!("zone_set:{part_name}:{zone_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            let apply_zone = |zones: &mut std::collections::BTreeMap<String, Vec<u32>>, zname: &str, ids: &[u32]| -> usize {
                match mode.as_str() {
                    "clear" => { zones.remove(zname); 0 }
                    "add" => {
                        let e = zones.entry(zname.to_string()).or_default();
                        e.extend_from_slice(ids);
                        e.sort_unstable();
                        e.dedup();
                        e.len()
                    }
                    "remove" => {
                        let rem: std::collections::HashSet<u32> = ids.iter().copied().collect();
                        if let Some(e) = zones.get_mut(zname) {
                            e.retain(|v| !rem.contains(v));
                            let len = e.len();
                            if len == 0 { zones.remove(zname); }
                            len
                        } else { 0 }
                    }
                    _ => {
                        let mut v = ids.to_vec();
                        v.sort_unstable();
                        v.dedup();
                        let len = v.len();
                        if len == 0 { zones.remove(zname); } else { zones.insert(zname.to_string(), v); }
                        len
                    }
                }
            };
            let cnt = apply_zone(&mut p.mesh.zones, &zone_name, &selected);
            let mut sym_zone_out: Option<String> = None;
            if let Some(ax) = sym_ax {
                if !sym_selected.is_empty() || mode == "clear" {
                    let target_sym = if ax == 'x' {
                        crate::rig::swap_lr_bone_name(&zone_name).unwrap_or_else(|| zone_name.clone())
                    } else {
                        zone_name.clone()
                    };
                    if target_sym == zone_name {
                        let mut merged = selected.clone();
                        merged.extend_from_slice(&sym_selected);
                        let _ = apply_zone(&mut p.mesh.zones, &zone_name, &merged);
                    } else {
                        let _ = apply_zone(&mut p.mesh.zones, &target_sym, &sym_selected);
                        sym_zone_out = Some(target_sym);
                    }
                }
            }
            let final_cnt = p.mesh.zones.get(&zone_name).map(|v| v.len()).unwrap_or(cnt);
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "zone_set", "part": part_name, "zone": zone_name,
                    "sym_zone": sym_zone_out, "mode": mode, "zone_verts": final_cnt, "total_verts": nv,
                    "zone_count": p.mesh.zones.len(), "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "zone_from_bones" => {
            let part_name = s1(cmd.get("part"), "");
            let min_w = finite_f1(cmd.get("min_weight"), 0.25, "min_weight")?;
            let clear_ex = b1(cmd.get("clear_existing").or_else(|| cmd.get("clear")), false);
            let rig_clone = state.scene.rig.clone().ok_or("no rig in scene; call rig_template first")?;
            {
                let chk = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
            }
            let mut work = state.scene.parts.get(part_name).unwrap().mesh.clone();
            let summary = crate::aaa_modeling::populate_zones_from_bones(&mut work, &rig_clone, min_w, clear_ex)?;
            state.push_undo(&format!("zone_from_bones:{part_name}"));
            state.scene.parts.get_mut(part_name).unwrap().mesh = work;
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "zone_from_bones", "part": part_name,
                    "zones_created": summary.len(), "zones": summary, "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "zone_list" => {
            let part_name = s1(cmd.get("part"), "");
            let p = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
            let mut zones_json = serde_json::Map::new();
            for (zn, vs) in &p.mesh.zones {
                let mut zbb = crate::math::Aabb::empty();
                for &vi in vs {
                    if let Some(&vp) = p.mesh.positions.get(vi as usize) { zbb.expand(vp); }
                }
                zones_json.insert(zn.clone(), json!({
                    "verts": vs.len(),
                    "min": if zbb.is_valid() { [round3(zbb.min.x), round3(zbb.min.y), round3(zbb.min.z)] } else { [0.0; 3] },
                    "max": if zbb.is_valid() { [round3(zbb.max.x), round3(zbb.max.y), round3(zbb.max.z)] } else { [0.0; 3] },
                    "center": if zbb.is_valid() { let c = zbb.center(); [round3(c.x), round3(c.y), round3(c.z)] } else { [0.0; 3] },
                }));
            }
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "zone_list", "part": part_name,
                    "zone_count": zones_json.len(), "zones": zones_json, "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "sculpt_curve" => {
            let part_name = s1(cmd.get("part"), "");
            let pts_arr = cmd.get("points").or_else(|| cmd.get("pts")).and_then(|v| v.as_array())
                .ok_or("sculpt_curve requires 'points': [[x,y,z], ...]")?;
            let mut pts = Vec::with_capacity(pts_arr.len());
            for (i, item) in pts_arr.iter().enumerate() {
                pts.push(Vec3::from_arr(f3_strict(Some(item), [0.0; 3], &format!("points[{i}]"), false)?));
            }
            let mode = crate::aaa_modeling::CurveSculptMode::from_str(s1(cmd.get("mode"), "crease_clean"))?;
            let width_m = finite_f1(cmd.get("width_m").or_else(|| cmd.get("width")), 0.015, "width_m")?;
            let depth_m = finite_f1(cmd.get("depth_m").or_else(|| cmd.get("depth")).or_else(|| cmd.get("height_m")), 0.005, "depth_m")?;
            let snap = b1(cmd.get("snap_to_surface").or_else(|| cmd.get("snap")), true);
            let taper = b1(cmd.get("taper_ends"), true);
            let samples = pos_usize_arg(cmd.get("samples"), 48, "samples")?.clamp(8, 256);
            let pinch = finite_f1(cmd.get("pinch"), 0.2, "pinch")?;
            let sym = cmd.get("sym").and_then(|v| v.as_str()).and_then(|s| s.chars().next()).and_then(|c| {
                let lc = c.to_ascii_lowercase();
                if matches!(lc, 'x' | 'y' | 'z') { Some(lc) } else { None }
            });
            let mut work = {
                let chk = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
                chk.mesh.clone()
            };
            let zw = parse_zone_weights_opt(&work, cmd)?;
            let changed = crate::aaa_modeling::sculpt_curve_mesh(
                &mut work, &pts, mode, width_m, depth_m, snap, taper, samples, pinch, sym, zw.as_deref()
            )?;
            state.push_undo(&format!("sculpt_curve:{part_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            p.mesh = work;
            p.lattice = None;
            let resp = json!({
                "ok": true, "cmd": "sculpt_curve", "part": part_name,
                "mode": s1(cmd.get("mode"), "crease_clean"), "changed_verts": changed, "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "deform_arap" => {
            let part_name = s1(cmd.get("part"), "");
            let h_arr = cmd.get("handles").and_then(|v| v.as_array())
                .ok_or("deform_arap requires 'handles': [{pos, target|delta, rot_deg?, radius?, fixed?}, ...]")?;
            let mut handles = Vec::with_capacity(h_arr.len());
            for (i, hv) in h_arr.iter().enumerate() {
                let obj = hv.as_object().ok_or_else(|| format!("handles[{i}] must be an object"))?;
                let pos = Vec3::from_arr(f3_strict(obj.get("pos"), [0.0; 3], &format!("handles[{i}].pos"), false)?);
                let fixed = b1(obj.get("fixed"), false);
                let target = if let Some(tv) = obj.get("target").filter(|v| !v.is_null()) {
                    Vec3::from_arr(f3_strict(Some(tv), pos.to_arr(), &format!("handles[{i}].target"), false)?)
                } else if let Some(dv) = obj.get("delta").filter(|v| !v.is_null()) {
                    pos + Vec3::from_arr(f3_strict(Some(dv), [0.0; 3], &format!("handles[{i}].delta"), false)?)
                } else {
                    pos
                };
                let rot_deg = Vec3::from_arr(f3_strict(
                    obj.get("rot_deg").or_else(|| obj.get("rotate_deg")).or_else(|| obj.get("rot")),
                    [0.0; 3], &format!("handles[{i}].rot_deg"), false
                )?);
                let radius = finite_f1(obj.get("radius"), 0.14, &format!("handles[{i}].radius"))?.max(1e-3);
                handles.push(crate::aaa_modeling::ArapHandle { pos, target, rot_deg, radius, fixed });
            }
            let iters = pos_usize_arg(cmd.get("iterations").or_else(|| cmd.get("iters")), 6, "iterations")?.clamp(1, 20);
            let rigidity = finite_f1(cmd.get("rigidity"), 0.85, "rigidity")?;
            let sym = cmd.get("sym").and_then(|v| v.as_str()).and_then(|s| s.chars().next()).and_then(|c| {
                let lc = c.to_ascii_lowercase();
                if matches!(lc, 'x' | 'y' | 'z') { Some(lc) } else { None }
            });
            let mut work = {
                let chk = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
                chk.mesh.clone()
            };
            let zw = parse_zone_weights_opt(&work, cmd)?;
            let changed = crate::aaa_modeling::deform_arap_mesh(&mut work, &handles, iters, rigidity, sym, zw.as_deref())?;
            state.push_undo(&format!("deform_arap:{part_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            p.mesh = work;
            p.lattice = None;
            let mut resp = json!({
                "ok": true, "cmd": "deform_arap", "part": part_name,
                "handles": handles.len(), "changed_verts": changed, "op_ms": ms(t0)
            });
            attach_bbox(&mut resp, &p.mesh);
            attach_optional_render(state, cmd, resp, false, true)
        }
        "subdivide_zone" => {
            let part_name = s1(cmd.get("part"), "");
            let levels = pos_usize_arg(cmd.get("levels"), 1, "levels")?.clamp(1, 2);
            let smooth = b1(cmd.get("smooth"), true);
            let zone_spec_opt: Option<String> = if let Some(zs) = cmd.get("zone").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
                Some(zs.trim().to_string())
            } else if let Some(arr) = cmd.get("zones").and_then(|v| v.as_array()) {
                let joined: Vec<&str> = arr.iter().filter_map(|v| v.as_str()).collect();
                if joined.is_empty() { None } else { Some(joined.join(",")) }
            } else {
                None
            };
            let box_min = cmd.get("box_min").filter(|v| !v.is_null()).map(|v| f3_strict(Some(v), [-1e6; 3], "box_min", false)).transpose()?;
            let box_max = cmd.get("box_max").filter(|v| !v.is_null()).map(|v| f3_strict(Some(v), [1e6; 3], "box_max", false)).transpose()?;
            let center = cmd.get("center").or_else(|| cmd.get("pos")).filter(|v| !v.is_null()).map(|v| f3_strict(Some(v), [0.0; 3], "center", false)).transpose()?;
            let radius = finite_f1(cmd.get("radius"), 0.2, "radius")?;
            if zone_spec_opt.is_none() && box_min.is_none() && box_max.is_none() && center.is_none() {
                return Err("subdivide_zone requires 'zone'/'zones', 'box_min'+'box_max', or 'center'+'radius'".into());
            }
            let mut work = {
                let chk = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
                chk.mesh.clone()
            };
            let before_tris = work.indices.len();
            let mut split_total = 0usize;
            for _ in 0..levels {
                let z_mask = if let Some(ref zs) = zone_spec_opt {
                    Some(crate::aaa_modeling::build_zone_weight_mask(&work, zs, 0)?)
                } else {
                    None
                };
                let mut sel = vec![false; work.indices.len()];
                for (ti, &[a, b, c]) in work.indices.iter().enumerate() {
                    let hit = if let Some(ref zm) = z_mask {
                        zm[a as usize] > 0.5 || zm[b as usize] > 0.5 || zm[c as usize] > 0.5
                    } else {
                        let cen = (work.positions[a as usize] + work.positions[b as usize] + work.positions[c as usize]) * (1.0 / 3.0);
                        let mut ok = true;
                        if let Some(b0) = box_min { if cen.x < b0[0] || cen.y < b0[1] || cen.z < b0[2] { ok = false; } }
                        if let Some(b1) = box_max { if cen.x > b1[0] || cen.y > b1[1] || cen.z > b1[2] { ok = false; } }
                        if let Some(cc) = center { if cen.dist(Vec3::from_arr(cc)) > radius { ok = false; } }
                        ok
                    };
                    sel[ti] = hit;
                }
                split_total += crate::aaa_modeling::subdivide_selected_tris(&mut work, &sel, smooth)?;
            }
            state.push_undo(&format!("subdivide_zone:{part_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            p.mesh = work;
            p.lattice = None;
            p.handles.clear();
            let resp = json!({
                "ok": true, "cmd": "subdivide_zone", "part": part_name,
                "levels": levels, "selected_tris_split": split_total,
                "before_tris": before_tris, "after_tris": p.mesh.indices.len(),
                "verts": p.mesh.positions.len(), "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "fit_2d" => {
            let part_name = s1(cmd.get("part"), "");
            let mut landmarks = Vec::new();
            if let Some(lm_obj) = cmd.get("landmarks").and_then(|v| v.as_object()) {
                for (name, val) in lm_obj {
                    let obj = val.as_object().ok_or_else(|| format!("fit_2d landmark '{name}' must be an object"))?;
                    let src_hint = obj.get("src").or_else(|| obj.get("from")).filter(|v| !v.is_null())
                        .map(|v| f3_strict(Some(v), [0.0; 3], &format!("landmarks.{name}.src"), false).map(Vec3::from_arr))
                        .transpose()?;
                    let parse_p2 = |k: &str| -> Result<Option<[f32; 2]>, String> {
                        let Some(v) = obj.get(k).filter(|v| !v.is_null()) else { return Ok(None); };
                        let a = v.as_array().filter(|a| a.len() >= 2).ok_or_else(|| format!("landmarks.{name}.{k} expects [a, b]"))?;
                        let x = a[0].as_f64().ok_or("landmark coord must be number")? as f32;
                        let y = a[1].as_f64().ok_or("landmark coord must be number")? as f32;
                        if !x.is_finite() || !y.is_finite() { return Err("landmark coord must be finite".into()); }
                        Ok(Some([x, y]))
                    };
                    landmarks.push(crate::aaa_modeling::Landmark2D {
                        name: name.clone(),
                        src_hint,
                        front_xy: parse_p2("front")?,
                        side_zy: parse_p2("side")?,
                    });
                }
            }
            let front_sil = cmd.get("front_silhouette").filter(|v| !v.is_null()).map(|v| parse_pts2(Some(v))).transpose()?;
            let side_sil = cmd.get("side_silhouette").filter(|v| !v.is_null()).map(|v| parse_pts2(Some(v))).transpose()?;
            let preserve_details = finite_f1(cmd.get("preserve_details"), 0.85, "preserve_details")?;
            let strength = finite_f1(cmd.get("strength"), 1.0, "strength")?;
            let sym = cmd.get("sym").and_then(|v| v.as_str()).and_then(|s| s.chars().next()).and_then(|c| {
                let lc = c.to_ascii_lowercase();
                if matches!(lc, 'x' | 'y' | 'z') { Some(lc) } else { None }
            });
            let mut work = {
                let chk = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
                chk.mesh.clone()
            };
            let zw = parse_zone_weights_opt(&work, cmd)?;
            let mut report = crate::aaa_modeling::fit_2d_mesh(
                &mut work, &landmarks, front_sil.as_deref(), side_sil.as_deref(),
                preserve_details, strength, sym, zw.as_deref(),
            )?;
            state.push_undo(&format!("fit_2d:{part_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            p.mesh = work;
            p.lattice = None;
            report["ok"] = json!(true);
            report["cmd"] = json!("fit_2d");
            report["part"] = json!(part_name);
            attach_bbox(&mut report, &p.mesh);
            report["op_ms"] = json!(ms(t0));
            attach_optional_render(state, cmd, report, false, true)
        }
        "inflate_2d_shape" => {
            let name = s1(cmd.get("name").or_else(|| cmd.get("part")), "inflated_shape").trim().to_string();
            if name.is_empty() { return Err("inflate_2d_shape requires non-empty 'name'".into()); }
            if state.scene.parts.get(&name).map(|p| p.locked).unwrap_or(false) {
                return Err(format!("part '{name}' is locked"));
            }
            let canvas_name = cmd.get("mask_canvas").or_else(|| cmd.get("canvas")).or_else(|| cmd.get("tex"))
                .and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty());
            let poly_pts = cmd.get("points").or_else(|| cmd.get("pts")).filter(|v| !v.is_null())
                .map(|v| parse_pts2(Some(v))).transpose()?;
            let size_xy = match cmd.get("size") {
                Some(v) if v.is_array() => {
                    let a = v.as_array().unwrap();
                    let w = a.first().and_then(|x| x.as_f64()).unwrap_or(0.5) as f32;
                    let h = a.get(1).and_then(|x| x.as_f64()).unwrap_or(w as f64) as f32;
                    [w, h]
                }
                Some(v) if v.is_number() => { let s = v.as_f64().unwrap_or(0.5) as f32; [s, s] }
                _ => [finite_f1(cmd.get("width"), 0.5, "width")?, finite_f1(cmd.get("height"), 0.5, "height")?],
            };
            let thickness_m = finite_f1(cmd.get("thickness_m").or_else(|| cmd.get("thickness")), 0.02, "thickness_m")?;
            let profile = s1(cmd.get("profile"), "pillow");
            let res = pos_usize_arg(cmd.get("res"), 48, "res")?.clamp(16, 128);
            let relief_m = finite_f1(cmd.get("relief_m").or_else(|| cmd.get("relief")), 0.008, "relief_m")?;
            let bend_curve: Option<Vec<Vec3>> = if let Some(arr) = cmd.get("bend_curve").or_else(|| cmd.get("curve")).and_then(|v| v.as_array()) {
                let mut v = Vec::with_capacity(arr.len());
                for (i, item) in arr.iter().enumerate() {
                    v.push(Vec3::from_arr(f3_strict(Some(item), [0.0; 3], &format!("bend_curve[{i}]"), false)?));
                }
                Some(v)
            } else { None };
            let color = color_arg_strict(cmd.get("color"), [0.80, 0.78, 0.74], "color")?;
            let had_col = cmd.get("color").filter(|v| !v.is_null()).is_some();
            let canvas_opt = if let Some(cn) = canvas_name {
                Some(state.tex_canvases.get(cn).ok_or_else(|| format!("mask_canvas '{cn}' not found"))?.clone())
            } else { None };
            let mut mesh = crate::aaa_modeling::inflate_2d_shape_mesh(
                canvas_opt.as_deref(), poly_pts.as_deref(), size_xy, thickness_m, profile, res, relief_m, bend_curve.as_deref(), color,
            )?;
            mesh.flat_shading = b1(cmd.get("flat"), false);
            let (nv, nt) = (mesh.positions.len(), mesh.indices.len());
            let mut warnings: Vec<String> = Vec::new();
            state.push_undo(&format!("inflate_2d_shape:{name}"));
            insert_or_replace_part(state, &name, mesh, "inflate_2d", cmd, had_col, false, &mut warnings)?;
            let mut resp = json!({
                "ok": true, "cmd": "inflate_2d_shape", "part": name, "profile": profile,
                "verts": nv, "tris": nt, "op_ms": ms(t0)
            });
            if let Some(p) = state.scene.parts.get(&name) { attach_bbox(&mut resp, &p.mesh); }
            if !warnings.is_empty() { resp["warnings"] = json!(warnings); }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "hair_groom" | "fur_groom" => {
            let name = s1(cmd.get("name").or_else(|| cmd.get("part")), "hair_groom").trim().to_string();
            if name.is_empty() { return Err(format!("{action} requires non-empty 'name'")); }
            if state.scene.parts.get(&name).map(|p| p.locked).unwrap_or(false) {
                return Err(format!("part '{name}' is locked"));
            }
            let scalp_name = s1(cmd.get("scalp_part").or_else(|| cmd.get("scalp")).or_else(|| cmd.get("target")), "");
            let scalp_mesh = state.scene.parts.get(scalp_name)
                .ok_or_else(|| format!("scalp_part '{scalp_name}' not found"))?.mesh.clone();
            let scalp_zone = cmd.get("scalp_zone").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty());
            let g_arr = cmd.get("guides").and_then(|v| v.as_array())
                .ok_or("hair_groom requires 'guides': [{points: [[x,y,z],...], width?, clump?, layers?, curl?}, ...]")?;
            let mut guides = Vec::with_capacity(g_arr.len());
            for (gi, gv) in g_arr.iter().enumerate() {
                let obj = gv.as_object().ok_or_else(|| format!("guides[{gi}] must be an object"))?;
                let pa = obj.get("points").and_then(|v| v.as_array())
                    .ok_or_else(|| format!("guides[{gi}] requires 'points' array"))?;
                let mut pts = Vec::with_capacity(pa.len());
                for (pi, pv) in pa.iter().enumerate() {
                    pts.push(Vec3::from_arr(f3_strict(Some(pv), [0.0; 3], &format!("guides[{gi}].points[{pi}]"), false)?));
                }
                guides.push(crate::aaa_modeling::HairGuide {
                    points: pts,
                    width: finite_f1(obj.get("width"), 0.032, "guide.width")?,
                    clump: finite_f1(obj.get("clump"), 0.65, "guide.clump")?,
                    layers: nonneg_u32_arg(obj.get("layers"), 2, "guide.layers")?.clamp(1, 5),
                    curl: finite_f1(obj.get("curl"), 0.0, "guide.curl")?,
                });
            }
            let card_count = pos_usize_arg(cmd.get("card_count").or_else(|| cmd.get("count")), 96, "card_count")?.clamp(4, 1200);
            let use_tubes = s1(cmd.get("style"), "cards").trim().eq_ignore_ascii_case("tubes");
            let segs = pos_usize_arg(cmd.get("segments").or_else(|| cmd.get("segs")), 10, "segments")?.clamp(3, 24);
            let gravity = finite_f1(cmd.get("gravity"), 0.25, "gravity")?;
            let flyaways = finite_f1(cmd.get("flyaways"), 0.12, "flyaways")?;
            let seed = nonneg_u32_arg(cmd.get("seed"), 7, "seed")? as u64;
            let root_col = color_arg_strict(cmd.get("root_color").or_else(|| cmd.get("color")), [0.16, 0.10, 0.07], "color")?;
            let tip_col = color_arg_strict(cmd.get("tip_color").or_else(|| cmd.get("color")), [0.28, 0.18, 0.12], "tip_color")?;
            let had_col = cmd.get("color").or_else(|| cmd.get("root_color")).filter(|v| !v.is_null()).is_some();
            let (mesh, strands) = crate::aaa_modeling::build_hair_groom_mesh(
                &scalp_mesh, scalp_zone, &guides, card_count, use_tubes, segs, gravity, flyaways, seed, root_col, tip_col,
            )?;
            let (nv, nt) = (mesh.positions.len(), mesh.indices.len());
            let mut warnings: Vec<String> = Vec::new();
            state.push_undo(&format!("{action}:{name}"));
            insert_or_replace_part(state, &name, mesh, action, cmd, had_col, true, &mut warnings)?;
            if let Some(tc) = cmd.get("texture_canvas").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty()) {
                apply_tex_to_part_inline(state, &name, tc, None, had_col)?;
            }
            let mut rig_transferred = false;
            if b1(cmd.get("transfer_rig"), false) && state.scene.rig.is_some() {
                let k = (nonneg_u32_arg(cmd.get("k"), 6, "k")? as usize).clamp(1, 16);
                let si = (nonneg_u32_arg(cmd.get("smooth_iters"), 2, "smooth_iters")? as usize).min(8);
                if let Err(e) = crate::rig::transfer_skin_weights(&mut state.scene, &[name.clone()], &[scalp_name.to_string()], k, si, None) {
                    warnings.push(format!("transfer_rig skipped: {e}"));
                } else {
                    rig_transferred = true;
                }
            }
            let mut resp = json!({
                "ok": true, "cmd": action, "part": name, "scalp_part": scalp_name,
                "strands": strands, "style": if use_tubes { "tubes" } else { "cards" },
                "verts": nv, "tris": nt, "rig_transferred": rig_transferred, "op_ms": ms(t0)
            });
            if let Some(p) = state.scene.parts.get(&name) { attach_bbox(&mut resp, &p.mesh); }
            if !warnings.is_empty() { resp["warnings"] = json!(warnings); }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "cloth_fit" | "cloth_drape" => {
            let part_name = s1(cmd.get("part"), "");
            let mut target_names: Vec<String> = Vec::new();
            if let Some(t) = cmd.get("target").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty()) {
                target_names.push(t.to_string());
            }
            if let Some(arr) = cmd.get("targets").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(s) = item.as_str().map(|s| s.trim()).filter(|s| !s.is_empty()) {
                        if !target_names.iter().any(|x| x == s) { target_names.push(s.to_string()); }
                    }
                }
            }
            if target_names.is_empty() {
                return Err(format!("{action} requires 'target' (or 'targets' array)"));
            }
            let mut target_merged = crate::mesh::Mesh::new();
            for tn in &target_names {
                let tp = state.scene.parts.get(tn).ok_or_else(|| format!("target part '{tn}' not found"))?;
                target_merged.merge(&tp.mesh);
            }
            let offset_mm = finite_f1(cmd.get("offset_mm").or_else(|| cmd.get("offset")), 3.5, "offset_mm")?;
            let stiffness = finite_f1(cmd.get("stiffness"), 0.5, "stiffness")?;
            let drape_steps = nonneg_u32_arg(cmd.get("drape_steps").or_else(|| cmd.get("steps")), 24, "drape_steps")? as usize;
            let gravity = finite_f1(cmd.get("gravity"), 0.008, "gravity")?;
            let pin_zone = cmd.get("pin_zone").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty());
            let pin_top_pct = finite_f1(cmd.get("pin_top_pct"), 0.12, "pin_top_pct")?;
            let mut work = {
                let chk = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
                chk.mesh.clone()
            };
            let mut report = crate::aaa_modeling::cloth_fit_mesh(
                &mut work, &target_merged, offset_mm, stiffness, drape_steps, gravity, pin_zone, pin_top_pct,
            )?;
            let mut warnings: Vec<String> = Vec::new();
            state.push_undo(&format!("{action}:{part_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            p.mesh = work;
            p.lattice = None;
            let mut rig_transferred = false;
            if b1(cmd.get("transfer_rig"), false) && state.scene.rig.is_some() {
                let k = (nonneg_u32_arg(cmd.get("k"), 6, "k")? as usize).clamp(1, 16);
                let si = (nonneg_u32_arg(cmd.get("smooth_iters"), 2, "smooth_iters")? as usize).min(8);
                if let Err(e) = crate::rig::transfer_skin_weights(&mut state.scene, &[part_name.to_string()], &target_names, k, si, None) {
                    warnings.push(format!("transfer_rig skipped: {e}"));
                } else {
                    rig_transferred = true;
                }
            }
            report["ok"] = json!(true);
            report["cmd"] = json!(action);
            report["part"] = json!(part_name);
            report["targets"] = json!(target_names);
            report["rig_transferred"] = json!(rig_transferred);
            if let Some(p) = state.scene.parts.get(part_name) { attach_bbox(&mut report, &p.mesh); }
            if !warnings.is_empty() { report["warnings"] = json!(warnings); }
            report["op_ms"] = json!(ms(t0));
            attach_optional_render(state, cmd, report, false, true)
        }

        // ==================== v7.0 PBR MATERIALS, AAA MODELING, MORPHS, RIGGING & ANIMATION ====================
        "set_material" | "material" | "mat" => {
            let wildcard = matches!(cmd.get("part").and_then(|v| v.as_str()), Some("all" | "*"))
                || cmd.get("group").and_then(|v| v.as_str()).map(|s| !s.is_empty()).unwrap_or(false);
            let targets = match resolve_target_parts(state, cmd) {
                Ok(t) => t,
                Err(_) if wildcard => {
                    return Ok(ExecResult { json: json!({ "ok": true, "cmd": "set_material", "affected": 0, "op_ms": ms(t0) }), png_bytes: None });
                }
                Err(e) => return Err(e),
            };
            let mat_ref_opt = cmd.get("material").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty());
            let mut pal_mat_opt: Option<(crate::scene::Material, Option<[f32; 3]>, Option<String>)> = None;
            let mut preset_opt = cmd.get("preset").or_else(|| cmd.get("type")).and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty());
            if let Some(mref) = mat_ref_opt {
                if let Some(pm) = state.scene.materials.get(mref).cloned() {
                    pal_mat_opt = Some((pm, state.scene.material_colors.get(mref).copied(), state.scene.material_tex.get(mref).cloned()));
                } else if crate::scene::Material::is_valid_preset(mref) {
                    preset_opt = Some(mref);
                } else {
                    return Err(format!("unknown material '{mref}': define with define_material() or use a built-in preset"));
                }
            }
            if let Some(pr) = preset_opt {
                if !crate::scene::Material::is_valid_preset(pr) {
                    return Err(format!(
                        "unknown material preset '{pr}'; valid presets include: matte, metal, iron, steel, silver, chrome, gold, brass, bronze, copper, brushed_metal, car_paint, carbon_fiber, fabric, silk, satin, fur, leather, skin, realistic_skin, wax, marble, jade, hair, plastic, porcelain, rubber, wood, stone, rock, concrete, asphalt, brick, foliage, glass, water, gem, eye, emissive"
                    ));
                }
            }
            let explicit_col = if let Some(cv) = cmd.get("color").filter(|v| !v.is_null()) {
                Some(color_arg_strict(Some(cv), [0.8, 0.8, 0.8], "color")?)
            } else {
                None
            };
            let explicit_sss_col = if let Some(sv) = cmd.get("subsurface_color").or_else(|| cmd.get("sss_color")).filter(|v| !v.is_null()) {
                Some(color_arg_strict(Some(sv), [0.92, 0.34, 0.22], "subsurface_color")?)
            } else {
                None
            };
            let explicit_aniso = if let Some(av) = cmd.get("anisotropy").or_else(|| cmd.get("aniso")).filter(|v| !v.is_null()) {
                Some(finite_f1(Some(av), 0.0, "anisotropy")?)
            } else {
                None
            };
            let explicit_aniso_rot = if let Some(rv) = cmd.get("anisotropy_rotation").or_else(|| cmd.get("aniso_rot")).filter(|v| !v.is_null()) {
                Some(finite_f1(Some(rv), 0.0, "anisotropy_rotation")?)
            } else {
                None
            };
            if let Some(bt) = cmd.get("bump_type").and_then(|x| x.as_str()) {
                if !is_valid_bump_type(bt) {
                    return Err(format!("unknown bump_type '{bt}'; valid: none, rock, stone, bark, wood, wood_grain, concrete, asphalt, brick, scales, leather, leather_grain, fabric, fabric_weave, skin_pores, water_ripples, carbon_fiber, brushed_metal"));
                }
            }
            let use_preset_col = b1(cmd.get("use_preset_color"), false);
            let explicit_tex_opt = cmd.get("tex").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty()).map(|s| s.to_string());
            state.push_undo(&format!("set_material:{}", targets.len()));
            let mut applied_sample = crate::scene::Material::default();
            for tn in &targets {
                let p = state.scene.parts.get_mut(tn).unwrap();
                if let Some(c) = explicit_col {
                    p.mesh.set_color(c);
                } else if let Some((_, Some(pc), _)) = &pal_mat_opt {
                    p.mesh.set_color(*pc);
                } else if use_preset_col {
                    if let Some(pr) = preset_opt {
                        if let Some(pc) = crate::scene::Material::preset_default_color(pr) {
                            p.mesh.set_color(pc);
                        }
                    }
                }
                let clear_tex = b1(cmd.get("clear_textures"), false);
                let mut m = if let Some((ref pm_base, _, _)) = pal_mat_opt {
                    let mut pm = pm_base.clone();
                    if !clear_tex && pm.albedo_tex.is_none() {
                        pm.albedo_tex = p.material.albedo_tex.clone();
                        pm.mr_tex = p.material.mr_tex.clone();
                        pm.normal_tex = p.material.normal_tex.clone();
                        pm.emissive_tex = p.material.emissive_tex.clone();
                    }
                    pm
                } else if let Some(pr) = preset_opt {
                    let mut pm = crate::scene::Material::from_preset(pr);
                    let is_em_preset = matches!(pr.trim().to_ascii_lowercase().as_str(), "emissive" | "glow" | "neon");
                    // Preserve imported/authored PBR textures on preset change unless caller explicitly passes clear_textures=true!
                    if !clear_tex {
                        pm.albedo_tex = p.material.albedo_tex.clone();
                        pm.mr_tex = p.material.mr_tex.clone();
                        pm.normal_tex = p.material.normal_tex.clone();
                        pm.emissive_tex = p.material.emissive_tex.clone();
                        if p.material.albedo_tex.is_some() {
                            pm.alpha_mode = p.material.alpha_mode.clone();
                            pm.alpha_cutoff = p.material.alpha_cutoff;
                        }
                        // When an ORM metallicRoughness texture is attached, preserve its scalar multipliers
                        // (typically 1.0 from tex_apply) so preset scalars never accidentally double-multiply roughness or zero metallic!
                        if pm.mr_tex.is_some() {
                            pm.roughness = p.material.roughness;
                            pm.metallic = p.material.metallic;
                        }
                        if pm.emissive_tex.is_some() && !is_em_preset && cmd.get("emissive").is_none() {
                            pm.emissive = p.material.emissive;
                            pm.emissive_strength = p.material.emissive_strength;
                        }
                    }
                    // B5: When preset is emissive/glow/neon and no explicit `emissive` color was passed, inherit part's vertex color!
                    if is_em_preset && cmd.get("emissive").is_none() && !p.mesh.colors.is_empty() {
                        let mut avg = [0.0f32; 3];
                        for c in &p.mesh.colors { avg[0] += c[0]; avg[1] += c[1]; avg[2] += c[2]; }
                        let inv = 1.0 / p.mesh.colors.len() as f32;
                        avg[0] *= inv; avg[1] *= inv; avg[2] *= inv;
                        if avg[0].max(avg[1]).max(avg[2]) > 0.04 {
                            pm.emissive = avg;
                        }
                    }
                    pm
                } else {
                    p.material.clone()
                };
                if let Some(v) = cmd.get("metallic").and_then(|x| x.as_f64()) { m.metallic = (v as f32).clamp(0.0, 1.0); }
                if clear_tex { m.clear_textures(); }
                if let Some(v) = cmd.get("roughness").and_then(|x| x.as_f64()) { m.roughness = (v as f32).clamp(0.02, 1.0); }
                if let Some(v) = cmd.get("opacity").and_then(|x| x.as_f64()) { m.opacity = (v as f32).clamp(0.02, 1.0); }
                if let Some(v) = cmd.get("ior").and_then(|x| x.as_f64()) { m.ior = (v as f32).clamp(1.0, 2.6); }
                if let Some(v) = cmd.get("clearcoat").and_then(|x| x.as_f64()) { m.clearcoat = (v as f32).clamp(0.0, 1.0); }
                if let Some(v) = cmd.get("clearcoat_roughness").and_then(|x| x.as_f64()) { m.clearcoat_roughness = (v as f32).clamp(0.02, 0.9); }
                if let Some(v) = cmd.get("subsurface").and_then(|x| x.as_f64()) { m.subsurface = (v as f32).clamp(0.0, 1.0); }
                if let Some(sc) = explicit_sss_col { m.subsurface_color = sc; }
                if let Some(av) = explicit_aniso { m.anisotropy = av.clamp(-0.95, 0.95); }
                if let Some(rv) = explicit_aniso_rot { m.anisotropy_rotation = rv.rem_euclid(360.0); }
                if let Some(v) = cmd.get("sheen").and_then(|x| x.as_f64()) { m.sheen = (v as f32).clamp(0.0, 1.0); }
                if let Some(v) = cmd.get("emissive_strength").and_then(|x| x.as_f64()) { m.emissive_strength = (v as f32).max(0.0); }
                if let Some(ev) = cmd.get("emissive") {
                    if let Some(arr) = ev.as_array() {
                        if arr.len() >= 3 {
                            let r = arr[0].as_f64().unwrap_or(1.0) as f32;
                            let g = arr[1].as_f64().unwrap_or(1.0) as f32;
                            let b = arr[2].as_f64().unwrap_or(1.0) as f32;
                            let mx = r.max(g).max(b);
                            if mx > 16.0 {
                                // 0..255 sRGB triplet
                                m.emissive = [(r / 255.0).clamp(0.0, 1.0), (g / 255.0).clamp(0.0, 1.0), (b / 255.0).clamp(0.0, 1.0)];
                            } else if mx > 1.0 {
                                // HDR linear intensity array e.g. [4.0, 2.0, 0.0] -> split into unit color + emissive_strength!
                                m.emissive = [(r / mx).clamp(0.0, 1.0), (g / mx).clamp(0.0, 1.0), (b / mx).clamp(0.0, 1.0)];
                                if cmd.get("emissive_strength").is_none() {
                                    m.emissive_strength = mx;
                                }
                            } else {
                                m.emissive = [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)];
                            }
                        }
                    } else {
                        m.emissive = color_arg_strict(Some(ev), [1.0, 1.0, 1.0], "emissive")?;
                    }
                    if cmd.get("emissive_strength").is_none() && m.emissive_strength <= 0.0 {
                        m.emissive_strength = 1.5;
                    }
                }
                if let Some(bt) = cmd.get("bump_type").and_then(|x| x.as_str()) {
                    if !is_valid_bump_type(bt) {
                        return Err(format!("unknown bump_type '{bt}'; valid: none, rock, stone, bark, wood, wood_grain, concrete, asphalt, brick, scales, leather, leather_grain, fabric, fabric_weave, skin_pores, water_ripples, carbon_fiber, brushed_metal"));
                    }
                    m.bump_type = if bt.eq_ignore_ascii_case("none") { String::new() } else { bt.to_ascii_lowercase() };
                    if !m.bump_type.is_empty() && cmd.get("bump_strength").is_none() && m.bump_strength <= 1e-4 {
                        m.bump_strength = 0.28;
                    }
                }
                if let Some(v) = cmd.get("bump_scale").and_then(|x| x.as_f64()) { m.bump_scale = (v as f32).max(0.1); }
                if let Some(v) = cmd.get("bump_strength").and_then(|x| x.as_f64()) { m.bump_strength = (v as f32).clamp(0.0, 1.5); }
                if let Some(v) = cmd.get("normal_scale").and_then(|x| x.as_f64()) { m.normal_scale = (v as f32).clamp(0.0, 4.0); }
                if let Some(v) = cmd.get("roughness_var").and_then(|x| x.as_f64()) { m.roughness_var = (v as f32).clamp(0.0, 0.5); }
                if let Some(ds) = cmd.get("double_sided").and_then(|x| x.as_bool()) { m.double_sided = ds; }
                applied_sample = m.clone();
                p.material = m;
            }
            let tex_to_bind = explicit_tex_opt.or_else(|| pal_mat_opt.as_ref().and_then(|(_, _, t)| t.clone()));
            if let Some(ref tname) = tex_to_bind {
                for tn in &targets {
                    apply_tex_to_part_inline(state, tn, tname, None, explicit_col.is_some())?;
                }
                if let Some(p) = targets.first().and_then(|tn| state.scene.parts.get(tn)) {
                    applied_sample = p.material.clone();
                }
            }
            let mut warnings: Vec<String> = Vec::new();
            if let Some(rv) = cmd.get("roughness").and_then(|x| x.as_f64()) {
                if rv < 0.99 && !b1(cmd.get("clear_textures"), false) && applied_sample.mr_tex.is_some() {
                    warnings.push(format!(
                        "roughness={rv:.2} multiplies the attached ORM roughness map (effective = map * {rv:.2}); omit roughness or pass 1.0 to use the painted map directly"
                    ));
                }
            }
            let mut check_clamp = |k: &str, lo: f64, hi: f64| {
                if let Some(v) = cmd.get(k).and_then(|x| x.as_f64()) {
                    if v < lo || v > hi {
                        warnings.push(format!("{k} clamped from {v} to {} (limit {lo}..{hi})", v.clamp(lo, hi)));
                    }
                }
            };
            check_clamp("metallic", 0.0, 1.0);
            check_clamp("roughness", 0.02, 1.0);
            check_clamp("opacity", 0.02, 1.0);
            check_clamp("ior", 1.0, 2.6);
            check_clamp("clearcoat", 0.0, 1.0);
            check_clamp("clearcoat_roughness", 0.02, 0.9);
            check_clamp("subsurface", 0.0, 1.0);
            check_clamp("sheen", 0.0, 1.0);
            check_clamp("bump_strength", 0.0, 1.5);
            check_clamp("roughness_var", 0.0, 0.5);
            if let Some(av) = explicit_aniso {
                if av < -0.95 || av > 0.95 {
                    warnings.push(format!("anisotropy clamped from {av} to {} (limit -0.95..0.95)", av.clamp(-0.95, 0.95)));
                }
            }
            let resp = json!({
                "ok": true, "cmd": "set_material", "affected": targets.len(),
                "material": applied_sample, "warnings": warnings, "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, false)
        }
        "boolean" | "csg" => {
            let a_name = s1(cmd.get("part").or_else(|| cmd.get("a")), "");
            let b_name = s1(cmd.get("other").or_else(|| cmd.get("b")).or_else(|| cmd.get("target")), "");
            if a_name.is_empty() || b_name.is_empty() {
                return Err("boolean requires both 'part' and 'other'".into());
            }
            if a_name == b_name {
                return Err(format!("boolean requires two distinct parts (part and other cannot both be '{a_name}')"));
            }
            let op = s1(cmd.get("op"), "subtract");
            if !is_valid_boolean_op(op) {
                return Err(format!("unknown boolean op '{op}'; valid: union, subtract, intersect"));
            }
            let to_name = s1(cmd.get("to").or_else(|| cmd.get("out_part")), a_name).to_string();
            let req_res = pos_usize_arg(cmd.get("res"), 48, "res")?;
            let res = req_res.clamp(24, 192);
            let mut warnings: Vec<String> = Vec::new();
            if req_res < 24 || req_res > 192 {
                warnings.push(format!("boolean res clamped from {req_res} to {res} (limit 24..192)"));
            }
            let smooth_k = f1(cmd.get("smooth_k").or_else(|| cmd.get("blend")), 0.0);
            if smooth_k < 0.0 {
                return Err(format!("invalid boolean smooth_k {smooth_k}: must be >= 0"));
            }
            let keep_dense = b1(cmd.get("keep_dense"), false);
            let explicit_dec = cmd.get("decimate_tris").and_then(|v| v.as_u64()).map(|v| v as usize);
            let decimate_tris = match explicit_dec {
                Some(0) => None, // explicit 0 disables auto decimation
                Some(n) => Some(n),
                None if keep_dense => None,
                None => Some(usize::MAX), // sentinel: auto planar-safe simplify when raw voxel mesh > 4000 tris
            };
            let keep_other = b1(cmd.get("keep_other").or_else(|| cmd.get("keep")), false);

            let pa = state.scene.parts.get(a_name).ok_or_else(|| format!("part '{a_name}' not found"))?.clone();
            let pb = state.scene.parts.get(b_name).ok_or_else(|| format!("other part '{b_name}' not found"))?.clone();
            if pa.locked && to_name == a_name { return Err(format!("part '{a_name}' is locked")); }
            if pb.locked && !keep_other && b_name != to_name { return Err(format!("other part '{b_name}' is locked")); }
            if let Some(dst) = state.scene.parts.get(&to_name) {
                if dst.locked { return Err(format!("destination part '{to_name}' is locked")); }
            }

            let flat_out = b1(cmd.get("flat"), pa.mesh.flat_shading);
            // Always preserve source part's skin weights (even when outputting to a new part name!)
            let skin_snap = snapshot_part_skin(state, a_name);
            let rigid_bone_a = state.scene.rig.as_ref().and_then(|r| r.part_bindings.get(a_name).cloned());
            let mut out_mesh = crate::modeling::boolean_meshes(&pa.mesh, &pb.mesh, op, res, smooth_k, decimate_tris, flat_out)?;
            if cmd.get("color").is_some() { out_mesh.set_color(color_arg_strict(cmd.get("color"), [0.8, 0.8, 0.8], "color")?); }
            restore_part_skin(&mut out_mesh, skin_snap);

            state.push_undo(&format!("boolean:{op}:{to_name}"));
            let mut new_part = Part::new(&to_name, out_mesh, "boolean");
            new_part.material = pa.material.clone();
            if new_part.mesh.uvs.is_empty() && new_part.material.has_textures() {
                new_part.material.clear_textures();
                warnings.push("boolean rebuilt mesh topology without UVs and detached UV-dependent textures (re-run uv_unwrap if needed)".into());
            }
            new_part.group = s1(cmd.get("group"), &pa.group).to_string();
            let (nv, nt) = (new_part.mesh.positions.len(), new_part.mesh.indices.len());
            let mut new_part = new_part;
            track_active_module_part(state, &mut new_part);
            state.scene.parts.insert(to_name.clone(), new_part);
            if to_name != a_name {
                if let (Some(bn), Some(rig)) = (rigid_bone_a, &mut state.scene.rig) {
                    rig.part_bindings.insert(to_name.clone(), bn);
                }
            }
            if !keep_other && b_name != to_name {
                state.scene.parts.remove(b_name);
                if let Some(ref mut rig) = state.scene.rig {
                    rig.part_bindings.remove(b_name);
                    rig.floating_parts.retain(|n| n != b_name);
                }
            }
            let resp = json!({ "ok": true, "cmd": "boolean", "op": op, "part": to_name, "verts": nv, "tris": nt, "warnings": warnings, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "bevel" => {
            let targets = resolve_target_parts(state, cmd)?;
            let width = f1(cmd.get("width").or_else(|| cmd.get("amount")), 0.015);
            if !width.is_finite() || width <= 0.0 {
                return Err(format!("invalid bevel width {width}: must be > 0"));
            }
            let req_segs = pos_usize_arg(cmd.get("segments").or_else(|| cmd.get("segs")), 2, "segments")?;
            let segments = req_segs.min(4);
            let mut warnings: Vec<String> = Vec::new();
            if req_segs > 4 {
                warnings.push(format!("bevel segments clamped from {req_segs} to {segments} (limit 1..4)"));
            }
            let angle_deg = f1(cmd.get("angle_deg").or_else(|| cmd.get("angle")), 32.0);
            let clamp_overlap = b1(cmd.get("clamp_overlap"), true);
            const MAX_OP_TRIS: usize = 600_000;
            for tn in &targets {
                let chk = state.scene.parts.get(tn).unwrap();
                let est = chk.mesh.indices.len().saturating_mul(1 + segments * 2);
                if est > MAX_OP_TRIS {
                    return Err(format!(
                        "bevel(segments={segments}) on '{tn}' ({} tris) could exceed ~{est} triangles (safety limit {MAX_OP_TRIS}); decimate first or reduce segments",
                        chk.mesh.indices.len()
                    ));
                }
            }
            let mut staged: Vec<(String, crate::mesh::Mesh, bool, Value)> = Vec::with_capacity(targets.len());
            for tn in &targets {
                let skin_snap = snapshot_part_skin(state, tn);
                let pre_tex = state.scene.parts.get(tn).and_then(|p| p.material.albedo_tex.clone()).and_then(|k| state.scene.textures.get(&k).cloned());
                let mut src = state.scene.parts.get(tn).unwrap().mesh.clone();
                let had_uvs = !src.uvs.is_empty();
                let had_tex = state.scene.parts.get(tn).unwrap().material.has_textures();
                let had_morphs = !src.morph_targets.is_empty();
                if had_tex && src.uvs.len() == src.positions.len() {
                    if let Some(ref tex) = pre_tex {
                        crate::import::bake_tex_into_mesh(&mut src, tex);
                    }
                }
                let info = crate::modeling::bevel_mesh(&mut src, width, segments, angle_deg, clamp_overlap)?;
                restore_part_skin(&mut src, skin_snap);
                if (had_uvs && src.uvs.is_empty()) || (had_morphs && src.morph_targets.is_empty()) {
                    warnings.push(if had_tex {
                        format!("bevel on '{tn}' rebuilt topology without UVs; baked albedo texture to vertex colors and detached UV maps")
                    } else {
                        format!("bevel on '{tn}' changed mesh topology and cleared UVs/morph targets; re-run uv_unwrap / morph_save if needed")
                    });
                }
                staged.push((tn.clone(), src, had_tex, info));
            }
            state.push_undo(&format!("bevel:{}", targets.len()));
            let mut last_info = json!({ "ok": true, "cmd": "bevel" });
            let mut total_verts = 0usize;
            let mut total_tris = 0usize;
            for (tn, mesh, _, info) in staged {
                let p = state.scene.parts.get_mut(&tn).unwrap();
                p.mesh = mesh;
                if p.mesh.uvs.is_empty() && p.material.has_textures() {
                    p.material.clear_textures();
                }
                p.lattice = None;
                p.handles.clear();
                total_verts += p.mesh.positions.len();
                total_tris += p.mesh.indices.len();
                last_info = info;
            }
            last_info["part"] = json!(targets.first().cloned().unwrap_or_default());
            last_info["parts"] = json!(targets);
            last_info["verts"] = json!(total_verts);
            last_info["tris"] = json!(total_tris);
            last_info["warnings"] = json!(warnings);
            last_info["op_ms"] = json!(ms(t0));
            attach_optional_render(state, cmd, last_info, false, true)
        }
        "cut_mesh" | "tailor_cut" => {
            let src_name = s1(cmd.get("part"), "");
            let dst_opt = cmd.get("to").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty());
            let dst_name = dst_opt.unwrap_or(src_name).to_string();
            let overwrite = b1(cmd.get("overwrite"), state.active_module.is_some());
            let src_part = state.scene.parts.get(src_name).ok_or_else(|| format!("part '{src_name}' not found"))?.clone();
            if dst_opt.is_none() && src_part.locked {
                return Err(format!("part '{src_name}' is locked"));
            }
            if let Some(dn) = dst_opt {
                if let Some(existing) = state.scene.parts.get(dn) {
                    if !overwrite {
                        return Err(format!("target part '{dn}' already exists (pass overwrite=true to replace)"));
                    }
                    if existing.locked {
                        return Err(format!("target part '{dn}' is locked"));
                    }
                }
            }
            let opt_f = |k: &str| -> Result<Option<f32>, String> {
                match cmd.get(k) {
                    None | Some(Value::Null) => Ok(None),
                    Some(v) => {
                        let f = v.as_f64().ok_or_else(|| format!("cut_mesh '{k}' must be a number"))? as f32;
                        if !f.is_finite() { return Err(format!("cut_mesh '{k}' must be finite")); }
                        Ok(Some(f))
                    }
                }
            };
            let plane = if let Some(pa) = cmd.get("plane").and_then(|v| v.as_array()) {
                if pa.len() < 4 {
                    return Err("cut_mesh 'plane' must be [nx, ny, nz, d]".into());
                }
                let nx = pa[0].as_f64().ok_or("plane must contain numbers")? as f32;
                let ny = pa[1].as_f64().ok_or("plane must contain numbers")? as f32;
                let nz = pa[2].as_f64().ok_or("plane must contain numbers")? as f32;
                let d = pa[3].as_f64().ok_or("plane must contain numbers")? as f32;
                let nv = Vec3::new(nx, ny, nz);
                if !nv.is_finite() || !d.is_finite() || nv.len() < 1e-6 {
                    return Err("cut_mesh 'plane' normal must be non-zero finite".into());
                }
                let un = nv.norm();
                Some((un * d, un))
            } else if cmd.get("plane_point").filter(|v| !v.is_null()).is_some()
                || cmd.get("plane_normal").filter(|v| !v.is_null()).is_some()
            {
                let pt = Vec3::from_arr(f3(cmd.get("plane_point"), [0.0, 0.0, 0.0]));
                let nv = Vec3::from_arr(f3(cmd.get("plane_normal"), [0.0, 1.0, 0.0]));
                if !pt.is_finite() || !nv.is_finite() || nv.len() < 1e-6 {
                    return Err("cut_mesh 'plane_point' and 'plane_normal' must be finite (non-zero normal)".into());
                }
                Some((pt, nv.norm()))
            } else {
                None
            };
            let sphere = if let Some(r) = opt_f("sphere_radius")? {
                if r <= 1e-6 { return Err("cut_mesh 'sphere_radius' must be > 0".into()); }
                let c = Vec3::from_arr(f3(cmd.get("sphere_center"), [0.0, 0.0, 0.0]));
                if !c.is_finite() { return Err("cut_mesh 'sphere_center' must be finite".into()); }
                Some((c, r, b1(cmd.get("sphere_inside"), false)))
            } else {
                None
            };
            let cylinder = if let Some(r) = opt_f("cyl_radius")? {
                if r <= 1e-6 { return Err("cut_mesh 'cyl_radius' must be > 0".into()); }
                let c = Vec3::from_arr(f3(cmd.get("cyl_center"), [0.0, 0.0, 0.0]));
                if !c.is_finite() { return Err("cut_mesh 'cyl_center' must be finite".into()); }
                let ax = s1(cmd.get("cyl_axis"), "y").chars().next().unwrap_or('y');
                Some((c, r, ax, b1(cmd.get("cyl_inside"), true)))
            } else {
                None
            };
            let hem_color = if let Some(cv) = cmd.get("hem_color").filter(|v| !v.is_null()) {
                Some(color_arg_strict(Some(cv), [0.8, 0.8, 0.8], "hem_color")?)
            } else {
                None
            };
            let spec = crate::modeling::CutSpec {
                x_min: opt_f("x_min")?,
                x_max: opt_f("x_max")?,
                y_min: opt_f("y_min")?,
                y_max: opt_f("y_max")?,
                z_min: opt_f("z_min")?,
                z_max: opt_f("z_max")?,
                plane,
                sphere,
                cylinder,
                invert: b1(cmd.get("invert"), false),
                offset: opt_f("offset")?.unwrap_or(0.0),
                thickness: opt_f("thickness")?.unwrap_or(0.0),
                hem_radius: opt_f("hem_radius")?.unwrap_or(0.0).max(0.0),
                hem_sides: u1(cmd.get("hem_sides"), 8).clamp(4, 16) as u32,
                hem_color,
            };
            let hem_part_opt = cmd.get("hem_part").and_then(|v| v.as_str()).map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            if hem_part_opt.as_deref() == Some(dst_name.as_str()) {
                return Err(format!("cut_mesh 'hem_part' cannot be the same as target part '{dst_name}' (omit hem_part or pass hem_merge=true instead)"));
            }
            if let Some(ref hp) = hem_part_opt {
                if let Some(existing) = state.scene.parts.get(hp) {
                    if !overwrite {
                        return Err(format!("hem_part '{hp}' already exists (pass overwrite=true to replace)"));
                    }
                    if existing.locked {
                        return Err(format!("hem_part '{hp}' is locked"));
                    }
                }
            }
            let hem_merge = b1(cmd.get("hem_merge"), hem_part_opt.is_none());
            let mut cut_res = crate::modeling::cut_mesh_with_hem(&src_part.mesh, &spec)?;
            let mut emitted_hem_tris = 0usize;
            let mut emitted_hem_part: Option<String> = None;
            let mut warnings: Vec<String> = Vec::new();

            state.push_undo(&format!("cut_mesh:{dst_name}"));
            let mut new_part = src_part.clone();
            new_part.name = dst_name.clone();
            new_part.locked = false;
            new_part.lattice = None;
            new_part.handles.clear();
            if let Some(grp) = cmd.get("group").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty()) {
                new_part.group = grp.to_string();
            }
            if let Some(hm) = cut_res.hem_mesh.take() {
                let ht = hm.indices.len();
                if let Some(ref hp_name) = hem_part_opt {
                    let mut hp = Part::new(hp_name.clone(), hm, "hem");
                    hp.group = new_part.group.clone();
                    hp.material = new_part.material.clone();
                    hp.material.clear_textures();
                    track_active_module_part(state, &mut hp);
                    state.scene.parts.insert(hp_name.clone(), hp);
                    emitted_hem_tris = ht;
                    emitted_hem_part = Some(hp_name.clone());
                } else if hem_merge {
                    if new_part.material.has_textures() {
                        warnings.push("merged hem into a textured part (use hem_part='<name>' to keep hem untextured with its own color)".into());
                    }
                    cut_res.mesh.merge(&hm);
                    cut_res.mesh.compute_normals();
                    emitted_hem_tris = ht;
                }
            }
            new_part.mesh = cut_res.mesh;
            if new_part.mesh.uvs.is_empty() && new_part.material.has_textures() {
                new_part.material.clear_textures();
            }
            let out_verts = new_part.mesh.positions.len();
            let out_tris = new_part.mesh.indices.len();
            let mut resp = json!({
                "ok": true,
                "cmd": "cut_mesh",
                "part": dst_name,
                "verts": out_verts,
                "tris": out_tris,
                "cut_loops": cut_res.loop_count,
                "open_chains": cut_res.open_chain_count,
                "hem_tris": emitted_hem_tris,
                "hem_part": emitted_hem_part,
                "op_ms": ms(t0),
            });
            attach_bbox(&mut resp, &new_part.mesh);
            if let Some(ref mut am) = state.active_module {
                if new_part.group.is_empty() { new_part.group = am.group.clone(); }
                am.touched_parts.insert(dst_name.clone());
                if let Some(ref hp) = emitted_hem_part { am.touched_parts.insert(hp.clone()); }
            }
            state.scene.parts.insert(dst_name.clone(), new_part);
            if dst_name != src_name {
                if let Some(ref mut rig) = state.scene.rig {
                    if let Some(bn) = rig.part_bindings.get(src_name).cloned() {
                        rig.part_bindings.insert(dst_name.clone(), bn);
                    }
                }
            }
            if !warnings.is_empty() {
                resp["warnings"] = json!(warnings);
            }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "shell" | "solidify" => {
            let targets = resolve_target_parts(state, cmd)?;
            let thickness = f1(cmd.get("thickness"), 0.02);
            if !thickness.is_finite() || thickness.abs() < 1e-6 {
                return Err(format!("invalid shell thickness {thickness}: must be non-zero"));
            }
            let offset = f1(cmd.get("offset"), 0.0);
            let mut warnings: Vec<String> = Vec::new();
            let mut staged: Vec<(String, crate::mesh::Mesh)> = Vec::with_capacity(targets.len());
            for tn in &targets {
                let skin_snap = snapshot_part_skin(state, tn);
                let pre_tex = state.scene.parts.get(tn).and_then(|p| p.material.albedo_tex.clone()).and_then(|k| state.scene.textures.get(&k).cloned());
                let mut src = state.scene.parts.get(tn).unwrap().mesh.clone();
                let had_uvs = !src.uvs.is_empty();
                let had_tex = state.scene.parts.get(tn).unwrap().material.has_textures();
                let had_morphs = !src.morph_targets.is_empty();
                if had_tex && src.uvs.len() == src.positions.len() {
                    if let Some(ref tex) = pre_tex {
                        crate::import::bake_tex_into_mesh(&mut src, tex);
                    }
                }
                let open_edges = crate::modeling::count_open_edges(&src);
                let mut out_mesh = crate::modeling::shell_mesh(&src, thickness, offset)?;
                restore_part_skin(&mut out_mesh, skin_snap);
                if open_edges == 0 {
                    warnings.push(format!("part '{tn}' is already a closed solid (0 open edges); shell created an internal hollow cavity"));
                }
                if (had_uvs && out_mesh.uvs.is_empty()) || (had_morphs && out_mesh.morph_targets.is_empty()) {
                    warnings.push(if had_tex {
                        format!("shell on '{tn}' rebuilt topology without UVs; baked albedo texture to vertex colors and detached UV maps")
                    } else {
                        format!("shell on '{tn}' changed mesh topology and cleared UVs/morph targets; re-run uv_unwrap / morph_save if needed")
                    });
                }
                staged.push((tn.clone(), out_mesh));
            }
            state.push_undo(&format!("shell:{}", targets.len()));
            let mut total_verts = 0usize;
            let mut total_tris = 0usize;
            for (tn, out_mesh) in staged {
                let p = state.scene.parts.get_mut(&tn).unwrap();
                p.mesh = out_mesh;
                if p.mesh.uvs.is_empty() && p.material.has_textures() {
                    p.material.clear_textures();
                }
                p.lattice = None;
                p.handles.clear();
                total_verts += p.mesh.positions.len();
                total_tris += p.mesh.indices.len();
            }
            let resp = json!({
                "ok": true, "cmd": "shell", "part": targets.first().cloned().unwrap_or_default(), "parts": targets,
                "verts": total_verts, "tris": total_tris,
                "warnings": warnings, "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "inset_extrude" | "inset" | "extrude_faces" => {
            let name = s1(cmd.get("part"), "");
            let face_ids: Option<Vec<usize>> = cmd.get("faces").and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect());
            let dir_filter = cmd.get("dir").or_else(|| cmd.get("normal_dir")).map(|v| Vec3::from_arr(f3(Some(v), [0.0, 1.0, 0.0])));
            let angle_deg = f1(cmd.get("angle_deg").or_else(|| cmd.get("angle")), 35.0);
            let center_filter = cmd.get("center").or_else(|| cmd.get("pos")).map(|v| Vec3::from_arr(f3(Some(v), [0.0; 3])));
            let radius_filter = cmd.get("radius").and_then(|v| v.as_f64()).map(|v| v as f32);
            let inset = f1(cmd.get("inset"), 0.15);
            if !inset.is_finite() || inset < 0.0 || inset >= 1.0 {
                return Err(format!("invalid inset {inset}: must be in [0.0, 1.0)"));
            }
            let extrude = f1(cmd.get("extrude").or_else(|| cmd.get("depth")), 0.04);
            let individual = b1(cmd.get("individual"), false);
            {
                let chk = state.scene.parts.get(name).ok_or_else(|| format!("part '{name}' not found"))?;
                if chk.locked { return Err(format!("part '{name}' is locked")); }
            }
            let skin_snap = snapshot_part_skin(state, name);
            let pre_tex = state.scene.parts.get(name).and_then(|p| p.material.albedo_tex.clone()).and_then(|k| state.scene.textures.get(&k).cloned());
            let mut src = state.scene.parts.get(name).unwrap().mesh.clone();
            let had_tex = state.scene.parts.get(name).unwrap().material.has_textures();
            if had_tex && src.uvs.len() == src.positions.len() {
                if let Some(ref tex) = pre_tex {
                    crate::import::bake_tex_into_mesh(&mut src, tex);
                }
            }
            let (mut out_mesh, sel_cnt) = crate::modeling::inset_extrude_faces(
                &src, face_ids.as_deref(), dir_filter, angle_deg, center_filter, radius_filter, inset, extrude, individual
            )?;
            restore_part_skin(&mut out_mesh, skin_snap);
            state.push_undo(&format!("inset_extrude:{name}"));
            let p = state.scene.parts.get_mut(name).unwrap();
            p.mesh = out_mesh;
            let mut warnings: Vec<String> = Vec::new();
            if had_tex && p.mesh.uvs.len() != p.mesh.positions.len() {
                p.material.clear_textures();
                warnings.push("inset_extrude rebuilt topology without UVs; baked albedo texture to vertex colors and detached UV maps".into());
            }
            p.lattice = None;
            p.handles.clear();
            let mut resp = json!({
                "ok": true, "cmd": "inset_extrude", "part": name,
                "selected_faces": sel_cnt, "verts": p.mesh.positions.len(), "tris": p.mesh.indices.len(),
                "op_ms": ms(t0)
            });
            if !warnings.is_empty() { resp["warnings"] = json!(warnings); }
            attach_optional_render(state, cmd, resp, false, true)
        }
        "array" => {
            let name = s1(cmd.get("part"), "");
            let to_name = s1(cmd.get("to"), name).to_string();
            let req_count = pos_usize_arg(cmd.get("count"), 4, "count")?;
            let count = req_count.clamp(1, 256);
            let mut warnings: Vec<String> = Vec::new();
            if req_count > 256 {
                warnings.push(format!("array count clamped from {req_count} to {count} (limit 1..256)"));
            }
            let offset = Vec3::from_arr(f3_strict(cmd.get("offset"), [0.0, 0.0, 0.0], "offset", false)?);
            let rotate_deg = f3_strict(cmd.get("rotate_deg").or_else(|| cmd.get("rot")), [0.0, 0.0, 0.0], "rot", false)?;
            let radial_axis = if cmd.get("radial_axis").is_some() && !cmd.get("radial_axis").unwrap().is_null() {
                Some(parse_axis_strict(cmd.get("radial_axis"), 'y', "radial_axis")?)
            } else {
                None
            };
            let radial_center = Vec3::from_arr(f3_strict(cmd.get("radial_center").or_else(|| cmd.get("center")), [0.0, 0.0, 0.0], "radial_center", false)?);
            let radial_angle_deg = f1(cmd.get("radial_angle_deg").or_else(|| cmd.get("angle_deg")), 360.0);
            if radial_axis.is_some() && radial_angle_deg.abs() < 1e-6 {
                return Err("invalid radial_angle_deg 0: must be non-zero for radial array".into());
            }
            let src_part = state.scene.parts.get(name).ok_or_else(|| format!("part '{name}' not found"))?.clone();
            if src_part.locked && to_name == name { return Err(format!("part '{name}' is locked")); }
            if let Some(dst) = state.scene.parts.get(&to_name) {
                if dst.locked { return Err(format!("destination part '{to_name}' is locked")); }
            }
            const MAX_OP_TRIS: usize = 600_000;
            let est_tris = src_part.mesh.indices.len().saturating_mul(count);
            if est_tris > MAX_OP_TRIS {
                return Err(format!(
                    "array(count={count}) on '{name}' ({} tris) would produce {est_tris} triangles (safety limit {MAX_OP_TRIS}); reduce count or decimate first",
                    src_part.mesh.indices.len()
                ));
            }
            let out_mesh = crate::modeling::array_mesh(&src_part.mesh, count, offset, rotate_deg, radial_axis, radial_center, radial_angle_deg)?;
            state.push_undo(&format!("array:{to_name}"));
            let mut np = src_part;
            np.name = to_name.clone();
            np.mesh = out_mesh;
            np.locked = false;
            np.lattice = None;
            np.handles.clear();
            let (nv, nt) = (np.mesh.positions.len(), np.mesh.indices.len());
            track_active_module_part(state, &mut np);
            state.scene.parts.insert(to_name.clone(), np);
            let resp = json!({ "ok": true, "cmd": "array", "part": to_name, "count": count, "verts": nv, "tris": nt, "warnings": warnings, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "array_curve" | "curve_array" => {
            let tmpl_name = s1(cmd.get("part").or_else(|| cmd.get("template")), "");
            if tmpl_name.is_empty() {
                return Err("array_curve requires 'part' (template part name)".into());
            }
            let tmpl = state.scene.parts.get(tmpl_name).ok_or_else(|| format!("template part '{tmpl_name}' not found"))?.clone();
            if tmpl.mesh.is_empty() {
                return Err(format!("template part '{tmpl_name}' has no geometry"));
            }
            let path_arr = cmd.get("path").or_else(|| cmd.get("points")).and_then(|v| v.as_array())
                .ok_or("array_curve requires 'path' (or 'points'): [[x,y,z],...] or [[x,y,z,scale],...]")?;
            let mut path_pts: Vec<(Vec3, f32)> = Vec::with_capacity(path_arr.len());
            for (idx, item) in path_arr.iter().enumerate() {
                let a = item.as_array().ok_or_else(|| format!("array_curve path[{idx}] must be [x,y,z] or [x,y,z,scale]"))?;
                if a.len() < 3 {
                    return Err(format!("array_curve path[{idx}] requires at least 3 coordinates"));
                }
                let x = a[0].as_f64().ok_or_else(|| format!("array_curve path[{idx}][0] must be number"))? as f32;
                let y = a[1].as_f64().ok_or_else(|| format!("array_curve path[{idx}][1] must be number"))? as f32;
                let z = a[2].as_f64().ok_or_else(|| format!("array_curve path[{idx}][2] must be number"))? as f32;
                let sc = a.get(3).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                if !(x.is_finite() && y.is_finite() && z.is_finite() && sc.is_finite()) {
                    return Err(format!("array_curve path[{idx}] contains non-finite coordinates"));
                }
                path_pts.push((Vec3::new(x, y, z), sc.max(1e-3)));
            }
            if path_pts.len() < 2 {
                return Err("array_curve requires at least 2 path points".into());
            }
            let merge = b1(cmd.get("merge"), true);
            let explicit_prefix = cmd.get("prefix").or_else(|| cmd.get("to")).and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty());
            let default_merged = format!("{tmpl_name}_curve");
            let prefix = explicit_prefix.unwrap_or(if merge { default_merged.as_str() } else { tmpl_name }).to_string();
            let smooth = b1(cmd.get("smooth"), true);
            let sag = finite_f1(cmd.get("sag"), 0.0, "sag")?;
            let closed_path = b1(cmd.get("closed_path").or_else(|| cmd.get("closed")), false);
            let max_cap = if merge { 2000 } else { 500 };
            let req_count = if cmd.get("count").is_some() && !cmd.get("count").unwrap().is_null() {
                pos_usize_arg(cmd.get("count"), 12, "count")?
            } else if let Some(sv) = cmd.get("spacing").filter(|v| !v.is_null()) {
                let sp = finite_f1(Some(sv), 0.05, "spacing")?;
                if sp <= 1e-5 { return Err("array_curve spacing must be > 0".into()); }
                let total_len = crate::modeling::curve_arc_length(&path_pts, smooth, sag, closed_path)?;
                let gaps = (total_len / sp).round() as usize;
                gaps.saturating_add(usize::from(!closed_path)).max(2)
            } else {
                12
            };
            let count = req_count.clamp(2, max_cap);
            let mut warnings: Vec<String> = Vec::new();
            if req_count < 2 || req_count > max_cap {
                warnings.push(format!("array_curve count clamped from {req_count} to {count} (limit 2..{max_cap})"));
            }
            const MAX_OP_TRIS: usize = 600_000;
            let est_tris = tmpl.mesh.indices.len().saturating_mul(count);
            if est_tris > MAX_OP_TRIS {
                return Err(format!(
                    "array_curve(count={count}) on '{tmpl_name}' ({} tris) would produce {est_tris} triangles (safety limit {MAX_OP_TRIS})",
                    tmpl.mesh.indices.len()
                ));
            }
            let align_tangent = b1(cmd.get("align_tangent"), true);
            let (ax_ch, ax_sgn) = parse_signed_axis_strict(cmd.get("up_axis"), ('y', 1.0), "up_axis")?;
            let up_axis_str = format!("{}{}", if ax_sgn < 0.0 { "-" } else { "+" }, ax_ch);
            let roll_step_deg = finite_f1(cmd.get("roll_step_deg"), 0.0, "roll_step_deg")?;
            let jitter_deg = finite_f1(cmd.get("jitter_deg"), 0.0, "jitter_deg")?;
            let scale_range = match cmd.get("scale_range") {
                None | Some(Value::Null) => [1.0f32, 1.0f32],
                Some(v) => {
                    let a = v.as_array().ok_or("invalid scale_range: expected [min, max]")?;
                    if a.is_empty() { return Err("invalid scale_range: empty array".into()); }
                    let s0 = a[0].as_f64().ok_or("invalid scale_range[0]")? as f32;
                    let s1v = a.get(1).and_then(|x| x.as_f64()).unwrap_or(s0 as f64) as f32;
                    if !s0.is_finite() || !s1v.is_finite() { return Err("invalid scale_range: non-finite".into()); }
                    [s0, s1v]
                }
            };
            let color_jitter = finite_f1(cmd.get("color_jitter"), 0.0, "color_jitter")?.clamp(0.0, 0.5);
            let mut tint_colors: Vec<[f32; 3]> = Vec::new();
            if let Some(v) = cmd.get("tint_colors").or_else(|| cmd.get("colors")).filter(|v| !v.is_null()) {
                let arr = v.as_array().ok_or("invalid tint_colors: expected array of colors")?;
                for item in arr {
                    tint_colors.push(color_arg_strict(Some(item), [1.0, 1.0, 1.0], "tint_colors")?);
                }
            }
            let seed = nonneg_u32_arg(cmd.get("seed"), 1, "seed")? as u64;
            let group = cmd.get("group").and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| tmpl.group.clone());

            let instances = crate::modeling::build_array_curve_instances(
                &tmpl.mesh, &path_pts, count, smooth, sag, closed_path, align_tangent,
                &up_axis_str, roll_step_deg, scale_range, jitter_deg, &tint_colors, color_jitter, seed,
            )?;

            let mut spawned: Vec<Part> = Vec::new();
            if merge {
                let all_have_norms = instances.iter().all(|m| m.normals.len() == m.positions.len() && m.tri_normals.len() == m.indices.len());
                let mut merged = crate::mesh::Mesh::new();
                merged.flat_shading = tmpl.mesh.flat_shading;
                for m in &instances {
                    merged.merge(m);
                }
                if all_have_norms {
                    // Preserve pre-split smooth UV-seam & custom ellipsoid normals rotated per instance!
                    merged.normals.reserve(merged.positions.len());
                    merged.tri_normals.reserve(merged.indices.len());
                    for m in &instances {
                        merged.normals.extend_from_slice(&m.normals);
                        merged.tri_normals.extend_from_slice(&m.tri_normals);
                    }
                } else {
                    merged.compute_normals();
                }
                let mut p = Part::new(&prefix, merged, "array_curve");
                p.material = tmpl.material.clone();
                p.group = group;
                spawned.push(p);
            } else {
                for (i, mut m) in instances.into_iter().enumerate() {
                    m.ensure_normals();
                    let pname = format!("{prefix}_{:03}", i + 1);
                    let mut p = Part::new(&pname, m, "array_curve");
                    p.material = tmpl.material.clone();
                    p.group = group.clone();
                    spawned.push(p);
                }
            }
            let created_names: Vec<String> = spawned.iter().map(|p| p.name.clone()).collect();
            for cn in &created_names {
                if state.scene.parts.get(cn).map(|p| p.locked).unwrap_or(false) {
                    return Err(format!("part '{cn}' is locked"));
                }
            }
            let total_tris: usize = spawned.iter().map(|p| p.mesh.indices.len()).sum();
            state.push_undo(&format!("array_curve:{prefix}"));
            for mut sp in spawned {
                track_active_module_part(state, &mut sp);
                state.scene.parts.insert(sp.name.clone(), sp);
            }
            let resp = json!({
                "ok": true, "cmd": "array_curve", "template": tmpl_name,
                "count": count, "merged": merge, "parts": created_names,
                "tris": total_tris, "warnings": warnings, "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "uv_unwrap" => {
            let mode = s1(cmd.get("mode"), "box");
            if !is_valid_uv_mode(mode) {
                return Err(format!("unknown uv_unwrap mode '{mode}'; valid: atlas, smart, world_box, head_cyl, face, lscm, conformal, zone_atlas, zones, slope, roof, box, triplanar, spherical, cylindrical, planar, planar_x, planar_y, planar_z, top, front, side"));
            }
            let targets = resolve_target_parts(state, cmd)?;
            let uv_opts = parse_uv_options(cmd, mode);
            state.push_undo(&format!("uv_unwrap:{mode}"));
            let mut uv_verts = 0usize;
            for tn in &targets {
                let p = state.scene.parts.get_mut(tn).unwrap();
                crate::modeling::uv_unwrap_mesh_ex(&mut p.mesh, &uv_opts);
                p.uv_recipe = Some(crate::scene::UvRecipe {
                    mode: uv_opts.mode.clone(), tile_size: uv_opts.tile_size,
                    scale_u: uv_opts.scale_u, scale_v: uv_opts.scale_v,
                    offset_u: uv_opts.offset_u, offset_v: uv_opts.offset_v,
                    rotate_deg: uv_opts.rotate_deg, flip_u: uv_opts.flip_u, flip_v: uv_opts.flip_v,
                });
                uv_verts += p.mesh.uvs.len();
            }
            let resp = json!({
                "ok": true, "cmd": "uv_unwrap", "mode": mode, "parts": targets.len(),
                "uv_verts": uv_verts, "tile_size": uv_opts.tile_size,
                "uv_scale": [uv_opts.scale_u, uv_opts.scale_v], "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, false)
        }
        "uv_transform" => {
            let targets = resolve_target_parts(state, cmd)?;
            let uv_opts = parse_uv_options(cmd, "");
            state.push_undo("uv_transform");
            let mut uv_verts = 0usize;
            for tn in &targets {
                let p = state.scene.parts.get_mut(tn).unwrap();
                uv_verts += crate::modeling::uv_transform_mesh(
                    &mut p.mesh,
                    uv_opts.scale_u,
                    uv_opts.scale_v,
                    uv_opts.offset_u,
                    uv_opts.offset_v,
                    uv_opts.rotate_deg,
                    uv_opts.flip_u,
                    uv_opts.flip_v,
                )?;
            }
            let resp = json!({
                "ok": true, "cmd": "uv_transform", "parts": targets.len(),
                "uv_verts": uv_verts, "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, false)
        }
        "paint_wear" | "cavity_wear" => {
            let cavity_col = color_arg_strict(cmd.get("cavity_color"), [0.06, 0.05, 0.05], "cavity_color")?;
            let cavity_str = f1(cmd.get("cavity_strength"), 0.38);
            let edge_col = color_arg_strict(cmd.get("edge_color"), [0.82, 0.84, 0.86], "edge_color")?;
            let edge_str = f1(cmd.get("edge_strength"), 0.28);
            let targets = resolve_target_parts(state, cmd)?;
            state.push_undo(&format!("paint_wear:{}", targets.len()));
            let mut affected = 0usize;
            for tn in &targets {
                let p = state.scene.parts.get_mut(tn).unwrap();
                affected += crate::modeling::paint_cavity_wear(&mut p.mesh, cavity_col, cavity_str, edge_col, edge_str);
            }
            let resp = json!({ "ok": true, "cmd": "paint_wear", "parts": targets.len(), "affected_verts": affected, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, false)
        }
        "displace_detail" => {
            let targets = resolve_target_parts(state, cmd)?;
            let detail_type = s1(cmd.get("detail_type").or_else(|| cmd.get("kind")), "rock");
            if !is_valid_detail_type(detail_type) {
                return Err(format!(
                    "unknown detail_type '{detail_type}'; valid: rock, stone, bark, wood, wood_grain, concrete, asphalt, brick, scales, leather, leather_grain, fabric, fabric_weave, skin_pores, water_ripples, carbon_fiber, brushed_metal"
                ));
            }
            let scale = f1(cmd.get("scale"), 12.0);
            let strength = f1(cmd.get("strength"), 0.012);
            let seed = u1(cmd.get("seed"), 1);
            let has_zm = cmd.get("mask_zone").and_then(|v| v.as_str()).map(|s| !s.trim().is_empty()).unwrap_or(false);
            let zms: Vec<Option<Vec<f32>>> = if has_zm {
                let mut v = Vec::with_capacity(targets.len());
                for tn in &targets { v.push(parse_zone_weights_opt(&state.scene.parts.get(tn).unwrap().mesh, cmd)?); }
                v
            } else { vec![None; targets.len()] };
            state.push_undo(&format!("displace_detail:{}", targets.len()));
            let mut nv = 0usize;
            for (ti, tn) in targets.iter().enumerate() {
                let p = state.scene.parts.get_mut(tn).unwrap();
                let orig = if zms[ti].is_some() { Some(p.mesh.positions.clone()) } else { None };
                nv += crate::modeling::displace_detail(&mut p.mesh, detail_type, scale, strength, seed);
                if let (Some(orig_pos), Some(zw)) = (orig, &zms[ti]) {
                    for (vi, vp) in p.mesh.positions.iter_mut().enumerate() {
                        *vp = orig_pos[vi].lerp(*vp, zw.get(vi).copied().unwrap_or(0.0));
                    }
                    p.mesh.compute_normals();
                }
                p.lattice = None;
            }
            let resp = json!({ "ok": true, "cmd": "displace_detail", "part": targets.first().cloned().unwrap_or_default(), "parts": targets, "detail_type": detail_type, "verts": nv, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "place_on" | "snap_to_surface" => {
            let part_name = s1(cmd.get("part"), "");
            let target_name = s1(cmd.get("target"), "");
            let target_mesh = state.scene.parts.get(target_name).ok_or_else(|| format!("target '{target_name}' not found"))?.mesh.clone();
            {
                let chk = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
            }
            let point = cmd.get("point").or_else(|| cmd.get("pos")).map(|v| Vec3::from_arr(f3(Some(v), [0.0; 3])));
            let ray_from = cmd.get("ray_from").map(|v| Vec3::from_arr(f3(Some(v), [0.0; 3])));
            let ray_dir = cmd.get("ray_dir").or_else(|| cmd.get("dir")).map(|v| Vec3::from_arr(f3(Some(v), [0.0, -1.0, 0.0])));
            let align_normal = b1(cmd.get("align_normal"), true);
            let (up_axis, up_sign) = parse_signed_axis_strict(cmd.get("up_axis"), ('y', 1.0), "up_axis")?;
            let sink = finite_f1(cmd.get("sink"), 0.0, "sink")?;
            let offset = finite_f1(cmd.get("surface_offset").or_else(|| cmd.get("offset")), 0.0, "offset")?;
            let scale = finite_f1(cmd.get("scale"), 1.0, "scale")?;
            let spin_deg = finite_f1(cmd.get("spin_deg").or_else(|| cmd.get("spin")), 0.0, "spin_deg")?;

            let mut test_mesh = state.scene.parts.get(part_name).unwrap().mesh.clone();
            let (hit_pos, hit_n) = crate::modeling::place_part_on_target(
                &mut test_mesh, &target_mesh, point, ray_from, ray_dir, align_normal, up_axis, up_sign, sink, offset, scale, spin_deg
            )?;
            state.push_undo(&format!("place_on:{part_name}->{target_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            p.mesh = test_mesh;
            p.lattice = None;
            let resp = json!({
                "ok": true, "cmd": "place_on", "part": part_name, "target": target_name,
                "hit_pos": hit_pos.to_arr(), "hit_normal": hit_n.to_arr(), "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "scatter_on" => {
            let tmpl_name = s1(cmd.get("part").or_else(|| cmd.get("template")), "");
            let target_name = s1(cmd.get("target"), "");
            let merge = b1(cmd.get("merge"), false);
            let explicit_prefix = cmd.get("prefix").or_else(|| cmd.get("to")).and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty());
            let default_merged_prefix = format!("{tmpl_name}_scattered");
            let prefix = explicit_prefix.unwrap_or(if merge { default_merged_prefix.as_str() } else { tmpl_name });
            let clean_old = b1(cmd.get("clean_old"), false);
            let max_cap = if merge { 2000 } else { 500 };
            let req_count = pos_usize_arg(cmd.get("count"), 12, "count")?;
            let count = req_count.min(max_cap);
            let mut warnings: Vec<String> = Vec::new();
            if req_count > max_cap {
                warnings.push(format!("scatter_on count clamped from {req_count} to {count} (limit 1..{max_cap})"));
            }
            let seed = u1(cmd.get("seed"), 1);
            let min_dist = finite_f1(cmd.get("min_dist"), 0.05, "min_dist")?;
            let parse_range2 = |key: &str, def: [f32; 2]| -> Result<[f32; 2], String> {
                match cmd.get(key) {
                    None | Some(Value::Null) => Ok(def),
                    Some(v) => {
                        let a = v.as_array().ok_or_else(|| format!("invalid {key}: expected [min, max] array"))?;
                        if a.is_empty() { return Err(format!("invalid {key}: array cannot be empty")); }
                        let x0 = a[0].as_f64().ok_or_else(|| format!("invalid {key}[0]: expected number"))? as f32;
                        let x1 = if a.len() >= 2 {
                            a[1].as_f64().ok_or_else(|| format!("invalid {key}[1]: expected number"))? as f32
                        } else { x0 };
                        if !x0.is_finite() || !x1.is_finite() {
                            return Err(format!("invalid {key}: values must be finite"));
                        }
                        Ok([x0, x1])
                    }
                }
            };
            let scale_range = parse_range2("scale_range", [0.85, 1.15])?;
            let pitch_range = parse_range2("pitch_range", [0.0, 0.0])?;
            let roll_range = parse_range2("roll_range", [0.0, 0.0])?;
            let y_range = match cmd.get("y_range") {
                None | Some(Value::Null) => None,
                Some(_) => Some(parse_range2("y_range", [0.0, 0.0])?),
            };
            let box_min = if let Some(v) = cmd.get("box_min").filter(|v| !v.is_null()) {
                Some(f3_strict(Some(v), [-1e6; 3], "box_min", false)?)
            } else { None };
            let box_max = if let Some(v) = cmd.get("box_max").filter(|v| !v.is_null()) {
                Some(f3_strict(Some(v), [1e6; 3], "box_max", false)?)
            } else { None };
            if box_min.is_some() != box_max.is_some() {
                return Err("scatter_on 'box_min' and 'box_max' must be provided together".into());
            }
            let yaw_jitter = finite_f1(cmd.get("yaw_jitter_deg"), 180.0, "yaw_jitter_deg")?;
            let align_normal = b1(cmd.get("align_normal"), true);
            let (up_axis, up_sign) = parse_signed_axis_strict(cmd.get("up_axis"), ('y', 1.0), "up_axis")?;
            let up_blend = finite_f1(cmd.get("up_blend"), 0.0, "up_blend")?.clamp(0.0, 1.0);
            let normal_min_y = finite_f1(cmd.get("normal_min_y"), 0.35, "normal_min_y")?;
            let normal_max_y = finite_f1(cmd.get("normal_max_y"), 1.0, "normal_max_y")?;
            let sink = finite_f1(cmd.get("sink"), 0.0, "sink")?;
            let offset = finite_f1(cmd.get("surface_offset").or_else(|| cmd.get("offset")), 0.0, "offset")?;
            let group = s1(cmd.get("group"), "");
            let color_jitter = finite_f1(cmd.get("color_jitter"), 0.0, "color_jitter")?.clamp(0.0, 0.6);
            let mut tint_colors: Vec<[f32; 3]> = Vec::new();
            if let Some(v) = cmd.get("tint_colors").or_else(|| cmd.get("colors")).filter(|v| !v.is_null()) {
                let arr = v.as_array().ok_or("invalid tint_colors: expected array of colors")?;
                for item in arr {
                    tint_colors.push(color_arg_strict(Some(item), [1.0, 1.0, 1.0], "tint_colors")?);
                }
            }

            let tmpl = state.scene.parts.get(tmpl_name).ok_or_else(|| format!("template part '{tmpl_name}' not found"))?.clone();
            let target_mesh = state.scene.parts.get(target_name).ok_or_else(|| format!("target '{target_name}' not found"))?.mesh.clone();
            let opts = crate::modeling::ScatterOptions {
                prefix,
                count,
                seed,
                min_dist,
                scale_range,
                yaw_jitter_deg: yaw_jitter,
                pitch_range,
                roll_range,
                align_normal,
                up_axis,
                up_sign,
                up_blend,
                normal_min_y,
                normal_max_y,
                y_range,
                box_min,
                box_max,
                sink,
                offset,
                group,
                merge,
                tint_colors: &tint_colors,
                color_jitter,
            };
            let (spawned, placed_count) = crate::modeling::scatter_on_target(&tmpl, &target_mesh, &opts)?;
            if placed_count < count {
                warnings.push(format!("scatter_on placed {placed_count}/{count} instances (constrained by min_dist/y_range/box/normal filters)"));
            }
            let created_names: Vec<String> = spawned.iter().map(|p| p.name.clone()).collect();
            for cn in &created_names {
                if state.scene.parts.get(cn).map(|p| p.locked).unwrap_or(false) {
                    return Err(format!("part '{cn}' is locked"));
                }
            }
            state.push_undo(&format!("scatter_on:{prefix}"));
            if clean_old && !merge {
                let stale_prefix = format!("{prefix}_");
                let stale: Vec<String> = state.scene.parts.iter()
                    .filter(|(k, p)| !p.locked && k.starts_with(&stale_prefix) && k[stale_prefix.len()..].chars().all(|c| c.is_ascii_digit()))
                    .map(|(k, _)| k.clone())
                    .collect();
                for sk in stale { state.scene.parts.remove(&sk); }
            }
            for mut sp in spawned {
                if let Some(ref mut am) = state.active_module {
                    if sp.group.is_empty() { sp.group = am.group.clone(); }
                    am.touched_parts.insert(sp.name.clone());
                }
                state.scene.parts.insert(sp.name.clone(), sp);
            }
            let resp = json!({
                "ok": true, "cmd": "scatter_on", "target": target_name,
                "created": placed_count, "merged": merge, "parts": created_names, "warnings": warnings, "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, true)
        }
        "morph_save" => {
            let part_name = s1(cmd.get("part"), "");
            let morph_name = s1(cmd.get("name"), "").to_string();
            if morph_name.is_empty() { return Err("morph_save requires non-empty 'name'".into()); }
            let target_part = cmd.get("target_part").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
            let base_snap = cmd.get("base_snapshot").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
            let restore_base = b1(cmd.get("restore_base"), true);

            let cur_part = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?.clone();
            if cur_part.locked { return Err(format!("part '{part_name}' is locked")); }
            let nv = cur_part.mesh.positions.len();
            let (base_positions, deltas) = if let Some(tp) = target_part {
                let target = state.scene.parts.get(tp).ok_or_else(|| format!("target_part '{tp}' not found"))?;
                if target.mesh.positions.len() != nv {
                    return Err(format!("vertex count mismatch: '{part_name}' has {nv}, '{tp}' has {}", target.mesh.positions.len()));
                }
                let d: Vec<[f32; 3]> = (0..nv).map(|i| (target.mesh.positions[i] - cur_part.mesh.positions[i]).to_arr()).collect();
                (None, d)
            } else if let Some(sn) = base_snap {
                let snap = state.snapshots.get(sn).ok_or_else(|| format!("snapshot '{sn}' not found"))?;
                let bp = snap.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found in snapshot '{sn}'"))?;
                if bp.mesh.positions.len() != nv {
                    return Err(format!("vertex count mismatch with snapshot '{sn}': current={nv}, base={}", bp.mesh.positions.len()));
                }
                let d: Vec<[f32; 3]> = (0..nv).map(|i| (cur_part.mesh.positions[i] - bp.mesh.positions[i]).to_arr()).collect();
                (if restore_base { Some(bp.mesh.positions.clone()) } else { None }, d)
            } else {
                return Err("morph_save requires target_part or base_snapshot".into());
            };
            let max_d = deltas.iter().map(|d| (d[0]*d[0] + d[1]*d[1] + d[2]*d[2]).sqrt()).fold(0.0f32, f32::max);
            state.push_undo(&format!("morph_save:{part_name}:{morph_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            if let Some(bp) = base_positions {
                p.mesh.positions = bp;
                p.mesh.compute_normals();
            }
            p.mesh.morph_targets.insert(morph_name.clone(), deltas);
            p.mesh.morph_weights.entry(morph_name.clone()).or_insert(0.0);
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "morph_save", "part": part_name, "morph": morph_name, "max_delta_m": max_d, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "morph_set" => {
            let part_name = s1(cmd.get("part"), "");
            let mut updates: Vec<(String, f32)> = Vec::new();
            {
                let p = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if p.locked { return Err(format!("part '{part_name}' is locked")); }
                if let Some(obj) = cmd.get("weights").and_then(|v| v.as_object()) {
                    for (k, v) in obj {
                        if !p.mesh.morph_targets.contains_key(k) {
                            return Err(format!("morph target '{k}' not found on part '{part_name}'"));
                        }
                        updates.push((k.clone(), v.as_f64().unwrap_or(0.0) as f32));
                    }
                } else {
                    let mname = s1(cmd.get("name"), "");
                    if !p.mesh.morph_targets.contains_key(mname) {
                        return Err(format!("morph target '{mname}' not found on part '{part_name}'"));
                    }
                    updates.push((mname.to_string(), f1(cmd.get("weight"), 1.0)));
                }
            }
            state.push_undo(&format!("morph_set:{part_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            for (k, w) in updates {
                p.mesh.morph_weights.insert(k, w);
            }
            let weights_clone = p.mesh.morph_weights.clone();
            let resp = json!({ "ok": true, "cmd": "morph_set", "part": part_name, "weights": weights_clone, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, false)
        }
        "morph_list" => {
            let part_name = s1(cmd.get("part"), "");
            let p = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
            let names: Vec<String> = p.mesh.morph_targets.keys().cloned().collect();
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "morph_list", "part": part_name, "morphs": names, "weights": p.mesh.morph_weights, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "rig_template" | "rig_init" => {
            let preset = s1(cmd.get("preset").or_else(|| cmd.get("kind")), "humanoid");
            if !is_valid_rig_preset(preset) {
                return Err(format!("unknown rig_template preset '{preset}'; valid: humanoid, chibi, biped, quadruped, humanoid_fingers, chibi_fingers"));
            }
            let auto_fit = b1(cmd.get("auto_fit"), true);
            let floor_y = cmd.get("floor_y").and_then(|v| v.as_f64()).map(|v| v as f32);
            let fingers = b1(cmd.get("fingers").or_else(|| cmd.get("hands")), false)
                || preset.to_ascii_lowercase().contains("finger");
            let preserve_custom = b1(cmd.get("preserve_custom"), false);
            let keep_sockets = b1(cmd.get("keep_sockets"), preserve_custom);
            let fit_mode = s1(cmd.get("fit_mode"), "auto").trim().to_ascii_lowercase();
            if !matches!(fit_mode.as_str(), "auto" | "bbox" | "topology" | "topo") {
                return Err(format!("unknown rig_template fit_mode '{fit_mode}'; valid: auto, bbox, topology"));
            }
            let mut rig = crate::rig::build_rig_template_ex(&state.scene, preset, auto_fit, floor_y, fingers, &fit_mode);
            let mut preserved_bones = 0usize;
            let mut preserved_sockets = 0usize;
            if let Some(ref old_rig) = state.scene.rig {
                if preserve_custom {
                    let mut new_names: std::collections::HashSet<String> = rig.bones.iter().map(|b| b.name.clone()).collect();
                    for ob in &old_rig.bones {
                        if !new_names.contains(&ob.name) {
                            let mut b = ob.clone();
                            if let Some(ref pn) = b.parent {
                                if !new_names.contains(pn) { b.parent = rig.bones.first().map(|rb| rb.name.clone()); }
                            }
                            new_names.insert(b.name.clone());
                            rig.bones.push(b);
                            preserved_bones += 1;
                        }
                    }
                    for (pn, bn) in &old_rig.part_bindings {
                        if rig.bones.iter().any(|b| &b.name == bn) {
                            rig.part_bindings.entry(pn.clone()).or_insert_with(|| bn.clone());
                        }
                    }
                }
                if keep_sockets {
                    for os in &old_rig.sockets {
                        if !rig.sockets.iter().any(|s| s.name == os.name) && rig.bones.iter().any(|b| b.name == os.bone) {
                            rig.sockets.push(os.clone());
                            preserved_sockets += 1;
                        }
                    }
                }
            }
            let bone_names: Vec<String> = rig.bones.iter().map(|b| b.name.clone()).collect();
            let mut bone_positions = serde_json::Map::new();
            for b in &rig.bones {
                bone_positions.insert(b.name.clone(), json!({
                    "head": [round3(b.head[0]), round3(b.head[1]), round3(b.head[2])],
                    "tail": [round3(b.tail[0]), round3(b.tail[1]), round3(b.tail[2])],
                }));
            }
            let floating_cnt = rig.floating_parts.len();
            let excluded_non_env = crate::rig::non_env_excluded_parts(&state.scene, &rig.floating_parts);
            let mut warnings: Vec<String> = Vec::new();
            if !excluded_non_env.is_empty() {
                let sample: Vec<&str> = excluded_non_env.iter().take(12).map(|s| s.as_str()).collect();
                warnings.push(format!(
                    "{} non-environment part(s) excluded from auto-fit as disconnected ({:?}); bind manually if part of the character",
                    excluded_non_env.len(), sample
                ));
            }
            if let Some(ow) = crate::rig::detect_orientation_warning(&state.scene, &rig) {
                warnings.push(ow);
            }
            state.push_undo(&format!("rig_template:{preset}"));
            state.scene.rig = Some(rig);
            state.scene.active_pose.clear();
            let resp = json!({
                "ok": true, "cmd": "rig_template", "preset": preset, "fingers": fingers,
                "bone_count": bone_names.len(), "floating_parts_count": floating_cnt,
                "excluded_non_env_count": excluded_non_env.len(),
                "preserved_custom_bones": preserved_bones, "preserved_sockets": preserved_sockets,
                "warnings": warnings, "bones": bone_names, "bone_positions": bone_positions,
                "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, false)
        }
        "rig_transform" => {
            if state.scene.rig.is_none() { return Err("no rig in scene; call rig_template first".into()); }
            let t = Vec3::from_arr(f3_strict(cmd.get("translate").or_else(|| cmd.get("offset")), [0.0; 3], "translate", false)?);
            let r = Vec3::from_arr(f3_strict(cmd.get("rotate_deg").or_else(|| cmd.get("rot")), [0.0; 3], "rot", false)?);
            let s = Vec3::from_arr(f3_strict(cmd.get("scale"), [1.0; 3], "scale", true)?);
            check_nonzero_scale(s)?;
            let pivot = if let Some(pv) = cmd.get("pivot") {
                Vec3::from_arr(f3_strict(Some(pv), [0.0; 3], "pivot", false)?)
            } else {
                let rig = state.scene.rig.as_ref().unwrap();
                let mut bb = crate::math::Aabb::empty();
                for b in &rig.bones { bb.expand(Vec3::from_arr(b.head)); bb.expand(Vec3::from_arr(b.tail)); }
                if bb.is_valid() { bb.center() } else { Vec3::ZERO }
            };
            state.push_undo("rig_transform");
            let rig = state.scene.rig.as_mut().unwrap();
            crate::rig::transform_rig(rig, pivot, t, r, s);
            let bone_count = rig.bones.len();
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "rig_transform", "bone_count": bone_count, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "rig_add_bone" => {
            let name = s1(cmd.get("name"), "").to_string();
            if name.is_empty() { return Err("rig_add_bone requires bone 'name'".into()); }
            let parent = cmd.get("parent").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string());
            let head = f3(cmd.get("head"), [0.0, 0.0, 0.0]);
            let tail = f3(cmd.get("tail"), [head[0], head[1] + 0.2, head[2]]);
            let roll_deg = f1(cmd.get("roll_deg"), 0.0);
            if state.scene.rig.as_ref().map(|r| r.sockets.iter().any(|s| s.name == name)).unwrap_or(false) {
                return Err(format!("name '{name}' is already used by a socket; bone and socket names must be unique"));
            }
            // Validate parent existence AND reject self/cyclic parenting BEFORE mutating scene or undo stack!
            if let Some(ref pn) = parent {
                if pn == &name {
                    return Err(format!("bone '{name}' cannot parent to itself"));
                }
                let existing_bones = state.scene.rig.as_ref().map(|r| r.bones.as_slice()).unwrap_or(&[]);
                if !existing_bones.iter().any(|b| &b.name == pn) {
                    return Err(format!("parent bone '{pn}' not found"));
                }
                let mut cur = Some(pn.as_str());
                let mut hops = 0usize;
                while let Some(cname) = cur {
                    if cname == name {
                        return Err(format!("cyclic bone hierarchy detected: '{pn}' descends from '{name}'"));
                    }
                    hops += 1;
                    if hops > existing_bones.len() + 2 { break; }
                    cur = existing_bones.iter().find(|b| b.name == cname).and_then(|b| b.parent.as_deref());
                }
            }
            state.push_undo(&format!("rig_add_bone:{name}"));
            let rig = state.scene.rig.get_or_insert_with(Default::default);
            if let Some(existing) = rig.bones.iter_mut().find(|b| b.name == name) {
                existing.parent = parent;
                existing.head = head;
                existing.tail = tail;
                existing.roll_deg = roll_deg;
            } else {
                rig.bones.push(crate::scene::Bone { name: name.clone(), parent, head, tail, roll_deg });
            }
            let cnt = rig.bones.len();
            let resp = json!({ "ok": true, "cmd": "rig_add_bone", "bone": name, "bone_count": cnt, "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, false)
        }
        "rig_remove_bone" => {
            let name = s1(cmd.get("name").or_else(|| cmd.get("bone")), "");
            let rem_idx = state.scene.rig.as_ref()
                .and_then(|r| r.bones.iter().position(|b| b.name == name))
                .ok_or_else(|| format!("bone '{name}' not found"))?;
            state.push_undo(&format!("rig_remove_bone:{name}"));
            let mut rigidly_unbound: std::collections::HashSet<String> = std::collections::HashSet::new();
            let fallback_idx: Option<u16>;
            let remaining_bones: usize;
            {
                let rig = state.scene.rig.as_mut().unwrap();
                let removed_parent = rig.bones[rem_idx].parent.clone();
                let removed_head = Vec3::from_arr(rig.bones[rem_idx].head);
                for (pn, bn) in &rig.part_bindings {
                    if bn == name { rigidly_unbound.insert(pn.clone()); }
                }
                rig.bones.remove(rem_idx);
                for b in &mut rig.bones {
                    if b.parent.as_deref() == Some(name) {
                        b.parent = removed_parent.clone();
                    }
                }
                if let Some(ref rp) = removed_parent {
                    if let Some(pb) = rig.bones.iter().find(|b| &b.name == rp) {
                        let p_head = Vec3::from_arr(pb.head);
                        let shift = removed_head - p_head;
                        for s in &mut rig.sockets {
                            if s.bone == name {
                                s.bone = rp.clone();
                                s.offset = (Vec3::from_arr(s.offset) + shift).to_arr();
                            }
                        }
                    } else {
                        rig.sockets.retain(|s| s.bone != name);
                    }
                } else {
                    rig.sockets.retain(|s| s.bone != name);
                }
                rig.part_bindings.retain(|_, bn| bn != name);
                fallback_idx = removed_parent.as_deref()
                    .and_then(|pn| rig.bones.iter().position(|b| b.name == pn))
                    .map(|i| i as u16);
                remaining_bones = rig.bones.len();
            }
            // Remap ALL per-vertex skin_joints across every mesh so bone indices stay 100% valid & in-bounds!
            let rem_u16 = rem_idx as u16;
            for (pname, part) in &mut state.scene.parts {
                let m = &mut part.mesh;
                if remaining_bones == 0 || rigidly_unbound.contains(pname) {
                    m.skin_joints.clear();
                    m.skin_weights.clear();
                    continue;
                }
                if m.skin_joints.len() == m.positions.len() && m.skin_weights.len() == m.positions.len() {
                    for vi in 0..m.skin_joints.len() {
                        let js = &mut m.skin_joints[vi];
                        let ws = &mut m.skin_weights[vi];
                        for k in 0..4 {
                            if js[k] == rem_u16 {
                                if let Some(fb) = fallback_idx {
                                    js[k] = fb;
                                } else {
                                    js[k] = 0;
                                    ws[k] = 0.0;
                                }
                            } else if js[k] > rem_u16 {
                                js[k] -= 1;
                            }
                        }
                        // Deduplicate merged fallback slots & renormalize weights
                        let mut acc: Vec<(u16, f32)> = Vec::with_capacity(4);
                        for k in 0..4 {
                            if ws[k] > 1e-6 && (js[k] as usize) < remaining_bones {
                                if let Some(e) = acc.iter_mut().find(|(j, _)| *j == js[k]) {
                                    e.1 += ws[k];
                                } else {
                                    acc.push((js[k], ws[k]));
                                }
                            }
                        }
                        let mut sum = 0.0f32;
                        *js = [0; 4];
                        *ws = [0.0; 4];
                        for (slot, &(j, w)) in acc.iter().take(4).enumerate() {
                            js[slot] = j;
                            ws[slot] = w;
                            sum += w;
                        }
                        if sum > 1e-6 {
                            for w in ws.iter_mut() { *w /= sum; }
                        } else {
                            js[0] = fallback_idx.unwrap_or(0);
                            ws[0] = 1.0;
                        }
                    }
                }
            }
            state.scene.active_pose.remove(name);
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "rig_remove_bone", "removed": name, "remaining_bones": remaining_bones, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "rig_add_socket" => {
            let name = s1(cmd.get("name").filter(|v| !v.is_null()).or_else(|| cmd.get("socket")), "").trim().to_string();
            if name.is_empty() { return Err("rig_add_socket requires non-empty 'name'".into()); }
            let bone_name = s1(cmd.get("bone"), "").trim().to_string();
            if bone_name.is_empty() { return Err("rig_add_socket requires parent 'bone'".into()); }
            if state.scene.rig.as_ref().map(|r| r.bones.iter().any(|b| b.name == name)).unwrap_or(false) {
                return Err(format!("name '{name}' is already used by a bone; bone and socket names must be unique"));
            }
            let bone_ref = state.scene.rig.as_ref()
                .and_then(|r| r.bones.iter().find(|b| b.name == bone_name))
                .ok_or_else(|| format!("parent bone '{bone_name}' not found in rig"))?
                .clone();
            let offset = if let Some(ov) = cmd.get("offset").filter(|v| !v.is_null()) {
                f3_strict(Some(ov), [0.0; 3], "offset", false)?
            } else if let Some(pv) = cmd.get("pos").filter(|v| !v.is_null()) {
                let wp = Vec3::from_arr(f3_strict(Some(pv), bone_ref.tail, "pos", false)?);
                (wp - Vec3::from_arr(bone_ref.head)).to_arr()
            } else {
                // Default to bone's tail (e.g. hand palm tip, foot sole, head crown)!
                (Vec3::from_arr(bone_ref.tail) - Vec3::from_arr(bone_ref.head)).to_arr()
            };
            let rot_deg = f3_strict(cmd.get("rot_deg").filter(|v| !v.is_null()).or_else(|| cmd.get("rot")), [0.0; 3], "rot_deg", false)?;
            state.push_undo(&format!("rig_add_socket:{name}"));
            let rig = state.scene.rig.as_mut().unwrap();
            rig.sockets.retain(|s| s.name != name);
            let sock = crate::scene::RigSocket { name: name.clone(), bone: bone_name.clone(), offset, rot_deg };
            rig.sockets.push(sock.clone());
            let world_pos = (Vec3::from_arr(bone_ref.head) + Vec3::from_arr(offset)).to_arr();
            let resp = json!({
                "ok": true, "cmd": "rig_add_socket", "socket": sock,
                "world_pos": world_pos, "socket_count": rig.sockets.len(), "op_ms": ms(t0)
            });
            attach_optional_render(state, cmd, resp, false, false)
        }
        "rig_remove_socket" => {
            let name = s1(cmd.get("name").filter(|v| !v.is_null()).or_else(|| cmd.get("socket")), "").trim().to_string();
            if name.is_empty() { return Err("rig_remove_socket requires 'name'".into()); }
            let exists = state.scene.rig.as_ref().map(|r| r.sockets.iter().any(|s| s.name == name)).unwrap_or(false);
            if !exists { return Err(format!("socket '{name}' not found in rig")); }
            state.push_undo(&format!("rig_remove_socket:{name}"));
            let rig = state.scene.rig.as_mut().unwrap();
            rig.sockets.retain(|s| s.name != name);
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "rig_remove_socket", "removed": name, "remaining_sockets": rig.sockets.len(), "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "rig_list" => {
            let clips: Vec<String> = state.scene.animations.keys().cloned().collect();
            let Some(ref rig) = state.scene.rig else {
                return Ok(ExecResult {
                    json: json!({
                        "ok": true, "cmd": "rig_list", "has_rig": false,
                        "bone_count": 0, "bones": [], "sockets": [],
                        "part_bindings": {}, "floating_parts": [],
                        "skinned_parts": [], "active_pose_bones": 0,
                        "animations": clips, "op_ms": ms(t0)
                    }),
                    png_bytes: None,
                });
            };
            let skinned: Vec<String> = state.scene.parts.iter()
                .filter(|(n, p)| {
                    !rig.part_bindings.contains_key(*n)
                        && !p.mesh.skin_joints.is_empty()
                        && p.mesh.skin_joints.len() == p.mesh.positions.len()
                })
                .map(|(n, _)| n.clone())
                .collect();
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "rig_list", "has_rig": true,
                    "bone_count": rig.bones.len(), "bones": rig.bones,
                    "sockets": rig.sockets,
                    "part_bindings": rig.part_bindings,
                    "floating_parts": rig.floating_parts,
                    "skinned_parts": skinned,
                    "active_pose_bones": state.scene.active_pose.len(),
                    "animations": clips,
                    "op_ms": ms(t0),
                }),
                png_bytes: None,
            })
        }
        "rig_bind_part" => {
            if let Some(sname) = cmd.get("socket").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty()) {
                if b1(cmd.get("snap"), false) {
                    let mut fwd = cmd.clone();
                    if let Some(o) = fwd.as_object_mut() {
                        o.remove("snap");
                        o.remove("bone");
                    }
                    fwd["cmd"] = json!("attach_to_socket");
                    fwd["bind"] = json!(true);
                    return execute(state, &fwd);
                }
                let sock_bone = {
                    let rig = state.scene.rig.as_ref().ok_or("no rig in scene; call rig_template first")?;
                    rig.sockets.iter().find(|s| s.name == sname)
                        .ok_or_else(|| format!("socket '{sname}' not found in rig"))?
                        .bone.clone()
                };
                let targets = resolve_target_parts(state, cmd)?;
                state.push_undo(&format!("rig_bind_part:socket:{sname}"));
                for tn in &targets {
                    crate::rig::bind_part_rigid(&mut state.scene, tn, &sock_bone)?;
                }
                return Ok(ExecResult {
                    json: json!({ "ok": true, "cmd": "rig_bind_part", "socket": sname, "bone": sock_bone, "bound_parts": targets.len(), "parts": targets, "op_ms": ms(t0) }),
                    png_bytes: None,
                });
            }
            let bone = s1(cmd.get("bone"), "");
            if !bone.is_empty() {
                let bone_ok = state.scene.rig.as_ref().map(|r| r.bones.iter().any(|b| b.name == bone)).unwrap_or(false);
                if !bone_ok { return Err(format!("bone '{bone}' not found in rig")); }
            }
            let targets = resolve_target_parts(state, cmd)?;
            state.push_undo(&format!("rig_bind_part:{bone}"));
            let mut bound = 0usize;
            for tn in &targets {
                crate::rig::bind_part_rigid(&mut state.scene, tn, bone)?;
                bound += 1;
            }
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "rig_bind_part", "bone": bone, "bound_parts": bound, "parts": targets, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "rig_auto_bind" => {
            let only_unbound = b1(cmd.get("only_unbound"), false);
            let overwrite = cmd.get("overwrite").and_then(|v| v.as_bool()).unwrap_or(!only_unbound);
            let mode = s1(cmd.get("mode"), "rigid");
            let joint_blend = f1(cmd.get("joint_blend").or_else(|| cmd.get("joint_radius")), 0.14);
            let include_base = b1(cmd.get("include_base"), false);
            let floating: Vec<String> = cmd.get("floating_parts").and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                .unwrap_or_default();
            if state.scene.rig.is_none() { return Err("no rig initialized; call rig_template first".into()); }
            let mut work_scene = state.scene.clone();
            if !floating.is_empty() {
                if let Some(ref mut r) = work_scene.rig {
                    r.floating_parts = floating;
                }
            }
            let mut report = crate::rig::auto_bind_parts(&mut work_scene, mode, joint_blend, include_base, overwrite)?;
            state.push_undo("rig_auto_bind");
            state.scene = work_scene;
            report["op_ms"] = json!(ms(t0));
            attach_optional_render(state, cmd, report, false, false)
        }
        "rig_transfer_weights" => {
            let targets = resolve_target_parts(state, cmd)?;
            for tn in &targets {
                if state.scene.parts.get(tn).map(|p| p.locked).unwrap_or(false) {
                    return Err(format!("part '{tn}' is locked"));
                }
            }
            let mut sources: Vec<String> = Vec::new();
            let mut explicit_source = false;
            if let Some(sv) = cmd.get("source").or_else(|| cmd.get("from")).filter(|v| !v.is_null()) {
                let s = sv.as_str().ok_or("rig_transfer_weights 'source' must be a part name string")?;
                if !s.is_empty() {
                    explicit_source = true;
                    sources.push(s.to_string());
                }
            }
            if let Some(av) = cmd.get("sources").filter(|v| !v.is_null()) {
                let arr = av.as_array().ok_or("rig_transfer_weights 'sources' must be an array of part names")?;
                explicit_source = true;
                for v in arr {
                    let s = v.as_str().ok_or("rig_transfer_weights 'sources' entries must be strings")?;
                    if !s.is_empty() && !sources.iter().any(|x| x == s) {
                        sources.push(s.to_string());
                    }
                }
            }
            if let Some(sgv) = cmd.get("source_group").filter(|v| !v.is_null()) {
                let sg = sgv.as_str().ok_or("rig_transfer_weights 'source_group' must be a string")?;
                if !sg.is_empty() {
                    explicit_source = true;
                    for (pn, p) in &state.scene.parts {
                        if p.group == sg && !sources.iter().any(|x| x == pn) {
                            sources.push(pn.clone());
                        }
                    }
                }
            }
            if explicit_source && sources.is_empty() {
                return Err("rig_transfer_weights explicit source/sources/source_group matched 0 parts".into());
            }
            let k = (nonneg_u32_arg(cmd.get("k").or_else(|| cmd.get("neighbors")), 6, "k")? as usize).clamp(1, 16);
            let smooth_iters = (nonneg_u32_arg(cmd.get("smooth_iters").or_else(|| cmd.get("smooth")), 2, "smooth_iters")? as usize).min(8);
            let max_dist = cmd.get("max_dist").and_then(|v| v.as_f64()).filter(|v| v.is_finite() && *v > 0.0).map(|v| v as f32);
            let mut work_scene = state.scene.clone();
            let mut report = crate::rig::transfer_skin_weights(&mut work_scene, &targets, &sources, k, smooth_iters, max_dist)?;
            state.push_undo(&format!("rig_transfer_weights:{}", targets.len()));
            state.scene = work_scene;
            report["op_ms"] = json!(ms(t0));
            attach_optional_render(state, cmd, report, false, false)
        }
        "rig_skin_part" => {
            let targets = resolve_target_parts(state, cmd)?;
            let mode = s1(cmd.get("mode"), "joints");
            let joint_radius = f1(cmd.get("joint_blend").or_else(|| cmd.get("joint_radius")), 0.18);
            let restrict: Option<Vec<String>> = cmd.get("bones").and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect());
            let rig_clone = state.scene.rig.clone().ok_or("no rig initialized")?;
            let mut staged: Vec<(String, crate::mesh::Mesh, usize)> = Vec::with_capacity(targets.len());
            for tn in &targets {
                let mut wm = state.scene.parts.get(tn).unwrap().mesh.clone();
                let sv = crate::rig::skin_mesh_to_bones(&mut wm, &rig_clone, restrict.as_deref(), mode, joint_radius)?;
                staged.push((tn.clone(), wm, sv));
            }
            state.push_undo(&format!("rig_skin_part:{}", targets.len()));
            let mut total_skinned = 0usize;
            for (tn, wm, sv) in staged {
                let p = state.scene.parts.get_mut(&tn).unwrap();
                p.mesh = wm;
                if let Some(ref mut r) = state.scene.rig {
                    r.part_bindings.remove(&tn);
                }
                total_skinned += sv;
            }
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "rig_skin_part", "part": targets.first().cloned().unwrap_or_default(), "parts": targets, "mode": mode, "skinned_verts": total_skinned, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "rig_set_weights" => {
            let part_name = s1(cmd.get("part"), "");
            let bone_name = s1(cmd.get("bone"), "");
            let weight = f1(cmd.get("weight"), 1.0).clamp(0.0, 1.0);
            let bone_idx = state.scene.rig.as_ref()
                .and_then(|r| r.bones.iter().position(|b| b.name == bone_name))
                .ok_or_else(|| format!("bone '{bone_name}' not found"))? as u16;
            {
                let chk = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
            }
            state.push_undo(&format!("rig_set_weights:{part_name}:{bone_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            let nv = p.mesh.positions.len();
            if p.mesh.skin_joints.len() != nv {
                p.mesh.skin_joints = vec![[bone_idx, 0, 0, 0]; nv];
                p.mesh.skin_weights = vec![[1.0, 0.0, 0.0, 0.0]; nv];
            }
            let mut indices: Vec<usize> = Vec::new();
            if let Some(arr) = cmd.get("verts").and_then(|v| v.as_array()) {
                for v in arr {
                    if let Some(i) = v.as_u64() {
                        if (i as usize) < nv { indices.push(i as usize); }
                    }
                }
            } else if let Some(c_arr) = cmd.get("center").or_else(|| cmd.get("pos")) {
                let c = Vec3::from_arr(f3(Some(c_arr), [0.0; 3]));
                let r = f1(cmd.get("radius"), 0.25).max(1e-4);
                for i in 0..nv {
                    if p.mesh.positions[i].dist(c) <= r { indices.push(i); }
                }
            } else {
                indices = (0..nv).collect();
            }
            for &vi in &indices {
                let js = &mut p.mesh.skin_joints[vi];
                let ws = &mut p.mesh.skin_weights[vi];
                if let Some(slot) = js.iter().position(|&j| j == bone_idx) {
                    ws[slot] = weight;
                } else {
                    let min_slot = (0..4).min_by(|&a, &b| ws[a].partial_cmp(&ws[b]).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(3);
                    js[min_slot] = bone_idx;
                    ws[min_slot] = weight;
                }
                let sum: f32 = ws.iter().sum();
                if sum > 1e-6 {
                    for w in ws.iter_mut() { *w /= sum; }
                } else {
                    *js = [bone_idx, 0, 0, 0];
                    *ws = [1.0, 0.0, 0.0, 0.0];
                }
            }
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "rig_set_weights", "part": part_name, "bone": bone_name, "verts_updated": indices.len(), "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "pose_set" => {
            let clear_pose = b1(cmd.get("clear"), false);
            // Validate ALL requested bone names exist in rig BEFORE pushing undo or mutating active_pose!
            let mut batch_updates: Vec<(String, Option<[f32; 3]>, Option<[f32; 3]>, Option<[f32; 3]>)> = Vec::new();
            {
                let rig = state.scene.rig.as_ref().ok_or("no rig initialized; call rig_template first")?;
                let has_bone = |bn: &str| rig.bones.iter().any(|b| b.name == bn);
                if let Some(obj) = cmd.get("poses").and_then(|v| v.as_object()) {
                    for (bname, pv) in obj {
                        if !has_bone(bname) {
                            return Err(format!("bone '{bname}' not found in rig"));
                        }
                        let r = pv.get("rot_deg").or_else(|| pv.get("rot")).map(|v| f3(Some(v), [0.0; 3]));
                        let p = pv.get("pos").map(|v| f3(Some(v), [0.0; 3]));
                        let s = pv.get("scale").map(|v| f3(Some(v), [1.0; 3]));
                        batch_updates.push((bname.clone(), r, p, s));
                    }
                } else {
                    let bname = s1(cmd.get("bone"), "");
                    if bname.is_empty() { return Err("pose_set requires 'bone' or 'poses' map".into()); }
                    if !has_bone(bname) {
                        return Err(format!("bone '{bname}' not found in rig"));
                    }
                    let r = cmd.get("rot_deg").or_else(|| cmd.get("rot")).map(|v| f3(Some(v), [0.0; 3]));
                    let p = cmd.get("pos").map(|v| f3(Some(v), [0.0; 3]));
                    let s = cmd.get("scale").map(|v| f3(Some(v), [1.0; 3]));
                    batch_updates.push((bname.to_string(), r, p, s));
                }
            }
            state.push_undo("pose_set");
            if clear_pose {
                state.scene.active_pose.clear();
            }
            let updated = batch_updates.len();
            for (bname, r, p, s) in batch_updates {
                let entry = state.scene.active_pose.entry(bname).or_insert_with(|| crate::scene::BonePose {
                    rot_deg: [0.0; 3], rot_quat: None, pos: [0.0; 3], scale: [1.0; 3],
                });
                if let Some(rv) = r { entry.rot_deg = rv; entry.rot_quat = None; }
                if let Some(pv) = p { entry.pos = pv; }
                if let Some(sv) = s { entry.scale = sv; }
            }
            let resp = json!({ "ok": true, "cmd": "pose_set", "updated_bones": updated, "active_pose_bones": state.scene.active_pose.len(), "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, false)
        }
        "pose_reset" => {
            state.push_undo("pose_reset");
            state.scene.active_pose.clear();
            let resp = json!({ "ok": true, "cmd": "pose_reset", "op_ms": ms(t0) });
            attach_optional_render(state, cmd, resp, false, false)
        }
        "rig_apply_pose_as_rest" | "pose_to_rest" => {
            if state.scene.rig.is_none() {
                return Err("no rig in scene; call rig_template first".into());
            }
            state.push_undo("rig_apply_pose_as_rest");
            let mut resp = crate::rig::apply_pose_as_rest(&mut state.scene)?;
            resp["op_ms"] = json!(ms(t0));
            attach_optional_render(state, cmd, resp, false, true)
        }
        "rig_inspect" | "rig_xray" => {
            let w = (u1(cmd.get("width"), 1280) as u32).clamp(320, 2560);
            let h = (u1(cmd.get("height"), 720) as u32).clamp(240, 2048);
            let zoom_target = cmd.get("zoom_bone")
                .or_else(|| cmd.get("zoom_part"))
                .or_else(|| cmd.get("zoom"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty());
            if let Some(zt) = zoom_target {
                let is_part = state.scene.parts.contains_key(zt);
                let is_bone = state.scene.rig.as_ref().map(|rg| rg.bones.iter().any(|b| b.name == zt)).unwrap_or(false);
                if !is_part && !is_bone {
                    return Err(format!("rig_inspect zoom target '{zt}' not found in rig bones or scene parts"));
                }
            }
            let show_labels = b1(cmd.get("labels"), true);
            let (fb, mut meta) = crate::render::render_rig_xray_sheet(&state.scene, w, h, zoom_target, show_labels);
            let png = encode_png_bytes(fb.w, fb.h, &fb.rgba)?;
            let out_s = s1(cmd.get("out"), "");
            let mut out_path = None;
            if !out_s.is_empty() {
                let op = resolve_write_path(state, out_s, false)?;
                std::fs::write(&op, &png).map_err(|e| format!("write failed: {e}"))?;
                out_path = Some(op.display().to_string());
            }
            meta["ok"] = json!(true);
            meta["cmd"] = json!("rig_inspect");
            meta["width"] = json!(fb.w);
            meta["height"] = json!(fb.h);
            meta["out"] = json!(out_path);
            meta["op_ms"] = json!(ms(t0));
            if b1(cmd.get("include_base64"), false) {
                meta["png_base64"] = json!(base64_encode(&png));
            }
            Ok(ExecResult { json: meta, png_bytes: Some(png) })
        }
        "anim_create" => {
            let name = s1(cmd.get("name"), "clip").to_string();
            let duration = f1(cmd.get("duration"), 1.0).max(0.05);
            let fps = f1(cmd.get("fps"), 24.0).clamp(6.0, 120.0);
            let looping = b1(cmd.get("looping"), true);
            state.push_undo(&format!("anim_create:{name}"));
            state.scene.animations.insert(name.clone(), crate::scene::AnimClip {
                name: name.clone(), duration, fps, looping, keyframes: Vec::new()
            });
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "anim_create", "clip": name, "duration": duration, "fps": fps, "looping": looping, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "anim_keyframe" => {
            let clip_name = s1(cmd.get("clip").or_else(|| cmd.get("name")), "");
            let clip_dur = state.scene.animations.get(clip_name)
                .ok_or_else(|| format!("animation clip '{clip_name}' not found"))?.duration;
            let extend = b1(cmd.get("extend"), false);
            let rig_bones: Vec<String> = state.scene.rig.as_ref()
                .map(|r| r.bones.iter().map(|b| b.name.clone()).collect())
                .unwrap_or_default();
            let validate_kf = |bone: &str, time: f32| -> Result<(), String> {
                if bone.is_empty() { return Err("anim_keyframe requires non-empty 'bone'".into()); }
                if !rig_bones.is_empty() && !rig_bones.iter().any(|b| b == bone) {
                    return Err(format!("bone '{bone}' not found in rig (valid: {:?})", rig_bones));
                }
                if !time.is_finite() || time < 0.0 {
                    return Err(format!("anim_keyframe time {time} must be >= 0.0"));
                }
                if !extend && time > clip_dur + 1e-4 {
                    return Err(format!("anim_keyframe time {time} exceeds clip '{clip_name}' duration {clip_dur} (pass extend=true to lengthen clip)"));
                }
                Ok(())
            };
            // Upfront validation before mutating undo stack or clip!
            let mut parsed_kfs: Vec<crate::scene::Keyframe> = Vec::new();
            if let Some(arr) = cmd.get("keyframes").and_then(|v| v.as_array()) {
                for item in arr {
                    let bone = s1(item.get("bone"), "").to_string();
                    let time = f1(item.get("time"), 0.0);
                    validate_kf(&bone, time)?;
                    let rot_deg = f3_strict(item.get("rot_deg").or_else(|| item.get("rot")), [0.0; 3], "rot_deg", false)?;
                    let pos = if item.get("pos").is_some() { Some(f3_strict(item.get("pos"), [0.0; 3], "pos", false)?) } else { None };
                    let scale = if item.get("scale").is_some() { Some(f3_strict(item.get("scale"), [1.0; 3], "scale", true)?) } else { None };
                    parsed_kfs.push(crate::scene::Keyframe { time, bone, rot_deg, pos, scale });
                }
            } else {
                let bone = s1(cmd.get("bone"), "").to_string();
                let time = f1(cmd.get("time"), 0.0);
                validate_kf(&bone, time)?;
                let rot_deg = f3_strict(cmd.get("rot_deg").or_else(|| cmd.get("rot")), [0.0; 3], "rot_deg", false)?;
                let pos = if cmd.get("pos").is_some() { Some(f3_strict(cmd.get("pos"), [0.0; 3], "pos", false)?) } else { None };
                let scale = if cmd.get("scale").is_some() { Some(f3_strict(cmd.get("scale"), [1.0; 3], "scale", true)?) } else { None };
                parsed_kfs.push(crate::scene::Keyframe { time, bone, rot_deg, pos, scale });
            }
            state.push_undo(&format!("anim_keyframe:{clip_name}"));
            let clip = state.scene.animations.get_mut(clip_name).unwrap();
            let added = parsed_kfs.len();
            for kf in parsed_kfs {
                if extend && kf.time > clip.duration {
                    clip.duration = kf.time;
                }
                clip.keyframes.retain(|k| !(k.bone == kf.bone && (k.time - kf.time).abs() < 1e-4));
                clip.keyframes.push(kf);
            }
            let total_kf = clip.keyframes.len();
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "anim_keyframe", "clip": clip_name, "added": added, "total_keyframes": total_kf, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "anim_get" => {
            let clip_name = s1(cmd.get("clip").or_else(|| cmd.get("name")), "");
            let clip = state.scene.animations.get(clip_name)
                .ok_or_else(|| format!("animation clip '{clip_name}' not found"))?;
            let bone_filter = cmd.get("bone").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
            let t_min = cmd.get("time_min").and_then(|v| v.as_f64()).map(|v| v as f32);
            let t_max = cmd.get("time_max").and_then(|v| v.as_f64()).map(|v| v as f32);
            let mut kfs: Vec<Value> = clip.keyframes.iter()
                .filter(|k| bone_filter.map(|bf| k.bone == bf).unwrap_or(true))
                .filter(|k| t_min.map(|lo| k.time >= lo - 1e-4).unwrap_or(true))
                .filter(|k| t_max.map(|hi| k.time <= hi + 1e-4).unwrap_or(true))
                .map(|k| json!({ "time": k.time, "bone": k.bone, "rot_deg": k.rot_deg, "pos": k.pos, "scale": k.scale }))
                .collect();
            kfs.sort_by(|a, b| {
                a["time"].as_f64().unwrap_or(0.0).total_cmp(&b["time"].as_f64().unwrap_or(0.0))
                    .then_with(|| a["bone"].as_str().unwrap_or("").cmp(b["bone"].as_str().unwrap_or("")))
            });
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "anim_get", "clip": clip.name, "duration": clip.duration,
                    "fps": clip.fps, "looping": clip.looping, "keyframe_count": kfs.len(),
                    "keyframes": kfs, "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "anim_delete_keyframe" => {
            let clip_name = s1(cmd.get("clip").or_else(|| cmd.get("name")), "");
            if !state.scene.animations.contains_key(clip_name) {
                return Err(format!("animation clip '{clip_name}' not found"));
            }
            let bone_filter = cmd.get("bone").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string());
            let parse_opt_time = |k: &str| -> Result<Option<f32>, String> {
                match cmd.get(k) {
                    None | Some(Value::Null) => Ok(None),
                    Some(v) => Ok(Some(finite_f1(Some(v), 0.0, k)?)),
                }
            };
            let exact_t = parse_opt_time("time")?;
            let t_min = parse_opt_time("time_min")?;
            let t_max = parse_opt_time("time_max")?;
            if bone_filter.is_none() && exact_t.is_none() && t_min.is_none() && t_max.is_none() {
                return Err("anim_delete_keyframe requires at least one filter ('bone', 'time', 'time_min', or 'time_max')".into());
            }
            state.push_undo(&format!("anim_delete_keyframe:{clip_name}"));
            let clip = state.scene.animations.get_mut(clip_name).unwrap();
            let before = clip.keyframes.len();
            clip.keyframes.retain(|k| {
                let bm = bone_filter.as_deref().map(|bf| k.bone == bf).unwrap_or(true);
                let tm = if let Some(et) = exact_t {
                    (k.time - et).abs() < 1e-3
                } else {
                    t_min.map(|lo| k.time >= lo - 1e-4).unwrap_or(true)
                        && t_max.map(|hi| k.time <= hi + 1e-4).unwrap_or(true)
                };
                !(bm && tm)
            });
            let removed = before - clip.keyframes.len();
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "anim_delete_keyframe", "clip": clip_name,
                    "removed": removed, "remaining_keyframes": clip.keyframes.len(), "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "anim_ik" => {
            let rig = state.scene.rig.clone().ok_or("no rig in scene; call rig_template or rig_add_bone first")?;
            let target_name = s1(
                cmd.get("target").filter(|v| !v.is_null())
                    .or_else(|| cmd.get("socket").filter(|v| !v.is_null()))
                    .or_else(|| cmd.get("bone")),
                "",
            ).trim().to_string();
            if target_name.is_empty() {
                return Err("anim_ik requires 'target' (bone or socket name, e.g. 'foot_L', 'hand_R', or 'socket_hand_R')".into());
            }
            let pole = if let Some(pv) = cmd.get("pole").filter(|v| !v.is_null()) {
                Some(Vec3::from_arr(f3_strict(Some(pv), [0.0; 3], "pole", false)?))
            } else {
                None
            };
            let keep_end_orient = b1(cmd.get("keep_end_orient"), false);
            let use_tail = b1(cmd.get("use_tail"), false);
            let default_weight = finite_f1(cmd.get("weight"), 1.0, "weight")?.clamp(0.0, 1.0);
            let default_end_rot = if let Some(ev) = cmd.get("end_rot_deg").filter(|v| !v.is_null()) {
                Some(f3_strict(Some(ev), [0.0; 3], "end_rot_deg", false)?)
            } else {
                None
            };
            let clip_name = s1(cmd.get("clip").filter(|v| !v.is_null()).or_else(|| cmd.get("name")), "").trim().to_string();
            let apply_pose = b1(cmd.get("apply_pose"), clip_name.is_empty() && cmd.get("pos").filter(|v| !v.is_null()).is_some());

            if apply_pose {
                let pos_v = cmd.get("pos").filter(|v| !v.is_null())
                    .ok_or("anim_ik with apply_pose=true requires 'pos': [x, y, z]")?;
                let target_p = Vec3::from_arr(f3_strict(Some(pos_v), [0.0; 3], "pos", false)?);
                let (updates, reach_err) = crate::rig::solve_two_bone_ik_single(
                    &rig, &state.scene.active_pose, &target_name, target_p, pole,
                    keep_end_orient, default_end_rot, default_weight, use_tail,
                )?;
                state.push_undo(&format!("anim_ik:pose:{target_name}"));
                let mut bones_hit = Vec::with_capacity(updates.len());
                for (bn, rot_deg) in updates {
                    let entry = state.scene.active_pose.entry(bn.clone()).or_default();
                    entry.rot_deg = rot_deg;
                    entry.rot_quat = None;
                    bones_hit.push(bn);
                }
                let resp = json!({
                    "ok": true, "cmd": "anim_ik", "applied_to_pose": true,
                    "target": target_name, "bones": bones_hit,
                    "max_reach_error_m": (reach_err * 10000.0).round() / 10000.0,
                    "op_ms": ms(t0)
                });
                return attach_optional_render(state, cmd, resp, false, false);
            }

            if clip_name.is_empty() {
                return Err("anim_ik requires 'clip' (or pass pos=[x,y,z] with apply_pose=true for live posing)".into());
            }
            let orig_clip = state.scene.animations.get(&clip_name)
                .ok_or_else(|| format!("animation clip '{clip_name}' not found"))?.clone();
            let extend = b1(cmd.get("extend"), false);
            let ease_s = s1(cmd.get("ease"), "smooth").trim().to_ascii_lowercase();
            let ease_smooth = match ease_s.as_str() {
                "smooth" | "smoothstep" => true,
                "linear" => false,
                other => return Err(format!("unknown anim_ik ease '{other}'; valid: smooth, linear")),
            };
            let samples_opt = if let Some(sv) = cmd.get("samples").filter(|v| !v.is_null()) {
                Some(pos_usize_arg(Some(sv), 24, "samples")?)
            } else {
                None
            };
            let keys_arr = cmd.get("keys").and_then(|v| v.as_array())
                .ok_or("anim_ik requires 'keys': [[time, x, y, z], ...] or [{time, pos, weight?, end_rot_deg?}, ...]")?;
            let mut ik_keys: Vec<crate::rig::IkTargetKey> = Vec::with_capacity(keys_arr.len());
            let mut max_key_t = orig_clip.duration;
            for (idx, item) in keys_arr.iter().enumerate() {
                let (t, target, w, er) = if let Some(a) = item.as_array() {
                    if a.len() < 4 {
                        return Err(format!("anim_ik keys[{idx}] array requires [time, x, y, z] (optional 5th element weight)"));
                    }
                    let t = a[0].as_f64().ok_or_else(|| format!("anim_ik keys[{idx}][0] time must be number"))? as f32;
                    let x = a[1].as_f64().ok_or_else(|| format!("anim_ik keys[{idx}][1] x must be number"))? as f32;
                    let y = a[2].as_f64().ok_or_else(|| format!("anim_ik keys[{idx}][2] y must be number"))? as f32;
                    let z = a[3].as_f64().ok_or_else(|| format!("anim_ik keys[{idx}][3] z must be number"))? as f32;
                    let w = a.get(4).and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(default_weight);
                    if !(t.is_finite() && x.is_finite() && y.is_finite() && z.is_finite() && w.is_finite()) {
                        return Err(format!("anim_ik keys[{idx}] contains non-finite values"));
                    }
                    (t, Vec3::new(x, y, z), w.clamp(0.0, 1.0), default_end_rot)
                } else if let Some(obj) = item.as_object() {
                    let t = finite_f1(obj.get("time"), 0.0, "time")?;
                    let p_v = obj.get("pos").filter(|v| !v.is_null())
                        .or_else(|| obj.get("target").filter(|v| !v.is_null()))
                        .ok_or_else(|| format!("anim_ik keys[{idx}] object requires 'pos': [x, y, z]"))?;
                    let p = Vec3::from_arr(f3_strict(Some(p_v), [0.0; 3], "pos", false)?);
                    let w = finite_f1(obj.get("weight"), default_weight, "weight")?.clamp(0.0, 1.0);
                    let er = if let Some(ev) = obj.get("end_rot_deg").filter(|v| !v.is_null()) {
                        Some(f3_strict(Some(ev), [0.0; 3], "end_rot_deg", false)?)
                    } else {
                        default_end_rot
                    };
                    (t, p, w, er)
                } else {
                    return Err(format!("anim_ik keys[{idx}] must be [time, x, y, z] or {{time, pos}}"));
                };
                if t < 0.0 {
                    return Err(format!("anim_ik keys[{idx}] time {t} must be >= 0.0"));
                }
                if !extend && t > orig_clip.duration + 1e-4 {
                    return Err(format!("anim_ik keys[{idx}] time {t} exceeds clip '{clip_name}' duration {} (pass extend=true)", orig_clip.duration));
                }
                if extend && t > max_key_t { max_key_t = t; }
                ik_keys.push(crate::rig::IkTargetKey { time: t, target, weight: w, end_rot_deg: er });
            }
            let mut work_clip = orig_clip;
            work_clip.duration = max_key_t;
            let mut report = crate::rig::bake_anim_ik_clip(
                &rig, &mut work_clip, &target_name, &ik_keys, pole, keep_end_orient, ease_smooth, samples_opt, use_tail,
            )?;
            state.push_undo(&format!("anim_ik:{clip_name}:{target_name}"));
            state.scene.animations.insert(clip_name, work_clip);
            report["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: report, png_bytes: None })
        }
        "anim_preset" => {
            let preset = s1(cmd.get("preset").or_else(|| cmd.get("kind")), "walk");
            if !matches!(preset.to_ascii_lowercase().as_str(), "idle" | "walk" | "run" | "jump" | "wave" | "attack" | "celebrate") {
                return Err(format!("unknown anim_preset '{preset}'; valid presets: idle, walk, run, jump, wave, attack, celebrate"));
            }
            let clip_name = s1(cmd.get("name"), preset);
            let duration_opt = cmd.get("duration").and_then(|v| v.as_f64()).map(|v| v as f32);
            let stride = f1(cmd.get("stride"), 1.0);
            let arm_swing = f1(cmd.get("arm_swing"), 1.0);
            let bounce = f1(cmd.get("bounce").or_else(|| cmd.get("height")), 1.0);
            let lean_deg = f1(cmd.get("lean"), 0.0);
            let fps = f1(cmd.get("fps"), 24.0).clamp(6.0, 120.0);
            let rig = state.scene.rig.as_ref().ok_or("no rig initialized; call rig_template first")?;
            let clip = crate::rig::build_anim_preset(rig, Some(&state.scene), clip_name, preset, duration_opt, stride, arm_swing, bounce, lean_deg, fps);
            let kf_cnt = clip.keyframes.len();
            let dur = clip.duration;
            let looping = clip.looping;
            state.push_undo(&format!("anim_preset:{clip_name}"));
            state.scene.animations.insert(clip.name.clone(), clip);
            let resp = json!({
                "ok": true, "cmd": "anim_preset", "clip": clip_name, "preset": preset,
                "duration": dur, "looping": looping, "keyframes": kf_cnt, "op_ms": ms(t0)
            });
            Ok(ExecResult { json: resp, png_bytes: None })
        }
        "anim_list" => {
            let list: Vec<Value> = state.scene.animations.values().map(|c| {
                json!({ "name": c.name, "duration": c.duration, "fps": c.fps, "looping": c.looping, "keyframes": c.keyframes.len() })
            }).collect();
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "anim_list", "count": list.len(), "clips": list, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "anim_delete" => {
            let name = s1(cmd.get("clip").or_else(|| cmd.get("name")), "");
            if !state.scene.animations.contains_key(name) {
                return Err(format!("animation clip '{name}' not found"));
            }
            state.push_undo(&format!("anim_delete:{name}"));
            state.scene.animations.remove(name);
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "anim_delete", "removed": name, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "anim_diagnose" => {
            let clip_name = s1(cmd.get("clip").or_else(|| cmd.get("name")), "");
            let clip = state.scene.animations.get(clip_name).ok_or_else(|| format!("animation clip '{clip_name}' not found"))?;
            let floor_y = f1(cmd.get("floor_y"), crate::rig::default_char_floor_y(&state.scene));
            let (diags, _) = crate::rig::diagnose_animation(&state.scene, clip, floor_y);
            let err_cnt = diags.iter().filter(|d| d["severity"] == "error").count();
            let warn_cnt = diags.iter().filter(|d| d["severity"] == "warn").count();
            let has_err = err_cnt > 0;
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "anim_diagnose", "clip": clip_name,
                    "floor_y": floor_y, "pass": !has_err, "has_errors": has_err,
                    "error_count": err_cnt, "warning_count": warn_cnt,
                    "diagnostics": diags, "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "anim_sheet" => {
            sync_dirty_applied_textures(state);
            let clip_name = s1(cmd.get("clip").or_else(|| cmd.get("name")), "");
            let clip = state.scene.animations.get(clip_name).ok_or_else(|| format!("animation clip '{clip_name}' not found"))?.clone();
            let req_frames = u1(cmd.get("frames"), 8) as usize;
            let frames = req_frames.clamp(4, 16);
            let mut warnings: Vec<String> = Vec::new();
            if req_frames < 4 || req_frames > 16 {
                warnings.push(format!("anim_sheet frames clamped from {req_frames} to {frames} (limit 4..16)"));
            }
            let view = s1(cmd.get("view"), "hero");
            if !is_valid_view(view) {
                return Err(format!("unknown view '{view}'; valid: hero, front, back, left, right, top, bottom, angle, side, custom, ref"));
            }
            let yaw = cmd.get("yaw").and_then(|v| v.as_f64()).map(|v| v as f32);
            let pitch = cmd.get("pitch").and_then(|v| v.as_f64()).map(|v| v as f32);
            let mode_s = s1(cmd.get("mode"), "shaded");
            if !is_valid_render_mode(mode_s) {
                return Err(format!("unknown render mode '{mode_s}'"));
            }
            let mode = RenderMode::from_str(mode_s);
            let lighting = s1(cmd.get("lighting"), "studio");
            if !is_valid_lighting(lighting) {
                return Err(format!("unknown lighting preset '{lighting}'"));
            }
            let samples = pos_usize_arg(cmd.get("samples").or_else(|| cmd.get("spp")), 24, "samples")?.clamp(1, 512) as u32;
            let max_bounces = pos_usize_arg(cmd.get("bounces").or_else(|| cmd.get("max_bounces")), 5, "bounces")?.clamp(1, 12) as u32;
            let denoise = b1(cmd.get("denoise"), true);
            let show_skeleton = b1(cmd.get("skeleton"), false);
            let floor_y = f1(cmd.get("floor_y"), crate::rig::default_char_floor_y(&state.scene));
            let pw = u1(cmd.get("width"), 260) as u32;
            let ph = u1(cmd.get("height"), 260) as u32;
            let (png, mut meta) = crate::rig::render_anim_sheet(
                &state.scene, &clip, frames, view, yaw, pitch, mode, lighting, samples, max_bounces, denoise, show_skeleton, floor_y, pw, ph
            )?;
            if let Some(out_path) = cmd.get("out").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                let resolved = resolve_write_path(state, out_path, false)?;
                std::fs::write(&resolved, &png).map_err(|e| e.to_string())?;
                meta["saved_image"] = json!(resolved.display().to_string());
            }
            if !warnings.is_empty() {
                meta["warnings"] = json!(warnings);
            }
            meta["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: meta, png_bytes: Some(png) })
        }
        "anim_video" | "turntable" => {
            sync_dirty_applied_textures(state);
            let turntable = action == "turntable" || b1(cmd.get("turntable"), false);
            let clip_name = s1(cmd.get("clip").or_else(|| cmd.get("name")), "");
            let clip_opt = if !clip_name.is_empty() {
                Some(state.scene.animations.get(clip_name).ok_or_else(|| format!("animation clip '{clip_name}' not found"))?.clone())
            } else {
                None
            };
            let mut warnings: Vec<String> = Vec::new();
            let raw_fps = if let Some(v) = cmd.get("fps").filter(|v| !v.is_null()) {
                let f = v.as_f64().ok_or("anim_video 'fps' must be a positive number")?;
                if !f.is_finite() || f <= 0.0 {
                    return Err(format!("anim_video 'fps' must be positive (got {f})"));
                }
                f.round() as u32
            } else {
                clip_opt.as_ref().map(|c| c.fps.round() as u32).unwrap_or(24)
            };
            let fps = raw_fps.clamp(4, 60);
            if raw_fps < 4 || raw_fps > 60 {
                warnings.push(format!("anim_video fps clamped from {raw_fps} to {fps} (limit 4..60)"));
            }
            let raw_speed = if let Some(v) = cmd.get("speed").filter(|v| !v.is_null()) {
                let s = v.as_f64().ok_or("anim_video 'speed' must be a positive number")? as f32;
                if !s.is_finite() || s <= 0.0 {
                    return Err(format!("anim_video 'speed' must be positive (got {s})"));
                }
                s
            } else {
                1.0
            };
            let speed = raw_speed.clamp(0.1, 4.0);
            if raw_speed < 0.1 || raw_speed > 4.0 {
                warnings.push(format!("anim_video speed clamped from {raw_speed} to {speed} (limit 0.1..4.0)"));
            }
            let default_frames = clip_opt.as_ref().map(|c| (c.duration * fps as f32).round() as i64).unwrap_or(36).clamp(12, 96);
            let req_frames_i = if let Some(v) = cmd.get("frames").filter(|v| !v.is_null()) {
                let n = v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64))
                    .ok_or("anim_video 'frames' must be a positive integer")?;
                if n <= 0 {
                    return Err(format!("anim_video 'frames' must be positive (got {n})"));
                }
                n
            } else {
                default_frames
            };
            let frames = (req_frames_i as usize).clamp(2, 600);
            if req_frames_i < 2 || req_frames_i > 600 {
                warnings.push(format!("anim_video frames clamped from {req_frames_i} to {frames} (limit 2..600)"));
            }
            let view = s1(cmd.get("view"), "hero");
            if !is_valid_view(view) {
                return Err(format!("unknown view '{view}'; valid: hero, front, back, left, right, top, bottom, angle, side, custom, ref"));
            }
            let yaw = cmd.get("yaw").and_then(|v| v.as_f64()).map(|v| v as f32);
            let pitch = cmd.get("pitch").and_then(|v| v.as_f64()).map(|v| v as f32);
            let fov = if let Some(fv) = cmd.get("fov").or_else(|| cmd.get("fov_deg")).filter(|v| !v.is_null()) {
                let f = fv.as_f64().ok_or("fov must be a finite number in (0, 180)")? as f32;
                if !f.is_finite() || f <= 0.0 || f >= 180.0 {
                    return Err(format!("fov must be in (0, 180) degrees (got {f})"));
                }
                Some(f.clamp(8.0, 110.0))
            } else {
                None
            };
            let fixed_dist_opt = cmd.get("dist").and_then(|v| v.as_f64()).filter(|v| v.is_finite() && *v > 1e-4).map(|v| v as f32);
            let mode_s = s1(cmd.get("mode"), "shaded");
            if !is_valid_render_mode(mode_s) {
                return Err(format!("unknown render mode '{mode_s}'"));
            }
            let mode = RenderMode::from_str(mode_s);
            let lighting = s1(cmd.get("lighting"), "studio");
            if !is_valid_lighting(lighting) {
                return Err(format!("unknown lighting preset '{lighting}'"));
            }
            let show_skeleton = b1(cmd.get("skeleton"), false);
            let ao_rays = u1(cmd.get("ao_rays"), 8) as u32;
            let raw_w = u1(cmd.get("width"), 480) as u32;
            let raw_h = u1(cmd.get("height"), 480) as u32;
            let raw_qp = u1(cmd.get("qp"), 22) as i32;
            let w = raw_w.clamp(128, 1920);
            let h = raw_h.clamp(128, 1920);
            let qp = raw_qp.clamp(12, 42);
            if raw_w < 128 || raw_w > 1920 || raw_h < 128 || raw_h > 1920 {
                warnings.push(format!("anim_video dimensions clamped from {raw_w}x{raw_h} to {w}x{h} (limit 128..1920)"));
            }
            if raw_qp < 12 || raw_qp > 42 {
                warnings.push(format!("anim_video qp clamped from {raw_qp} to {qp} (limit 12..42)"));
            }
            let use_ref_cam = b1(cmd.get("use_ref_camera"), false) || view.eq_ignore_ascii_case("ref");
            let custom_camera = if use_ref_cam {
                let rc = state.scene.ref_camera.clone().ok_or("use_ref_camera requires a solved ref_camera (call ref_solve_camera first)")?;
                Some(rc)
            } else if let Some(tgt_arr) = cmd.get("target").and_then(|v| v.as_array()).filter(|a| a.len() >= 3) {
                let (def_yaw, def_pitch) = match view.to_ascii_lowercase().as_str() {
                    "front" | "+z" => (0.0, 0.0),
                    "back" | "-z" => (180.0, 0.0),
                    "right" | "+x" => (90.0, 0.0),
                    "left" | "-x" => (-90.0, 0.0),
                    "top" | "+y" => (0.0, 85.0),
                    "bottom" | "-y" => (0.0, -85.0),
                    _ => (24.0, 14.0),
                };
                let bb = state.scene.bbox(None);
                let auto_d = if bb.is_valid() { (bb.size().len() * 1.6).max(0.2) } else { 3.0 };
                Some(crate::scene::RefCamera {
                    yaw_deg: yaw.unwrap_or(def_yaw),
                    pitch_deg: pitch.unwrap_or(def_pitch),
                    fov_deg: fov.unwrap_or(34.0),
                    dist: fixed_dist_opt.unwrap_or(auto_d),
                    target: [
                        tgt_arr[0].as_f64().unwrap_or(0.0) as f32,
                        tgt_arr[1].as_f64().unwrap_or(0.0) as f32,
                        tgt_arr[2].as_f64().unwrap_or(0.0) as f32,
                    ],
                    ortho: false,
                    aspect: w as f32 / h.max(1) as f32,
                    ortho_half_h: 0.0,
                })
            } else {
                None
            };
            let extra = crate::video::VideoExtraOpts {
                samples: pos_usize_arg(cmd.get("samples").or_else(|| cmd.get("spp")), 24, "samples")?.clamp(1, 512) as u32,
                max_bounces: pos_usize_arg(cmd.get("bounces").or_else(|| cmd.get("max_bounces")), 5, "bounces")?.clamp(1, 12) as u32,
                denoise: b1(cmd.get("denoise"), true),
                temporal_denoise: b1(cmd.get("temporal").or_else(|| cmd.get("temporal_denoise")), true),
                fov_deg: fov,
                fixed_dist: fixed_dist_opt,
                exposure: cmd.get("exposure").and_then(|v| v.as_f64()).filter(|v| v.is_finite()).map(|v| (v as f32).clamp(0.05, 16.0)),
                aperture: cmd.get("aperture").and_then(|v| v.as_f64()).filter(|v| v.is_finite()).map(|v| (v as f32).clamp(0.0, 2.0)),
                focus_dist: cmd.get("focus_dist").and_then(|v| v.as_f64()).filter(|v| v.is_finite()).map(|v| (v as f32).max(0.0)),
                custom_camera,
            };
            let default_out = if !clip_name.is_empty() { format!("{}.mp4", sanitize(clip_name)) } else { "turntable.mp4".to_string() };
            let raw_out = s1(cmd.get("out").or_else(|| cmd.get("path")), &default_out);
            let resolved = resolve_write_path(state, raw_out, false)?;
            let ext_l = resolved.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            if !matches!(ext_l.as_str(), "mp4" | "gif") {
                return Err(format!("unsupported video output extension '.{ext_l}'; supported formats: .mp4 (H.264), .gif"));
            }
            if ext_l == "mp4" && ((w % 2 != 0) || (h % 2 != 0)) {
                let ew = (w + 1) & !1;
                let eh = (h + 1) & !1;
                warnings.push(format!("H.264 MP4 requires even dimensions: rounded {w}x{h} to {ew}x{eh}"));
            }
            let mut info = crate::video::render_anim_video(
                &state.scene, clip_opt.as_ref(), turntable, frames, fps, speed, view, yaw, pitch,
                mode, lighting, show_skeleton, ao_rays, w, h, qp, &extra, &resolved
            )?;
            if !warnings.is_empty() {
                info["warnings"] = json!(warnings);
            }
            Ok(ExecResult { json: info, png_bytes: None })
        }

        // ==================== CUSTOM SCENE LIGHTS & ENVIRONMENT (PATHTRACE) ====================
        "light_add" => {
            let name = s1(cmd.get("name"), "key_light").trim().to_string();
            if name.is_empty() {
                return Err("light_add requires a non-empty 'name'".into());
            }
            let kind = s1(cmd.get("kind").or_else(|| cmd.get("type")), "area").trim().to_ascii_lowercase();
            if !matches!(kind.as_str(), "area" | "rect" | "disk" | "disc" | "point" | "sphere" | "omni" | "sun" | "directional" | "dir") {
                return Err(format!("unknown light kind '{kind}'; valid: area, disk, point, sun"));
            }
            let pos = f3(cmd.get("pos"), [2.0, 2.5, 2.0]);
            let target = f3(cmd.get("target"), [0.0, 0.0, 0.0]);
            if !pos.iter().all(|v| v.is_finite()) || !target.iter().all(|v| v.is_finite()) {
                return Err("light_add 'pos' and 'target' must contain finite coordinates".into());
            }
            let color = color_arg_strict(cmd.get("color"), [1.0, 1.0, 1.0], "color")?;
            let raw_int = f1(cmd.get("intensity"), 12.0);
            let raw_size = f1(cmd.get("size").or_else(|| cmd.get("width")), 1.5);
            let raw_height = f1(cmd.get("height"), raw_size);
            if !raw_int.is_finite() || !raw_size.is_finite() || !raw_height.is_finite() {
                return Err("light_add 'intensity', 'size', and 'height' must be finite numbers".into());
            }
            let intensity = raw_int.clamp(0.0, 10000.0);
            let size = raw_size.clamp(0.01, 10000.0);
            let height = raw_height.clamp(0.01, 10000.0);
            let visible = b1(cmd.get("visible"), true);
            state.push_undo("light_add");
            state.scene.lights.retain(|l| l.name != name);
            state.scene.lights.push(SceneLight {
                name: name.clone(),
                kind: kind.clone(),
                pos,
                target,
                color,
                intensity,
                size,
                height,
                visible,
            });
            let resp = json!({
                "ok": true,
                "cmd": "light_add",
                "name": name,
                "kind": kind,
                "light_count": state.scene.lights.len(),
                "op_ms": ms(t0),
            });
            attach_optional_render(state, cmd, resp, false, false)
        }
        "light_list" => {
            let list: Vec<Value> = state.scene.lights.iter().map(|l| json!({
                "name": l.name,
                "kind": l.kind,
                "pos": l.pos,
                "target": l.target,
                "color": l.color,
                "intensity": l.intensity,
                "size": l.size,
                "height": l.height,
                "visible": l.visible,
            })).collect();
            Ok(ExecResult {
                json: json!({
                    "ok": true,
                    "cmd": "light_list",
                    "light_count": list.len(),
                    "lights": list,
                }),
                png_bytes: None,
            })
        }
        "light_delete" => {
            let name = s1(cmd.get("name"), "");
            if !state.scene.lights.iter().any(|l| l.name == name) {
                return Err(format!("light '{name}' not found"));
            }
            state.push_undo("light_delete");
            state.scene.lights.retain(|l| l.name != name);
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "light_delete", "name": name, "light_count": state.scene.lights.len() }),
                png_bytes: None,
            })
        }
        "light_clear" => {
            let cleared = state.scene.lights.len();
            state.push_undo("light_clear");
            state.scene.lights.clear();
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "light_clear", "cleared": cleared }),
                png_bytes: None,
            })
        }
        "set_environment" => {
            // Validate ALL fields BEFORE push_undo and scene mutation (atomic on error!)
            let new_env_top = if let Some(v) = cmd.get("env_top").filter(|v| !v.is_null()) {
                Some(color_arg_strict(Some(v), [0.1, 0.12, 0.16], "env_top")?)
            } else { None };
            let new_env_bot = if let Some(v) = cmd.get("env_bot").filter(|v| !v.is_null()) {
                Some(color_arg_strict(Some(v), [0.14, 0.16, 0.2], "env_bot")?)
            } else { None };
            let new_floor_col = if let Some(v) = cmd.get("floor_color").filter(|v| !v.is_null()) {
                Some(color_arg_strict(Some(v), [0.18, 0.19, 0.22], "floor_color")?)
            } else { None };
            let finite_f32 = |key: &str| -> Result<Option<f32>, String> {
                match cmd.get(key) {
                    None | Some(Value::Null) => Ok(None),
                    Some(v) => {
                        let f = v.as_f64().ok_or_else(|| format!("set_environment '{key}' must be a number"))? as f32;
                        if !f.is_finite() {
                            return Err(format!("set_environment '{key}' must be finite"));
                        }
                        Ok(Some(f))
                    }
                }
            };
            let new_env_strength = finite_f32("env_strength")?.map(|v| v.clamp(0.0, 100.0));
            let new_floor_y = finite_f32("floor_y")?;
            let new_floor_rough = finite_f32("floor_roughness")?.map(|v| v.clamp(0.04, 1.0));
            let new_floor_metal = finite_f32("floor_metallic")?.map(|v| v.clamp(0.0, 1.0));
            let new_exposure = finite_f32("exposure")?.map(|v| v.clamp(0.05, 16.0));
            let new_aperture = finite_f32("aperture")?.map(|v| v.clamp(0.0, 2.0));
            let new_focus = finite_f32("focus_dist")?.map(|v| v.max(0.0));
            let new_floor_en = cmd.get("floor_enabled").and_then(|x| x.as_bool());

            state.push_undo("set_environment");
            let env = &mut state.scene.environment;
            if let Some(c) = new_env_top { env.env_top = Some(c); }
            if let Some(c) = new_env_bot { env.env_bot = Some(c); }
            if let Some(v) = new_env_strength { env.env_strength = v; }
            if let Some(b) = new_floor_en { env.floor_enabled = Some(b); }
            if let Some(v) = new_floor_y { env.floor_y = Some(v); }
            if let Some(c) = new_floor_col { env.floor_color = Some(c); }
            if let Some(v) = new_floor_rough { env.floor_roughness = Some(v); }
            if let Some(v) = new_floor_metal { env.floor_metallic = Some(v); }
            if let Some(v) = new_exposure { env.exposure = v; }
            if let Some(v) = new_aperture { env.aperture = v; }
            if let Some(v) = new_focus { env.focus_dist = v; }
            let resp = json!({
                "ok": true,
                "cmd": "set_environment",
                "environment": state.scene.environment,
                "op_ms": ms(t0),
            });
            attach_optional_render(state, cmd, resp, false, false)
        }

        // ==================== EXTERNAL IMPORT (.glb / .gltf / .obj / .stl) & REPAIR ====================
        "import_mesh" | "import" | "load_mesh" | "import_glb" | "import_obj" | "import_stl" => {
            let local_bk = if state.suppress_undo { Some(state.scene.clone()) } else { None };
            state.push_undo("import_mesh");
            match crate::import::cmd_import_mesh(state, cmd) {
                Ok(mut resp) => {
                    resp["op_ms"] = json!(ms(t0));
                    attach_optional_render(state, cmd, resp, false, true)
                }
                Err(e) => {
                    if let Some(bk) = local_bk { state.scene = bk; } else { state.undo(); }
                    Err(e)
                }
            }
        }
        "mesh_diagnose" => {
            let mut resp = crate::import::cmd_mesh_diagnose(state, cmd)?;
            resp["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: resp, png_bytes: None })
        }
        "mesh_repair" => {
            let local_bk = if state.suppress_undo { Some(state.scene.clone()) } else { None };
            state.push_undo("mesh_repair");
            match crate::import::cmd_mesh_repair(state, cmd) {
                Ok(mut resp) => {
                    resp["op_ms"] = json!(ms(t0));
                    attach_optional_render(state, cmd, resp, false, true)
                }
                Err(e) => {
                    if let Some(bk) = local_bk { state.scene = bk; } else { state.undo(); }
                    Err(e)
                }
            }
        }
        "split_islands" => {
            let local_bk = if state.suppress_undo { Some(state.scene.clone()) } else { None };
            state.push_undo("split_islands");
            match crate::import::cmd_split_islands(state, cmd) {
                Ok(mut resp) => {
                    resp["op_ms"] = json!(ms(t0));
                    attach_optional_render(state, cmd, resp, false, true)
                }
                Err(e) => {
                    if let Some(bk) = local_bk { state.scene = bk; } else { state.undo(); }
                    Err(e)
                }
            }
        }
        "bake_textures" => {
            let local_bk = if state.suppress_undo { Some(state.scene.clone()) } else { None };
            state.push_undo("bake_textures");
            match crate::import::cmd_bake_textures(state, cmd) {
                Ok(mut resp) => {
                    resp["op_ms"] = json!(ms(t0));
                    attach_optional_render(state, cmd, resp, false, true)
                }
                Err(e) => {
                    if let Some(bk) = local_bk { state.scene = bk; } else { state.undo(); }
                    Err(e)
                }
            }
        }

        // ==================== EXPORT (.glb / .obj / .stl) ====================
        "export" => {
            sync_dirty_applied_textures(state);
            let path_str = s1(cmd.get("path").or_else(|| cmd.get("out")), "");
            if path_str.is_empty() { return Err("export requires path (or out)".into()); }
            let path = resolve_write_path(state, path_str, false)?;
            let fmt = s1(cmd.get("format"), "").to_ascii_lowercase();
            let ext = if !fmt.is_empty() {
                fmt
            } else {
                path.extension().and_then(|s| s.to_str()).unwrap_or("glb").to_ascii_lowercase()
            };
            let bake_pose = b1(cmd.get("bake_pose"), false);
            let mut warnings: Vec<String> = Vec::new();
            let has_active_pose = !state.scene.active_pose.is_empty();
            let has_active_morphs = state.scene.parts.values().any(|p| p.mesh.morph_weights.values().any(|&w| w.abs() > 1e-6));
            match ext.as_str() {
                "obj" => {
                    if state.scene.parts.values().any(|p| p.visible && p.material.has_textures()) {
                        warnings.push("OBJ export writes geometry and vertex colors without .mtl/textures; export .glb to preserve PBR textures (or run bake_textures first to transfer albedo_tex to vertex colors)".into());
                    }
                    export_obj(&path, &state.scene)?;
                }
                "stl" => export_stl(&path, &state.scene)?,
                "glb" => {
                    if bake_pose && (has_active_pose || has_active_morphs) {
                        let mut posed = crate::rig::evaluate_scene_deforms(&state.scene).unwrap_or_else(|| state.scene.clone());
                        // Strip rig/skins/animations AND morph targets/weights from the baked copy so downstream glTF
                        // engines NEVER double-apply already-baked skeletal poses OR active morph targets!
                        posed.rig = None;
                        posed.active_pose.clear();
                        posed.animations.clear();
                        for part in posed.parts.values_mut() {
                            part.mesh.skin_joints.clear();
                            part.mesh.skin_weights.clear();
                            part.mesh.morph_targets.clear();
                            part.mesh.morph_weights.clear();
                        }
                        export_glb(&path, &posed)?;
                    } else {
                        if has_active_pose {
                            warnings.push("scene has an active pose; glTF/GLB exports rest-pose geometry with rig and animation clips (pass bake_pose=true or export .obj to freeze posed vertices)".into());
                        }
                        export_glb(&path, &state.scene)?;
                    }
                }
                other => return Err(format!("unsupported export format '{other}' (expected glb, obj, or stl)")),
            }
            let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            Ok(ExecResult {
                json: json!({
                    "ok": true,
                    "cmd": "export",
                    "format": ext,
                    "path": path.display().to_string(),
                    "bytes": size_bytes,
                    "verts": state.scene.total_verts(),
                    "tris": state.scene.total_tris(),
                    "warnings": warnings,
                    "op_ms": ms(t0),
                }),
                png_bytes: None,
            })
        }

        a if a.starts_with("tex_") => execute_tex_cmd(state, a, cmd, t0),

        _ => Err(format!("unknown command: {action}")),
    }
}

fn resolve_target_parts_readonly(state: &ProjectState, cmd: &Value) -> Result<Vec<String>, String> {
    let collect_pat = |pat: &str, out: &mut Vec<String>| -> Result<(), String> {
        if pat == "all" || pat == "*" {
            for k in state.scene.parts.keys() {
                if !out.contains(k) { out.push(k.clone()); }
            }
        } else if pat.contains('*') || pat.contains('?') {
            let mut matched = 0usize;
            for k in state.scene.parts.keys() {
                if glob_match(pat, k) {
                    if !out.contains(k) { out.push(k.clone()); }
                    matched += 1;
                }
            }
            if matched == 0 {
                return Err(format!("no parts matched pattern '{pat}'"));
            }
        } else if state.scene.parts.contains_key(pat) {
            if !out.iter().any(|x| x == pat) { out.push(pat.to_string()); }
        } else {
            return Err(format!("part '{pat}' not found"));
        }
        Ok(())
    };
    if let Some(arr) = cmd.get("parts").and_then(|v| v.as_array()) {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let n = item.as_str().ok_or("parts[] entries must be strings")?;
            collect_pat(n, &mut out)?;
        }
        if out.is_empty() { return Err("parts[] is empty".into()); }
        return Ok(out);
    }
    if let Some(grp) = cmd.get("group").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        let out: Vec<String> = state.scene.parts.iter()
            .filter(|(_, p)| p.group == grp)
            .map(|(n, _)| n.clone())
            .collect();
        if out.is_empty() { return Err(format!("no parts in group '{grp}'")); }
        return Ok(out);
    }
    let part_s = s1(cmd.get("part"), "all");
    let mut out = Vec::new();
    collect_pat(part_s, &mut out)?;
    Ok(out)
}

fn resolve_target_parts(state: &ProjectState, cmd: &Value) -> Result<Vec<String>, String> {
    let collect_pat = |pat: &str, out: &mut Vec<String>| -> Result<(), String> {
        if pat == "all" || pat == "*" {
            for (k, p) in &state.scene.parts {
                if !p.locked && !out.contains(k) { out.push(k.clone()); }
            }
        } else if pat.contains('*') || pat.contains('?') {
            let mut matched = 0usize;
            for (k, p) in &state.scene.parts {
                if glob_match(pat, k) {
                    matched += 1;
                    if !p.locked && !out.contains(k) { out.push(k.clone()); }
                }
            }
            if matched == 0 {
                return Err(format!("no parts matched pattern '{pat}'"));
            }
        } else if let Some(chk) = state.scene.parts.get(pat) {
            if chk.locked { return Err(format!("part '{pat}' is locked")); }
            if !out.iter().any(|x| x == pat) { out.push(pat.to_string()); }
        } else {
            return Err(format!("part '{pat}' not found"));
        }
        Ok(())
    };
    if let Some(arr) = cmd.get("parts").and_then(|v| v.as_array()) {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let n = item.as_str().ok_or("parts[] entries must be strings")?;
            collect_pat(n, &mut out)?;
        }
        if out.is_empty() { return Err("parts[] is empty".into()); }
        return Ok(out);
    }
    if let Some(grp) = cmd.get("group").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        let out: Vec<String> = state.scene.parts.iter()
            .filter(|(_, p)| p.group == grp && !p.locked)
            .map(|(n, _)| n.clone())
            .collect();
        if out.is_empty() { return Err(format!("no unlocked parts in group '{grp}'")); }
        return Ok(out);
    }
    let part_s = s1(cmd.get("part"), "all");
    let mut out = Vec::new();
    collect_pat(part_s, &mut out)?;
    Ok(out)
}

fn parse_uv_options(cmd: &Value, mode: &str) -> crate::modeling::UvOptions {
    let parse_vec2 = |v: Option<&Value>, def: [f32; 2]| -> [f32; 2] {
        match v {
            Some(x) if x.is_array() => {
                let a = x.as_array().unwrap();
                let x0 = a.first().and_then(|n| n.as_f64()).unwrap_or(def[0] as f64) as f32;
                let x1 = a.get(1).and_then(|n| n.as_f64()).unwrap_or(x0 as f64) as f32;
                [x0, x1]
            }
            Some(x) if x.is_number() => {
                let n = x.as_f64().unwrap_or(def[0] as f64) as f32;
                [n, n]
            }
            _ => def,
        }
    };
    let sc = parse_vec2(cmd.get("uv_scale").or_else(|| cmd.get("scale")), [1.0, 1.0]);
    let safe_sc = |v: f32| if v.abs() < 1e-4 { if v < 0.0 { -1e-4 } else { 1e-4 } } else { v };
    let off = parse_vec2(cmd.get("uv_offset").or_else(|| cmd.get("offset")), [0.0, 0.0]);
    let tile_size = f1(cmd.get("tile_size"), 1.0).max(1e-3);
    let rotate_deg = f1(
        cmd.get("uv_rotate_deg")
            .or_else(|| cmd.get("rotate_deg"))
            .or_else(|| cmd.get("rot_deg"))
            .or_else(|| cmd.get("angle_deg")),
        0.0,
    );
    let flip_u = b1(cmd.get("flip_u"), false);
    let flip_v = b1(cmd.get("flip_v"), false);
    crate::modeling::UvOptions {
        mode: mode.to_string(),
        scale_u: safe_sc(sc[0]),
        scale_v: safe_sc(sc[1]),
        tile_size,
        offset_u: off[0],
        offset_v: off[1],
        rotate_deg,
        flip_u,
        flip_v,
    }
}

fn parse_pts2(v: Option<&Value>) -> Result<Vec<[f32; 2]>, String> {
    let arr = v.and_then(|x| x.as_array()).ok_or("expected points array [[x,y], ...]")?;
    let mut out = Vec::with_capacity(arr.len());
    for p in arr {
        let a = p.as_array().ok_or("each point must be [x, y]")?;
        if a.len() < 2 { return Err("each point must have [x, y]".into()); }
        let x = a[0].as_f64().ok_or("point x must be number")? as f32;
        let y = a[1].as_f64().ok_or("point y must be number")? as f32;
        if !x.is_finite() || !y.is_finite() { return Err("point coordinates must be finite".into()); }
        out.push([x, y]);
    }
    Ok(out)
}

fn execute_tex_cmd(state: &mut ProjectState, action: &str, cmd: &Value, t0: Instant) -> Result<ExecResult, String> {
    use crate::tex2d::{
        DrawStyle, NormalFormat, ScalarBlend, TexCanvas, arc_path, build_text_path, circle_path,
        ellipse_path, fbm_tile, parse_blend_mode, parse_color_val, parse_svg_path, poly_to_path,
        render_uv_guide_ex, round_rect_path, voronoi_tile,
    };

    let tex_name = || s1(cmd.get("name").or_else(|| cmd.get("tex")), "").to_string();

    match action {
        "tex_fbm" => {
            let u = f1(cmd.get("u").or_else(|| cmd.get("x")), 0.0);
            let v = f1(cmd.get("v").or_else(|| cmd.get("y")), 0.0);
            let freq = f1(cmd.get("freq"), 4.0);
            let oct = u1(cmd.get("octaves").or_else(|| cmd.get("oct")), 4) as u32;
            let seed = u1(cmd.get("seed"), 1) as u32;
            let val = fbm_tile(u, v, freq, oct, seed);
            Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_fbm", "value": round4(val) }), png_bytes: None })
        }
        "tex_voronoi" => {
            let u = f1(cmd.get("u").or_else(|| cmd.get("x")), 0.0);
            let v = f1(cmd.get("v").or_else(|| cmd.get("y")), 0.0);
            let freq = f1(cmd.get("freq"), 6.0);
            let jitter = f1(cmd.get("jitter"), 0.9);
            let seed = u1(cmd.get("seed"), 1) as u32;
            let (dist, edge, cell) = voronoi_tile(u, v, freq, jitter, seed);
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "tex_voronoi", "dist": round4(dist), "edge": round4(edge), "cell": round4(cell) }),
                png_bytes: None,
            })
        }
        "tex_list" => {
            let canvases: Vec<Value> = state.tex_canvases.values().map(|c| {
                json!({
                    "name": c.name, "width": c.width, "height": c.height, "tile": c.tile,
                    "dirty": c.dirty, "normal_format": c.normal_format.as_str(),
                    "has_emissive": c.has_emissive, "has_alpha": c.has_alpha,
                    "seam_error_albedo": round4(c.seam_error_albedo),
                    "seam_error_height": round4(c.seam_error_height),
                })
            }).collect();
            let embedded: Vec<String> = state.scene.textures.keys().cloned().collect();
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "tex_list", "canvases": canvases, "scene_textures": embedded, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "tex_delete" => {
            let name = tex_name();
            if name.is_empty() { return Err("tex_delete requires 'name'".into()); }
            let removed = state.tex_canvases.remove(&name).is_some();
            Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_delete", "name": name, "removed": removed, "op_ms": ms(t0) }), png_bytes: None })
        }
        "tex_new" => {
            let name = tex_name();
            if name.is_empty() { return Err("tex_new requires 'name'".into()); }
            let sz = cmd.get("size").and_then(|v| v.as_f64()).map(|v| v.round().clamp(16.0, 2048.0) as u32);
            let w = cmd.get("width").and_then(|v| v.as_f64()).map(|v| v.round().clamp(16.0, 2048.0) as u32).or(sz).unwrap_or(512);
            let h = cmd.get("height").and_then(|v| v.as_f64()).map(|v| v.round().clamp(16.0, 2048.0) as u32).or(sz).unwrap_or(w);
            let tile = b1(cmd.get("tile"), true);
            let mut bg = parse_color_val(cmd.get("bg").or_else(|| cmd.get("color"))).unwrap_or([0.12, 0.14, 0.18, 1.0]);
            if let Some(a) = cmd.get("alpha").and_then(|v| v.as_f64()) {
                bg[3] = (a as f32).clamp(0.0, 1.0);
            }
            let bg_h = f1(cmd.get("bg_height").or_else(|| cmd.get("height_val")), 0.05);
            let bg_r = f1(cmd.get("rough").or_else(|| cmd.get("roughness")), 0.78);
            let bg_m = f1(cmd.get("metallic").or_else(|| cmd.get("metal")), 0.0);
            let bg_e = parse_color_val(cmd.get("emissive")).map(|c| [c[0], c[1], c[2]]).unwrap_or([0.0; 3]);
            let canvas = TexCanvas::new(&name, w, h, tile, bg, bg_h, bg_r, bg_m, bg_e)?;
            let (cw, ch) = (canvas.width, canvas.height);
            state.tex_canvases.insert(name.clone(), std::sync::Arc::new(canvas));
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "tex_new", "name": name, "width": cw, "height": ch, "tile": tile, "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "tex_load" => {
            let name = tex_name();
            let raw_path = s1(cmd.get("path"), "");
            if name.is_empty() || raw_path.is_empty() {
                return Err("tex_load requires 'name' and 'path'".into());
            }
            let path = resolve_read_path(state, raw_path)?;
            let img = load_image_rgba(&path)?;
            let channel = s1(cmd.get("channel"), "albedo");
            let tile = b1(cmd.get("tile"), true);
            if let Some(existing_arc) = state.tex_canvases.get_mut(&name) {
                std::sync::Arc::make_mut(existing_arc).load_channel_rgba(img.width, img.height, &img.rgba, channel)?;
            } else {
                let c = TexCanvas::from_loaded_image(&name, img.width, img.height, &img.rgba, tile, channel)?;
                state.tex_canvases.insert(name.clone(), std::sync::Arc::new(c));
            }
            let c = state.tex_canvases.get(&name).unwrap();
            Ok(ExecResult {
                json: json!({ "ok": true, "cmd": "tex_load", "name": name, "channel": channel, "width": c.width, "height": c.height, "path": path.display().to_string(), "op_ms": ms(t0) }),
                png_bytes: None,
            })
        }
        "tex_uv_guide" => {
            let part_s = s1(cmd.get("part"), "");
            if part_s.is_empty() { return Err("tex_uv_guide requires 'part'".into()); }
            let p = state.scene.parts.get(part_s).ok_or_else(|| format!("part '{part_s}' not found"))?;
            let sz = u1(cmd.get("size").or_else(|| cmd.get("width")), 512) as u32;
            let bg = s1(cmd.get("background").or_else(|| cmd.get("bg")), "none");
            let show_zones = b1(cmd.get("show_zones").or_else(|| cmd.get("zones")), true);
            let canvas_name = s1(cmd.get("canvas").or_else(|| cmd.get("tex")), "");
            let canvas_arc = if !canvas_name.is_empty() {
                Some(state.tex_canvases.get(canvas_name)
                    .ok_or_else(|| format!("texture canvas '{canvas_name}' not found"))?
                    .clone())
            } else {
                None
            };
            let (w, h, rgba) = render_uv_guide_ex(&p.mesh, sz, bg, canvas_arc.as_deref(), show_zones)?;
            let png = encode_png_bytes(w, h, &rgba)?;
            let out_s = s1(cmd.get("out"), "");
            let mut out_path = None;
            if !out_s.is_empty() {
                let op = resolve_write_path(state, out_s, false)?;
                std::fs::write(&op, &png).map_err(|e| format!("write failed: {e}"))?;
                out_path = Some(op.display().to_string());
            }
            let mut resp = json!({
                "ok": true, "cmd": "tex_uv_guide", "part": part_s,
                "background": bg, "show_zones": show_zones, "zones": p.mesh.zones.len(),
                "width": w, "height": h, "out": out_path, "op_ms": ms(t0),
            });
            if b1(cmd.get("include_base64"), false) {
                resp["png_base64"] = json!(crate::io::base64_encode(&png));
            }
            Ok(ExecResult { json: resp, png_bytes: Some(png) })
        }
        "tex_from_part" => {
            let name = tex_name();
            let part_s = s1(cmd.get("part"), "");
            if name.is_empty() || part_s.is_empty() {
                return Err("tex_from_part requires 'name' and 'part'".into());
            }
            let tile = b1(cmd.get("tile"), false);
            let p = state.scene.parts.get(part_s).ok_or_else(|| format!("part '{part_s}' not found"))?;
            let alb_k = p.material.albedo_tex.clone();
            let nrm_k = p.material.normal_tex.clone();
            let orm_k = p.material.mr_tex.clone();
            let em_k = p.material.emissive_tex.clone();
            let canvas = TexCanvas::from_scene_textures(
                &name, &state.scene,
                alb_k.as_deref(), nrm_k.as_deref(), orm_k.as_deref(), em_k.as_deref(),
                tile,
            )?;
            let (cw, ch, ha, he) = (canvas.width, canvas.height, canvas.has_alpha, canvas.has_emissive);
            state.tex_canvases.insert(name.clone(), std::sync::Arc::new(canvas));
            Ok(ExecResult {
                json: json!({
                    "ok": true, "cmd": "tex_from_part", "name": name, "part": part_s,
                    "width": cw, "height": ch, "has_alpha": ha, "has_emissive": he, "op_ms": ms(t0)
                }),
                png_bytes: None,
            })
        }
        "tex_apply" => {
            let name = tex_name();
            if name.is_empty() { return Err("tex_apply requires 'name' (or 'tex')".into()); }
            let has_canvas = state.tex_canvases.contains_key(&name);
            let scene_alb_key = format!("tex:{name}:albedo");
            let has_scene_tex = state.scene.textures.contains_key(&scene_alb_key);
            if !has_canvas && !has_scene_tex {
                return Err(format!("texture '{name}' not found in canvases or saved scene textures (create with tex_new/tex_load or recover with tex_from_part)"));
            }
            let explicit_uv_mode = cmd.get("uv_mode").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
            if let Some(um) = explicit_uv_mode {
                if !is_valid_uv_mode(um) {
                    return Err(format!("unknown uv_mode '{um}'"));
                }
            }
            let targets = resolve_target_parts(state, cmd)?;
            let n_scale = f1(cmd.get("normal_scale").or_else(|| cmd.get("normal_strength")), 1.0).clamp(0.0, 4.0);
            let rough_mul = f1(cmd.get("roughness_scale").or_else(|| cmd.get("roughness")), 1.0).clamp(0.02, 1.0);
            let metal_mul = f1(cmd.get("metallic_scale").or_else(|| cmd.get("metallic")), 1.0).clamp(0.0, 1.0);
            let em_str = f1(cmd.get("emissive_strength"), 1.2).max(0.0);
            let mut tex_warnings: Vec<String> = Vec::new();
            if cmd.get("roughness").is_some() && cmd.get("roughness_scale").is_none() && rough_mul < 0.99 {
                tex_warnings.push(format!(
                    "tex_apply 'roughness'={rough_mul:.2} multiplies the canvas ORM roughness map (effective = map * {rough_mul:.2}); omit roughness or pass 1.0 to use the canvas roughness directly"
                ));
            }
            let keep_vc = b1(cmd.get("keep_vertex_color"), false);
            let tint = parse_color_val(cmd.get("tint")).map(|c| [c[0], c[1], c[2]]);
            let alpha_mode_ov = cmd.get("alpha_mode").and_then(|v| v.as_str());
            // Push undo BEFORE mutating scene.textures or parts so undo restores everything atomically!
            state.push_undo(&format!("tex_apply:{name}"));
            let (k_alb, k_nrm, k_orm, k_em, has_alpha) = if has_canvas {
                let canvas = std::sync::Arc::make_mut(state.tex_canvases.get_mut(&name).unwrap());
                let (ka, kn, ko, ke) = canvas.register_into_scene(&mut state.scene)?;
                (ka, kn, ko, ke, canvas.has_alpha)
            } else {
                let kn = format!("tex:{name}:normal");
                let ko = format!("tex:{name}:orm");
                let ke = format!("tex:{name}:emissive");
                let ha = state.scene.textures.get(&scene_alb_key)
                    .map(|t| t.rgba.iter().skip(3).step_by(4).any(|&a| a < 250))
                    .unwrap_or(false);
                (
                    scene_alb_key,
                    if state.scene.textures.contains_key(&kn) { kn } else { String::new() },
                    if state.scene.textures.contains_key(&ko) { ko } else { String::new() },
                    if state.scene.textures.contains_key(&ke) { Some(ke) } else { None },
                    ha,
                )
            };
            let has_uv_xform = cmd.get("uv_scale").is_some()
                || cmd.get("scale").is_some()
                || cmd.get("uv_offset").is_some()
                || cmd.get("offset").is_some()
                || cmd.get("uv_rotate_deg").is_some()
                || cmd.get("rotate_deg").is_some()
                || cmd.get("rot_deg").is_some()
                || cmd.get("angle_deg").is_some()
                || cmd.get("flip_u").is_some()
                || cmd.get("flip_v").is_some();
            let mut unwrapped = 0usize;
            for tn in &targets {
                let p = state.scene.parts.get_mut(tn).unwrap();
                if let Some(um) = explicit_uv_mode {
                    let uv_opts = parse_uv_options(cmd, um);
                    crate::modeling::uv_unwrap_mesh_ex(&mut p.mesh, &uv_opts);
                    p.uv_recipe = Some(crate::scene::UvRecipe {
                        mode: uv_opts.mode, tile_size: uv_opts.tile_size, scale_u: uv_opts.scale_u, scale_v: uv_opts.scale_v,
                        offset_u: uv_opts.offset_u, offset_v: uv_opts.offset_v, rotate_deg: uv_opts.rotate_deg, flip_u: uv_opts.flip_u, flip_v: uv_opts.flip_v,
                    });
                    unwrapped += 1;
                } else if p.mesh.uvs.len() != p.mesh.positions.len() {
                    let uv_opts = parse_uv_options(cmd, "world_box");
                    crate::modeling::uv_unwrap_mesh_ex(&mut p.mesh, &uv_opts);
                    p.uv_recipe = Some(crate::scene::UvRecipe {
                        mode: uv_opts.mode, tile_size: uv_opts.tile_size, scale_u: uv_opts.scale_u, scale_v: uv_opts.scale_v,
                        offset_u: uv_opts.offset_u, offset_v: uv_opts.offset_v, rotate_deg: uv_opts.rotate_deg, flip_u: uv_opts.flip_u, flip_v: uv_opts.flip_v,
                    });
                    unwrapped += 1;
                } else {
                    p.mesh.resolve_periodic_uvs();
                    if has_uv_xform {
                        let uv_opts = parse_uv_options(cmd, "");
                        let _ = crate::modeling::uv_transform_mesh(
                            &mut p.mesh,
                            uv_opts.scale_u,
                            uv_opts.scale_v,
                            uv_opts.offset_u,
                            uv_opts.offset_v,
                            uv_opts.rotate_deg,
                            uv_opts.flip_u,
                            uv_opts.flip_v,
                        );
                    }
                }
                if !keep_vc {
                    let vc = tint.unwrap_or([1.0, 1.0, 1.0]);
                    for c in &mut p.mesh.colors { *c = vc; }
                    p.mesh.face_colors.clear();
                }
                p.material.albedo_tex = Some(k_alb.clone());
                p.material.normal_tex = if k_nrm.is_empty() { None } else { Some(k_nrm.clone()) };
                p.material.normal_scale = n_scale;
                p.material.mr_tex = if k_orm.is_empty() { None } else { Some(k_orm.clone()) };
                p.material.roughness = rough_mul;
                p.material.metallic = metal_mul;
                p.material.bump_type.clear();
                p.material.bump_strength = 0.0;
                if let Some(ref ke) = k_em {
                    p.material.emissive_tex = Some(ke.clone());
                    p.material.emissive = [1.0, 1.0, 1.0];
                    p.material.emissive_strength = em_str;
                } else {
                    if p.material.emissive_tex.is_some() {
                        p.material.emissive = [0.0, 0.0, 0.0];
                        p.material.emissive_strength = 0.0;
                    }
                    p.material.emissive_tex = None;
                }
                if let Some(am) = alpha_mode_ov {
                    p.material.alpha_mode = am.to_ascii_uppercase();
                } else if has_alpha {
                    p.material.alpha_mode = "MASK".into();
                } else if p.material.alpha_mode == "MASK" {
                    p.material.alpha_mode = "OPAQUE".into();
                }
            }
            let mut resp = json!({
                "ok": true, "cmd": "tex_apply", "tex": name, "parts": targets.len(),
                "unwrapped": unwrapped, "normal_scale": n_scale,
                "roughness_scale": rough_mul, "metallic_scale": metal_mul, "op_ms": ms(t0)
            });
            if !tex_warnings.is_empty() {
                resp["warnings"] = json!(tex_warnings);
            }
            attach_optional_render(state, cmd, resp, false, false)
        }
        "tex_displace" => {
            let part_name = s1(cmd.get("part"), "");
            let cname = s1(cmd.get("canvas").or_else(|| cmd.get("tex")).or_else(|| cmd.get("name")), "");
            if part_name.is_empty() || cname.is_empty() {
                return Err("tex_displace requires 'part' and 'canvas' (or 'tex')".into());
            }
            let canvas_arc = state.tex_canvases.get(cname)
                .ok_or_else(|| format!("texture canvas '{cname}' not found"))?.clone();
            let channel = s1(cmd.get("channel"), "height");
            let strength_m = finite_f1(cmd.get("strength_m").or_else(|| cmd.get("strength")), 0.005, "strength_m")?;
            let mid_level = finite_f1(cmd.get("mid_level"), 0.5, "mid_level")?;
            let adaptive_subdiv = b1(cmd.get("adaptive_subdiv"), false);
            let max_levels = nonneg_u32_arg(cmd.get("max_levels").or_else(|| cmd.get("levels")), 1, "max_levels")?.clamp(1, 2);
            let grad_thr = finite_f1(cmd.get("grad_threshold"), 0.08, "grad_threshold")?;
            let mask_zone = cmd.get("mask_zone").and_then(|v| v.as_str()).map(|s| s.trim()).filter(|s| !s.is_empty());
            let mask_feather = nonneg_u32_arg(cmd.get("mask_feather"), 2, "mask_feather")?.min(16);
            let mut work = {
                let chk = state.scene.parts.get(part_name).ok_or_else(|| format!("part '{part_name}' not found"))?;
                if chk.locked { return Err(format!("part '{part_name}' is locked")); }
                chk.mesh.clone()
            };
            let mut report = crate::aaa_modeling::tex_displace_mesh(
                &mut work, &canvas_arc, channel, strength_m, mid_level, adaptive_subdiv, max_levels, grad_thr, mask_zone, mask_feather,
            )?;
            state.push_undo(&format!("tex_displace:{part_name}"));
            let p = state.scene.parts.get_mut(part_name).unwrap();
            p.mesh = work;
            p.lattice = None;
            p.handles.clear();
            report["ok"] = json!(true);
            report["cmd"] = json!("tex_displace");
            report["part"] = json!(part_name);
            report["canvas"] = json!(cname);
            report["op_ms"] = json!(ms(t0));
            attach_optional_render(state, cmd, report, false, true)
        }
        "tex_zone_mask" => {
            let name = tex_name();
            let part_s = s1(cmd.get("part"), "");
            if name.is_empty() || part_s.is_empty() {
                return Err("tex_zone_mask requires 'name' (canvas) and 'part'".into());
            }
            if !state.tex_canvases.contains_key(&name) {
                return Err(format!("texture canvas '{name}' not found (create with tex_new first)"));
            }
            let zspec = if let Some(zs) = cmd.get("zone").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
                zs.trim().to_string()
            } else if let Some(arr) = cmd.get("zones").and_then(|v| v.as_array()) {
                arr.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>().join(",")
            } else {
                return Err("tex_zone_mask requires 'zone' (or 'zones')".into());
            };
            let mask_name = s1(cmd.get("mask_name"), &zspec).trim().to_string();
            let feather = nonneg_u32_arg(cmd.get("feather").or_else(|| cmd.get("mask_feather")), 1, "feather")?.min(16);
            let blur_px = finite_f1(cmd.get("blur_px").or_else(|| cmd.get("blur")), 0.0, "blur_px")?;
            let pad = nonneg_u32_arg(cmd.get("padding").or_else(|| cmd.get("pad")), 4, "padding")?;
            let write_ch = cmd.get("channel").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty());
            let mut canvas_arc = state.tex_canvases.remove(&name).unwrap();
            let res = std::sync::Arc::make_mut(&mut canvas_arc).bake_zone_mask_from_mesh(
                &state.scene, part_s, &zspec, &mask_name, feather, blur_px, pad, write_ch,
            );
            state.tex_canvases.insert(name, canvas_arc);
            let mut report = res?;
            report["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: report, png_bytes: None })
        }
        "tex_project_multiview" => {
            let name = tex_name();
            if name.is_empty() { return Err("tex_project_multiview requires destination canvas 'name'".into()); }
            if !state.tex_canvases.contains_key(&name) {
                return Err(format!("destination texture canvas '{name}' not found (create with tex_new first)"));
            }
            let targets = resolve_target_parts_readonly(state, cmd)?;
            let mut bb = crate::math::Aabb::empty();
            for tn in &targets {
                if let Some(p) = state.scene.parts.get(tn) { bb = bb.union(&p.mesh.bbox()); }
            }
            if !bb.is_valid() { return Err("tex_project_multiview target parts have no geometry".into()); }
            let def_sz = (bb.size().len() * 0.65).max(0.05);
            let views_arr = cmd.get("views").and_then(|v| v.as_array())
                .ok_or("tex_project_multiview requires 'views': [{decal, view?, dir?, origin?, size?, mirror_x?, opacity?}, ...]")?;
            let mut parsed_views = Vec::with_capacity(views_arr.len());
            for (vi, vv) in views_arr.iter().enumerate() {
                let obj = vv.as_object().ok_or_else(|| format!("views[{vi}] must be an object"))?;
                let dname = s1(obj.get("decal").or_else(|| obj.get("source")).or_else(|| obj.get("canvas")), "");
                if dname.is_empty() { return Err(format!("views[{vi}] requires 'decal' canvas name")); }
                let decal_c = state.tex_canvases.get(dname)
                    .ok_or_else(|| format!("views[{vi}] decal canvas '{dname}' not found"))?.as_ref().clone();
                let view_str = s1(obj.get("view"), "front").trim().to_ascii_lowercase();
                let def_dir = match view_str.as_str() {
                    "back" | "-z" => [0.0f32, 0.0, 1.0],
                    "right" | "+x" => [-1.0, 0.0, 0.0],
                    "left" | "-x" => [1.0, 0.0, 0.0],
                    "top" | "+y" => [0.0, -1.0, 0.0],
                    "bottom" | "-y" => [0.0, 1.0, 0.0],
                    _ => [0.0, 0.0, -1.0],
                };
                let dir = Vec3::from_arr(f3_strict(obj.get("dir"), def_dir, "dir", false)?);
                let origin = Vec3::from_arr(f3_strict(obj.get("origin").or_else(|| obj.get("pos")), bb.center().to_arr(), "origin", false)?);
                let up = Vec3::from_arr(f3_strict(obj.get("up"), [0.0, 1.0, 0.0], "up", false)?);
                let (pw, ph) = match obj.get("size") {
                    Some(v) if v.is_array() => {
                        let a = v.as_array().unwrap();
                        let w0 = a.first().and_then(|x| x.as_f64()).unwrap_or(def_sz as f64) as f32;
                        let h0 = a.get(1).and_then(|x| x.as_f64()).unwrap_or(w0 as f64) as f32;
                        (w0, h0)
                    }
                    Some(v) if v.is_number() => { let s = v.as_f64().unwrap() as f32; (s, s) }
                    _ => (finite_f1(obj.get("width"), def_sz, "width")?, finite_f1(obj.get("height"), def_sz, "height")?),
                };
                let mirror_x = b1(obj.get("mirror_x"), false);
                let v_op = finite_f1(obj.get("opacity"), 1.0, "opacity")?;
                parsed_views.push((decal_c, origin, dir, up, pw, ph, mirror_x, v_op));
            }
            let blend_power = finite_f1(cmd.get("blend_power"), 3.0, "blend_power")?;
            let opacity = finite_f1(cmd.get("opacity").or_else(|| cmd.get("alpha")), 1.0, "opacity")?;
            let pad = nonneg_u32_arg(cmd.get("padding").or_else(|| cmd.get("pad")), 4, "padding")?;
            let mut canvas_arc = state.tex_canvases.remove(&name).unwrap();
            let res = std::sync::Arc::make_mut(&mut canvas_arc).project_multiview_from_mesh(
                &state.scene, &targets, &mut parsed_views, blend_power, opacity, pad,
            );
            state.tex_canvases.insert(name, canvas_arc);
            let mut report = res?;
            report["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: report, png_bytes: None })
        }
        "tex_bake_mesh" => {
            let name = tex_name();
            if name.is_empty() { return Err("tex_bake_mesh requires 'name'".into()); }
            if !state.tex_canvases.contains_key(&name) {
                return Err(format!("texture canvas '{name}' not found (create with tex_new first)"));
            }
            let targets = resolve_target_parts_readonly(state, cmd)?;
            let ao_rays = nonneg_u32_arg(cmd.get("ao_rays").or_else(|| cmd.get("rays")), 24, "ao_rays")?.clamp(4, 128);
            let ao_dist = cmd.get("ao_dist").or_else(|| cmd.get("dist")).and_then(|v| v.as_f64()).filter(|v| v.is_finite() && *v > 0.0).map(|v| v as f32);
            let self_only = b1(cmd.get("self_only"), false);
            let write_ao = b1(cmd.get("write_ao"), true);
            let curv_ch = cmd.get("curvature_channel").or_else(|| cmd.get("curv_channel")).and_then(|v| v.as_str()).filter(|s| !s.is_empty());
            let grad_ch = cmd.get("gradient_channel").or_else(|| cmd.get("grad_channel")).and_then(|v| v.as_str()).filter(|s| !s.is_empty());
            let bake_thickness = b1(cmd.get("bake_thickness"), true);
            let thickness_dist = cmd.get("thickness_dist").and_then(|v| v.as_f64()).filter(|v| v.is_finite() && *v > 0.0).map(|v| v as f32);
            let thick_ch = cmd.get("thickness_channel").or_else(|| cmd.get("thick_channel")).and_then(|v| v.as_str()).filter(|s| !s.is_empty());
            let padding = nonneg_u32_arg(cmd.get("padding").or_else(|| cmd.get("pad")), 8, "padding")?;
            let contrast = finite_f1(cmd.get("curvature_contrast").or_else(|| cmd.get("contrast")), 1.0, "curvature_contrast")?;
            let seed = nonneg_u32_arg(cmd.get("seed"), 1, "seed")?;
            let mut canvas_arc = state.tex_canvases.remove(&name).unwrap();
            let res = std::sync::Arc::make_mut(&mut canvas_arc).bake_from_mesh(
                &state.scene, &targets, ao_rays, ao_dist, self_only, write_ao, curv_ch, grad_ch,
                bake_thickness, thickness_dist, thick_ch, padding, contrast, seed,
            );
            state.tex_canvases.insert(name, canvas_arc);
            let mut report = res?;
            report["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: report, png_bytes: None })
        }
        "tex_project" => {
            let name = tex_name();
            if name.is_empty() { return Err("tex_project requires destination canvas 'name'".into()); }
            let decal_name = s1(cmd.get("decal").or_else(|| cmd.get("source")).or_else(|| cmd.get("from")), "").to_string();
            if decal_name.is_empty() { return Err("tex_project requires source 'decal' canvas name".into()); }
            if decal_name == name { return Err("tex_project source 'decal' must differ from destination 'name'".into()); }
            if !state.tex_canvases.contains_key(&name) {
                return Err(format!("destination texture canvas '{name}' not found (create with tex_new first)"));
            }
            if !state.tex_canvases.contains_key(&decal_name) {
                return Err(format!("decal texture canvas '{decal_name}' not found (create with tex_new/tex_load first)"));
            }
            let targets = resolve_target_parts_readonly(state, cmd)?;
            let mut bb = crate::math::Aabb::empty();
            for tn in &targets {
                if let Some(p) = state.scene.parts.get(tn) {
                    let pb = p.mesh.bbox();
                    if pb.is_valid() {
                        bb.expand(pb.min);
                        bb.expand(pb.max);
                    }
                }
            }
            if !bb.is_valid() {
                return Err("tex_project target parts have no geometry".into());
            }
            let view_str = s1(cmd.get("view"), "front").trim().to_ascii_lowercase();
            let default_dir = match view_str.as_str() {
                "back" | "-z" => [0.0f32, 0.0, 1.0],
                "right" | "+x" => [-1.0, 0.0, 0.0],
                "left" | "-x" => [1.0, 0.0, 0.0],
                "top" | "+y" => [0.0, -1.0, 0.0],
                "bottom" | "-y" => [0.0, 1.0, 0.0],
                "front" | "+z" => [0.0, 0.0, -1.0],
                other => return Err(format!("unknown tex_project view '{other}'; valid: front, back, left, right, top, bottom")),
            };
            let dir = Vec3::from_arr(f3_strict(cmd.get("dir"), default_dir, "dir", false)?);
            let origin = Vec3::from_arr(f3_strict(cmd.get("origin").or_else(|| cmd.get("pos")), bb.center().to_arr(), "origin", false)?);
            let up = Vec3::from_arr(f3_strict(cmd.get("up"), [0.0, 1.0, 0.0], "up", false)?);
            let def_sz = (bb.size().len() * 0.65).max(0.05);
            let (mut proj_w, mut proj_h) = match cmd.get("size") {
                None | Some(Value::Null) => (def_sz, def_sz),
                Some(v) if v.is_array() => {
                    let a = v.as_array().unwrap();
                    if a.is_empty() { return Err("invalid size: array cannot be empty".into()); }
                    let w0 = a[0].as_f64().ok_or("invalid size[0]: expected number")? as f32;
                    let h0 = if let Some(v1) = a.get(1) {
                        v1.as_f64().ok_or("invalid size[1]: expected number")? as f32
                    } else {
                        w0
                    };
                    (w0, h0)
                }
                Some(v) if v.is_number() => {
                    let s = v.as_f64().unwrap() as f32;
                    (s, s)
                }
                _ => return Err("invalid size: expected positive number or [width, height]".into()),
            };
            if let Some(wv) = cmd.get("width").filter(|v| !v.is_null()) { proj_w = finite_f1(Some(wv), proj_w, "width")?; }
            if let Some(hv) = cmd.get("height").filter(|v| !v.is_null()) { proj_h = finite_f1(Some(hv), proj_h, "height")?; }
            let max_angle_deg = finite_f1(cmd.get("max_angle_deg").or_else(|| cmd.get("max_angle")), 75.0, "max_angle_deg")?;
            let opacity = finite_f1(cmd.get("opacity").or_else(|| cmd.get("alpha")), 1.0, "opacity")?;
            let blend_s = s1(cmd.get("blend"), "replace").trim().to_ascii_lowercase();
            let blend = match blend_s.as_str() {
                "replace" | "normal" => ScalarBlend::Replace,
                "add" | "plus" => ScalarBlend::Add,
                "sub" | "subtract" => ScalarBlend::Sub,
                "mul" | "multiply" => ScalarBlend::Mul,
                "max" | "lighten" => ScalarBlend::Max,
                "min" | "darken" => ScalarBlend::Min,
                other => return Err(format!("unknown tex_project blend '{other}'; valid: replace, add, sub, mul, max, min")),
            };
            let padding = nonneg_u32_arg(cmd.get("padding").or_else(|| cmd.get("pad")), 4, "padding")?;
            let mirror_x = b1(cmd.get("mirror_x"), false);
            let project_height = cmd.get("project_height").and_then(|v| v.as_bool());
            let project_rough = cmd.get("project_rough").and_then(|v| v.as_bool());
            let project_metallic = cmd.get("project_metallic").and_then(|v| v.as_bool());
            let project_emissive = cmd.get("project_emissive").and_then(|v| v.as_bool());

            let mut canvas_arc = state.tex_canvases.remove(&name).unwrap();
            let mut decal_arc = state.tex_canvases.remove(&decal_name).unwrap();
            let res = std::sync::Arc::make_mut(&mut canvas_arc).project_decal_from_mesh(
                std::sync::Arc::make_mut(&mut decal_arc), &state.scene, &targets, origin, dir, up,
                proj_w, proj_h, max_angle_deg, opacity, blend,
                project_height, project_rough, project_metallic, project_emissive, mirror_x, padding,
            );
            state.tex_canvases.insert(decal_name, decal_arc);
            state.tex_canvases.insert(name, canvas_arc);
            let mut report = res?;
            report["op_ms"] = json!(ms(t0));
            Ok(ExecResult { json: report, png_bytes: None })
        }
        _ => {
            let name = tex_name();
            if name.is_empty() { return Err(format!("{action} requires 'name'")); }
            let canvas = std::sync::Arc::make_mut(
                state.tex_canvases.get_mut(&name)
                    .ok_or_else(|| format!("texture canvas '{name}' not found (create with tex_new first)"))?
            );

            match action {
                "tex_transform" => {
                    let (tx, ty) = if let Some(t) = cmd.get("translate").and_then(|v| v.as_array()) {
                        (t.first().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                         t.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32)
                    } else {
                        (f1(cmd.get("tx").or_else(|| cmd.get("x")), 0.0), f1(cmd.get("ty").or_else(|| cmd.get("y")), 0.0))
                    };
                    let rot = f1(
                        cmd.get("rotate_deg")
                            .or_else(|| cmd.get("rot_deg"))
                            .or_else(|| cmd.get("angle_deg"))
                            .or_else(|| cmd.get("angle"))
                            .or_else(|| cmd.get("rot")),
                        0.0,
                    );
                    let (sx, sy) = match cmd.get("scale") {
                        Some(v) if v.is_array() => {
                            let a = v.as_array().unwrap();
                            let s0 = a.first().and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
                            let s1 = a.get(1).and_then(|x| x.as_f64()).unwrap_or(s0 as f64) as f32;
                            (s0, s1)
                        }
                        Some(v) if v.is_number() => { let s = v.as_f64().unwrap_or(1.0) as f32; (s, s) }
                        _ => (f1(cmd.get("sx"), 1.0), f1(cmd.get("sy"), 1.0)),
                    };
                    canvas.push_transform(tx, ty, rot, sx, sy);
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_transform", "name": name }), png_bytes: None })
                }
                "tex_pop_transform" => {
                    canvas.pop_transform();
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_pop_transform", "name": name }), png_bytes: None })
                }
                "tex_reset_transform" => {
                    canvas.reset_transform();
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_reset_transform", "name": name }), png_bytes: None })
                }
                "tex_layer_begin" => {
                    canvas.layer_begin()?;
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_layer_begin", "name": name }), png_bytes: None })
                }
                "tex_layer_end" => {
                    let op = f1(cmd.get("opacity").or_else(|| cmd.get("alpha")), 1.0);
                    let blend = parse_blend_mode(s1(cmd.get("blend"), "normal"));
                    let blur = f1(cmd.get("blur"), 0.0);
                    canvas.layer_end(op, blend, blur)?;
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_layer_end", "name": name }), png_bytes: None })
                }
                "tex_clip" => {
                    let path = if let Some(d) = cmd.get("d").or_else(|| cmd.get("path")).and_then(|v| v.as_str()) {
                        parse_svg_path(d)?
                    } else if cmd.get("points").or_else(|| cmd.get("pts")).is_some() {
                        poly_to_path(&parse_pts2(cmd.get("points").or_else(|| cmd.get("pts")))?)?
                    } else if let Some(r) = cmd.get("r").or_else(|| cmd.get("radius")).and_then(|v| v.as_f64()) {
                        let cx = f1(cmd.get("cx").or_else(|| cmd.get("x")), canvas.width as f32 * 0.5);
                        let cy = f1(cmd.get("cy").or_else(|| cmd.get("y")), canvas.height as f32 * 0.5);
                        circle_path(cx, cy, r as f32).ok_or("invalid clip circle")?
                    } else if cmd.get("rx").is_some() {
                        let cx = f1(cmd.get("cx").or_else(|| cmd.get("x")), 0.0);
                        let cy = f1(cmd.get("cy").or_else(|| cmd.get("y")), 0.0);
                        ellipse_path(cx, cy, f1(cmd.get("rx"), 32.0), f1(cmd.get("ry"), 32.0)).ok_or("invalid clip ellipse")?
                    } else {
                        let x = f1(cmd.get("x"), 0.0);
                        let y = f1(cmd.get("y"), 0.0);
                        let w = f1(cmd.get("w").or_else(|| cmd.get("width")), canvas.width as f32);
                        let h = f1(cmd.get("h").or_else(|| cmd.get("height")), canvas.height as f32);
                        round_rect_path(x, y, w, h, f1(cmd.get("corner_radius"), 0.0)).ok_or("invalid clip rect")?
                    };
                    canvas.push_clip_path(&path)?;
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_clip", "name": name }), png_bytes: None })
                }
                "tex_unclip" => {
                    if b1(cmd.get("all"), false) { canvas.clear_clip(); } else { canvas.pop_clip(); }
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_unclip", "name": name }), png_bytes: None })
                }
                "tex_fill" => {
                    let style = DrawStyle::from_json(cmd);
                    let path = round_rect_path(0.0, 0.0, canvas.width as f32, canvas.height as f32, 0.0).ok_or("fill rect failed")?;
                    canvas.draw_path_multi(&path, &style);
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_fill", "name": name }), png_bytes: None })
                }
                "tex_poly" => {
                    let pts = parse_pts2(cmd.get("points").or_else(|| cmd.get("pts")))?;
                    let style = DrawStyle::from_json(cmd);
                    let bevel = f1(cmd.get("bevel"), 0.0);
                    let bevel_steps = u1(cmd.get("bevel_steps"), 9) as u32;
                    let bevel_edge_h = f1(cmd.get("bevel_edge_h"), 0.22);
                    let bevel_hl = parse_color_val(cmd.get("bevel_highlight"))
                        .map(|c| (c, f1(cmd.get("bevel_highlight_width"), 4.0)));
                    let tilt = cmd.get("tilt").and_then(|v| v.as_array()).and_then(|a| {
                        if a.len() >= 2 { Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32]) } else { None }
                    });
                    canvas.draw_poly(&pts, &style, bevel, bevel_steps, bevel_edge_h, bevel_hl, tilt)?;
                    if b1(cmd.get("clip_next"), false) {
                        let cp = poly_to_path(&pts)?;
                        canvas.push_clip_path(&cp)?;
                    }
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_poly", "name": name }), png_bytes: None })
                }
                "tex_path" => {
                    let d = s1(cmd.get("d").or_else(|| cmd.get("path")), "");
                    let path = parse_svg_path(d)?;
                    let mut style = DrawStyle::from_json(cmd);
                    if b1(cmd.get("stroke_only"), false) { style.stroke_only = true; }
                    canvas.draw_path_multi(&path, &style);
                    if b1(cmd.get("clip_next"), false) {
                        canvas.push_clip_path(&path)?;
                    }
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_path", "name": name }), png_bytes: None })
                }
                "tex_rect" | "tex_round_rect" => {
                    if cmd.get("rect").is_none()
                        && cmd.get("h").is_none()
                        && cmd.get("rect_height").is_none()
                        && cmd.get("height").and_then(|v| v.as_f64()).map(|v| v > 1.0).unwrap_or(false)
                    {
                        return Err(format!(
                            "{action}: 'height' is the PBR elevation [0..1] (got {}); use 'h' (or 'rect_height') for rectangle pixel height, and 'pbr_height' for PBR elevation",
                            cmd.get("height").unwrap()
                        ));
                    }
                    let (x, y, w, h) = if let Some(r) = cmd.get("rect").and_then(|v| v.as_array()) {
                        (r.first().and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                         r.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                         r.get(2).and_then(|v| v.as_f64()).unwrap_or(64.0) as f32,
                         r.get(3).and_then(|v| v.as_f64()).unwrap_or(64.0) as f32)
                    } else {
                        (f1(cmd.get("x"), 0.0), f1(cmd.get("y"), 0.0),
                         f1(cmd.get("w").or_else(|| cmd.get("width")), 64.0),
                         f1(cmd.get("h").or_else(|| cmd.get("rect_height")), 64.0))
                    };
                    let rad = f1(cmd.get("radius").or_else(|| cmd.get("r")), 0.0);
                    let path = round_rect_path(x, y, w, h, rad).ok_or("invalid rect")?;
                    let style = DrawStyle::from_json(cmd);
                    canvas.draw_path_multi(&path, &style);
                    if b1(cmd.get("clip_next"), false) { canvas.push_clip_path(&path)?; }
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": action, "name": name }), png_bytes: None })
                }
                "tex_circle" => {
                    let cx = f1(cmd.get("cx").or_else(|| cmd.get("x")), 0.0);
                    let cy = f1(cmd.get("cy").or_else(|| cmd.get("y")), 0.0);
                    let r = f1(cmd.get("r").or_else(|| cmd.get("radius")), 16.0);
                    let path = circle_path(cx, cy, r).ok_or("invalid circle")?;
                    let style = DrawStyle::from_json(cmd);
                    canvas.draw_path_multi(&path, &style);
                    if b1(cmd.get("clip_next"), false) { canvas.push_clip_path(&path)?; }
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_circle", "name": name }), png_bytes: None })
                }
                "tex_ellipse" => {
                    let cx = f1(cmd.get("cx").or_else(|| cmd.get("x")), 0.0);
                    let cy = f1(cmd.get("cy").or_else(|| cmd.get("y")), 0.0);
                    let rx = f1(cmd.get("rx"), 24.0);
                    let ry = f1(cmd.get("ry"), 16.0);
                    let ang = f1(cmd.get("angle_deg").or_else(|| cmd.get("angle")), 0.0);
                    let style = DrawStyle::from_json(cmd);
                    let path = ellipse_path(0.0, 0.0, rx, ry).ok_or("invalid ellipse")?;
                    canvas.push_transform(cx, cy, ang, 1.0, 1.0);
                    canvas.draw_path_multi(&path, &style);
                    if b1(cmd.get("clip_next"), false) { canvas.push_clip_path(&path)?; }
                    canvas.pop_transform();
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_ellipse", "name": name }), png_bytes: None })
                }
                "tex_arc" => {
                    let cx = f1(cmd.get("cx").or_else(|| cmd.get("x")), 0.0);
                    let cy = f1(cmd.get("cy").or_else(|| cmd.get("y")), 0.0);
                    let r = f1(cmd.get("r").or_else(|| cmd.get("radius")), 24.0);
                    let start = f1(cmd.get("start_deg"), 0.0);
                    let end = f1(cmd.get("end_deg"), 180.0);
                    let pie = b1(cmd.get("pie").or_else(|| cmd.get("closed")), false);
                    let path = arc_path(cx, cy, r, start, end, pie).ok_or("invalid arc")?;
                    let mut style = DrawStyle::from_json(cmd);
                    if !pie { style.stroke_only = true; }
                    canvas.draw_path_multi(&path, &style);
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_arc", "name": name }), png_bytes: None })
                }
                "tex_line" => {
                    let mut pb = tiny_skia::PathBuilder::new();
                    if cmd.get("points").or_else(|| cmd.get("pts")).is_some() {
                        let pts = parse_pts2(cmd.get("points").or_else(|| cmd.get("pts")))?;
                        if pts.len() < 2 { return Err("tex_line requires at least 2 points".into()); }
                        pb.move_to(pts[0][0], pts[0][1]);
                        if b1(cmd.get("smooth"), false) && pts.len() >= 3 {
                            for i in 1..(pts.len() - 1) {
                                let xc = (pts[i][0] + pts[i + 1][0]) * 0.5;
                                let yc = (pts[i][1] + pts[i + 1][1]) * 0.5;
                                pb.quad_to(pts[i][0], pts[i][1], xc, yc);
                            }
                            let last = pts[pts.len() - 1];
                            pb.line_to(last[0], last[1]);
                        } else {
                            for p in &pts[1..] { pb.line_to(p[0], p[1]); }
                        }
                    } else {
                        pb.move_to(f1(cmd.get("x0"), 0.0), f1(cmd.get("y0"), 0.0));
                        pb.line_to(f1(cmd.get("x1"), 64.0), f1(cmd.get("y1"), 64.0));
                    }
                    let path = pb.finish().ok_or("invalid line path")?;
                    let mut style = DrawStyle::from_json(cmd);
                    style.stroke_only = true;
                    if style.stroke.is_none() {
                        let col = parse_color_val(cmd.get("color")).unwrap_or([1.0, 1.0, 1.0, 1.0]);
                        let w = f1(cmd.get("width").or_else(|| cmd.get("line_width")), 2.0).max(0.2);
                        let dash: Vec<f32> = cmd.get("dash").and_then(|v| v.as_array())
                            .map(|a| a.iter().filter_map(|x| x.as_f64().map(|f| (f as f32).max(0.5))).collect())
                            .unwrap_or_default();
                        style.stroke = Some(crate::tex2d::StrokeSpec {
                            color: col, width: w, cap: tiny_skia::LineCap::Round, join: tiny_skia::LineJoin::Round, dash,
                        });
                    }
                    canvas.draw_path_multi(&path, &style);
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_line", "name": name }), png_bytes: None })
                }
                "tex_brush" => {
                    let x = f1(cmd.get("x"), 0.0);
                    let y = f1(cmd.get("y"), 0.0);
                    let len = f1(cmd.get("len").or_else(|| cmd.get("length")), 20.0);
                    let wid = f1(cmd.get("width").or_else(|| cmd.get("w")), 8.0);
                    let ang = f1(cmd.get("angle_deg").or_else(|| cmd.get("angle")), 0.0);
                    let style = DrawStyle::from_json(cmd);
                    canvas.draw_brush(x, y, len, wid, ang, &style);
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_brush", "name": name }), png_bytes: None })
                }
                "tex_blade" => {
                    let x = f1(cmd.get("x"), 0.0);
                    let y = f1(cmd.get("y"), 0.0);
                    let len = f1(cmd.get("len").or_else(|| cmd.get("length")), 24.0);
                    let wid = f1(cmd.get("width").or_else(|| cmd.get("w")), 6.0);
                    let ang = f1(cmd.get("angle_deg").or_else(|| cmd.get("angle")), -90.0);
                    let bend = f1(cmd.get("bend"), 0.0);
                    let cols: Vec<[f32; 4]> = cmd.get("colors").and_then(|v| v.as_array())
                        .map(|a| a.iter().filter_map(|x| parse_color_val(Some(x))).collect())
                        .unwrap_or_default();
                    let c0 = cols.first().copied().or_else(|| parse_color_val(cmd.get("color"))).unwrap_or([0.14, 0.30, 0.07, 1.0]);
                    let c1 = cols.get(1).copied().or_else(|| parse_color_val(cmd.get("color2"))).unwrap_or([0.30, 0.55, 0.12, 1.0]);
                    let c2 = cols.get(2).copied().or_else(|| parse_color_val(cmd.get("tip_color"))).unwrap_or([0.62, 0.80, 0.18, 1.0]);
                    let (h0, h1) = match cmd.get("height_range").or_else(|| cmd.get("height")) {
                        Some(v) if v.is_array() => {
                            let a = v.as_array().unwrap();
                            (a.first().and_then(|x| x.as_f64()).unwrap_or(0.35) as f32,
                             a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.75) as f32)
                        }
                        Some(v) if v.is_number() => { let hv = v.as_f64().unwrap_or(0.6) as f32; ((hv - 0.2).max(0.05), hv) }
                        _ => (0.35, 0.75),
                    };
                    let rough = f1(cmd.get("rough").or_else(|| cmd.get("roughness")), 0.72);
                    let style = DrawStyle::from_json(cmd);
                    canvas.draw_blade(x, y, len, wid, ang, bend, c0, c1, c2, h0, h1, rough, style.shadow);
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_blade", "name": name }), png_bytes: None })
                }
                "tex_crack" => {
                    let pts = parse_pts2(cmd.get("points").or_else(|| cmd.get("pts")))?;
                    let (w0, w1) = match cmd.get("width") {
                        Some(v) if v.is_array() => {
                            let a = v.as_array().unwrap();
                            (a.first().and_then(|x| x.as_f64()).unwrap_or(3.0) as f32,
                             a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.4) as f32)
                        }
                        Some(v) if v.is_number() => { let w = v.as_f64().unwrap_or(3.0) as f32; (w, (w * 0.15).max(0.3)) }
                        _ => (3.0, 0.4),
                    };
                    let col = parse_color_val(cmd.get("color")).unwrap_or([0.10, 0.07, 0.04, 0.88]);
                    let depth = f1(cmd.get("depth"), 0.55);
                    let rough = f1(cmd.get("rough").or_else(|| cmd.get("roughness")), 0.94);
                    canvas.draw_crack(&pts, w0, w1, col, depth, rough)?;
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_crack", "name": name }), png_bytes: None })
                }
                "tex_scatter" => {
                    let drawn = canvas.draw_scatter(cmd)?;
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_scatter", "name": name, "drawn": drawn, "op_ms": ms(t0) }), png_bytes: None })
                }
                "tex_text" => {
                    let text = s1(cmd.get("text"), "");
                    if text.is_empty() { return Err("tex_text requires non-empty 'text'".into()); }
                    let x = f1(cmd.get("x"), canvas.width as f32 * 0.5);
                    let y = f1(cmd.get("y"), canvas.height as f32 * 0.5);
                    let size = f1(cmd.get("size"), 36.0);
                    let align = s1(cmd.get("align"), "center");
                    let spacing = f1(cmd.get("letter_spacing"), 1.5);
                    let path = build_text_path(text, x, y, size, align, spacing).ok_or("empty text path")?;
                    let mut style = DrawStyle::from_json(cmd);
                    style.stroke_only = true;
                    if style.stroke.is_none() {
                        let col = parse_color_val(cmd.get("color")).unwrap_or([1.0, 1.0, 1.0, 1.0]);
                        let tw = f1(cmd.get("thickness").or_else(|| cmd.get("width")), (size * 0.12).max(1.5));
                        style.stroke = Some(crate::tex2d::StrokeSpec {
                            color: col, width: tw, cap: tiny_skia::LineCap::Round, join: tiny_skia::LineJoin::Round, dash: Vec::new(),
                        });
                    }
                    canvas.draw_path_multi(&path, &style);
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_text", "name": name }), png_bytes: None })
                }
                "tex_noise" => {
                    let kind = s1(cmd.get("kind").or_else(|| cmd.get("noise")), "fbm");
                    let channel = s1(cmd.get("channel"), "albedo");
                    let freq = f1(cmd.get("freq"), 6.0);
                    let octaves = u1(cmd.get("octaves").or_else(|| cmd.get("oct")), 4) as u32;
                    let seed = u1(cmd.get("seed"), 1) as u32;
                    let warp_amp = cmd.get("warp_amp").and_then(|v| v.as_f64()).map(|v| v as f32)
                        .unwrap_or_else(|| if kind.eq_ignore_ascii_case("wood") { 0.18 } else { 0.0 });
                    let warp_freq = f1(cmd.get("warp_freq"), 4.0);
                    let min_v = f1(cmd.get("min").or_else(|| cmd.get("min_val")), 0.0);
                    let max_v = f1(cmd.get("max").or_else(|| cmd.get("max_val")), 1.0);
                    let blend = ScalarBlend::from_str(s1(cmd.get("blend"), "replace"));
                    let alpha = f1(cmd.get("alpha"), 1.0);
                    let cols = f1(cmd.get("cols"), 4.0);
                    let rows = f1(cmd.get("rows"), 8.0);
                    let mortar = f1(cmd.get("mortar"), 0.05);
                    let ramp: Vec<(f32, [f32; 4])> = cmd.get("ramp").or_else(|| cmd.get("colors"))
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            let mut out = Vec::new();
                            let n = arr.len();
                            for (idx, it) in arr.iter().enumerate() {
                                if let Some(pair) = it.as_array() {
                                    if pair.len() == 2 {
                                        if let (Some(c), Some(t)) = (parse_color_val(Some(&pair[0])), pair[1].as_f64()) {
                                            out.push(((t as f32).clamp(0.0, 1.0), c)); continue;
                                        }
                                        if let (Some(t), Some(c)) = (pair[0].as_f64(), parse_color_val(Some(&pair[1]))) {
                                            out.push(((t as f32).clamp(0.0, 1.0), c)); continue;
                                        }
                                    }
                                }
                                if let Some(c) = parse_color_val(Some(it)) {
                                    out.push((if n > 1 { idx as f32 / (n - 1) as f32 } else { 0.0 }, c));
                                }
                            }
                            out.sort_by(|a, b| a.0.total_cmp(&b.0));
                            out
                        })
                        .unwrap_or_default();
                    let preserve_alpha = cmd.get("preserve_alpha").and_then(|v| v.as_bool());
                    let kept_alpha = canvas.draw_noise(kind, channel, freq, octaves, seed, warp_amp, warp_freq, min_v, max_v, &ramp, blend, alpha, cols, rows, mortar, preserve_alpha)?;
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_noise", "name": name, "kind": kind, "channel": channel, "preserve_alpha": kept_alpha, "op_ms": ms(t0) }), png_bytes: None })
                }
                "tex_expr" => {
                    let channel = s1(cmd.get("channel"), "albedo");
                    let expr = s1(cmd.get("expr"), "");
                    if expr.is_empty() { return Err("tex_expr requires 'expr'".into()); }
                    let blend = ScalarBlend::from_str(s1(cmd.get("blend"), "replace"));
                    let alpha = f1(cmd.get("alpha"), 1.0);
                    let preserve_alpha = cmd.get("preserve_alpha").and_then(|v| v.as_bool());
                    let kept_alpha = canvas.apply_expr(channel, expr, blend, alpha, preserve_alpha)?;
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_expr", "name": name, "channel": channel, "preserve_alpha": kept_alpha, "op_ms": ms(t0) }), png_bytes: None })
                }
                "tex_filter" => {
                    canvas.apply_filter(cmd)?;
                    Ok(ExecResult { json: json!({ "ok": true, "cmd": "tex_filter", "name": name, "op_ms": ms(t0) }), png_bytes: None })
                }
                "tex_bake" => {
                    let n_str = finite_f1(cmd.get("normal_strength").or_else(|| cmd.get("strength")), canvas.normal_strength, "normal_strength")?;
                    let n_fmt = cmd.get("normal_format").and_then(|v| v.as_str()).map(NormalFormat::from_str).unwrap_or(canvas.normal_format);
                    let smooth_h = nonneg_u32_arg(cmd.get("smooth_height"), 1, "smooth_height")?;
                    let ao_str = finite_f1(cmd.get("ao_strength"), 0.55, "ao_strength")?;
                    let ao_rad = nonneg_u32_arg(cmd.get("ao_radius"), 5, "ao_radius")?;
                    let ao_alb = finite_f1(cmd.get("ao_to_albedo"), 0.0, "ao_to_albedo")?;
                    let grain = finite_f1(cmd.get("micro_grain"), 0.0, "micro_grain")?;
                    let bleed = nonneg_u32_arg(cmd.get("alpha_bleed"), 8, "alpha_bleed")?;
                    if b1(cmd.get("recompute_normal"), false) {
                        canvas.has_external_normal = false;
                    }
                    canvas.bake(n_str, n_fmt, smooth_h, ao_str, ao_rad, ao_alb, grain, bleed);
                    let (sa, sh) = (round4(canvas.seam_error_albedo), round4(canvas.seam_error_height));
                    let (he, ha, nf, ab) = (canvas.has_emissive, canvas.has_alpha, canvas.normal_format.as_str().to_string(), canvas.last_alpha_bleed);
                    std::sync::Arc::make_mut(state.tex_canvases.get_mut(&name).unwrap()).register_into_scene(&mut state.scene)?;
                    Ok(ExecResult {
                        json: json!({
                            "ok": true, "cmd": "tex_bake", "name": name,
                            "normal_strength": n_str, "normal_format": nf,
                            "has_emissive": he, "has_alpha": ha, "alpha_bleed": ab,
                            "seam_error_albedo": sa, "seam_error_height": sh, "op_ms": ms(t0)
                        }),
                        png_bytes: None,
                    })
                }
                "tex_inspect" => {
                    let ns_opt = cmd.get("normal_strength").and_then(|v| v.as_f64()).map(|v| v as f32);
                    let nf_opt = cmd.get("normal_format").and_then(|v| v.as_str()).map(NormalFormat::from_str);
                    if ns_opt.is_some() || nf_opt.is_some() {
                        let ns = ns_opt.unwrap_or(canvas.normal_strength);
                        let nf = nf_opt.unwrap_or(canvas.normal_format);
                        canvas.rebake_preserving_params(ns, nf);
                    }
                    let view = s1(cmd.get("view"), "sheet");
                    let tile_2x2 = b1(cmd.get("tile_2x2"), canvas.tile);
                    let light = s1(cmd.get("light").or_else(|| cmd.get("lighting")), "sun");
                    let lp = f3(cmd.get("light_pos"), [0.35, 0.28, 0.28]);
                    let spec = f1(cmd.get("spec"), 0.38);
                    let sz = u1(cmd.get("size").or_else(|| cmd.get("width")), 384) as u32;
                    let (w, h, rgba) = canvas.render_inspect(view, tile_2x2, light, lp, spec, sz)?;
                    let (sa, sh, nf) = (round4(canvas.seam_error_albedo), round4(canvas.seam_error_height), canvas.normal_format.as_str().to_string());
                    let png = encode_png_bytes(w, h, &rgba)?;
                    let out_s = s1(cmd.get("out"), "");
                    let mut out_path = None;
                    if !out_s.is_empty() {
                        let op = resolve_write_path(state, out_s, false)?;
                        std::fs::write(&op, &png).map_err(|e| format!("write failed: {e}"))?;
                        out_path = Some(op.display().to_string());
                    }
                    let mut resp = json!({
                        "ok": true, "cmd": "tex_inspect", "name": name, "view": view,
                        "width": w, "height": h, "normal_format": nf,
                        "seam_error_albedo": sa, "seam_error_height": sh,
                        "out": out_path, "op_ms": ms(t0)
                    });
                    if b1(cmd.get("include_base64"), false) {
                        resp["png_base64"] = json!(crate::io::base64_encode(&png));
                    }
                    Ok(ExecResult { json: resp, png_bytes: Some(png) })
                }
                "tex_export" => {
                    let single_raw = s1(cmd.get("path").or_else(|| cmd.get("out")), "");
                    let single_map = cmd.get("map").and_then(|v| v.as_str()).unwrap_or("albedo");
                    let out_size = cmd.get("size").and_then(|v| v.as_f64()).map(|v| v.round().clamp(16.0, 2048.0) as u32);
                    let fmt_ov = cmd.get("normal_format").and_then(|v| v.as_str()).map(NormalFormat::from_str);

                    // Strictly validate prefix (never allow path separators, '..', drive colons, or NUL!)
                    let prefix_raw = s1(cmd.get("prefix"), &name);
                    if single_raw.is_empty() {
                        if prefix_raw.is_empty()
                            || prefix_raw.contains('/')
                            || prefix_raw.contains('\\')
                            || prefix_raw.contains("..")
                            || prefix_raw.contains(':')
                            || prefix_raw.contains('\0')
                        {
                            return Err(format!("invalid tex_export prefix '{prefix_raw}': must be a plain filename prefix without path separators or '..'"));
                        }
                    }

                    // Resolve EVERY output file path through resolve_write_path BEFORE writing anything!
                    let targets_to_write: Vec<(String, PathBuf)> = if !single_raw.is_empty() {
                        vec![(single_map.to_string(), resolve_write_path(state, single_raw, false)?)]
                    } else {
                        let dir_raw = s1(cmd.get("dir"), "");
                        let has_em = {
                            let c = std::sync::Arc::make_mut(state.tex_canvases.get_mut(&name).unwrap());
                            c.ensure_baked();
                            c.has_emissive
                        };
                        let maps: Vec<String> = if let Some(arr) = cmd.get("maps").and_then(|v| v.as_array()) {
                            arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()
                        } else {
                            let mut def = vec!["albedo".into(), "normal".into(), "roughness".into(), "height".into(), "ao".into(), "orm".into()];
                            if has_em { def.push("emissive".into()); }
                            def
                        };
                        let mut pairs = Vec::with_capacity(maps.len());
                        for m in maps {
                            let m_clean = m.trim().to_ascii_lowercase();
                            if m_clean.contains('/') || m_clean.contains('\\') || m_clean.contains("..") || m_clean.contains(':') {
                                return Err(format!("invalid map name '{m}'"));
                            }
                            let rel = if dir_raw.is_empty() {
                                format!("{prefix_raw}_{m_clean}.png")
                            } else {
                                format!("{}/{prefix_raw}_{m_clean}.png", dir_raw.trim_end_matches(['/', '\\']))
                            };
                            pairs.push((m_clean, resolve_write_path(state, &rel, false)?));
                        }
                        pairs
                    };

                    let canvas = std::sync::Arc::make_mut(state.tex_canvases.get_mut(&name).unwrap());
                    let written = canvas.export_resolved_pairs(&targets_to_write, out_size, fmt_ov)?;
                    Ok(ExecResult {
                        json: json!({ "ok": true, "cmd": "tex_export", "name": name, "files": written, "op_ms": ms(t0) }),
                        png_bytes: None,
                    })
                }
                _ => Err(format!("unknown texture command '{action}'")),
            }
        }
    }
}

fn hash_stage_key(prev: &str, name: &str, key: &Value) -> String {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100000001b3);
            h2 = h2.wrapping_mul(0x9e3779b97f4a7c15) ^ (b as u64).wrapping_add(0x517cc1b727220a95);
        }
    };
    feed(prev.as_bytes());
    feed(b"|");
    feed(name.as_bytes());
    feed(b"|");
    let ks = serde_json::to_string(key).unwrap_or_default();
    feed(ks.as_bytes());
    format!("{h1:016x}{h2:016x}")
}

fn ms(t0: Instant) -> f64 {
    (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0
}

fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f32) -> f32 {
    (v * 10000.0).round() / 10000.0
}
