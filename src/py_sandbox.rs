//! Real, ultra-lightweight, pure-Rust **Python 3.x sandbox** powered by **`pydantic/monty`**
//! (`monty 1.8.0-beta.4` + `monty-types 1.8.0-beta.4`) built specifically for AI agents!
//!
//! Features & Security:
//! - 100% pure Rust, zero C dependencies, zero `unsafe`, zero `tokio`, single standalone `.exe`!
//! - Real Python 3 syntax (`ruff` parser): `for idx, (a, b) in enumerate(...)`, negative slices,
//!   `.startswith()`/`.endswith()`, generator expressions (`sum(x for x in ...)`), `math`, `json`,
//!   `itertools`, `collections`, `functools`, `re`, `dataclasses`, f-strings, exceptions & more!
//! - Strict sandbox: ALL `OsCall`s (filesystem, network, subprocess) are rejected with `PermissionError`.
//! - Bounded resources: `ResourceTracker` caps memory (512 MB), recursion depth (256), and turn time (120 s).
//! - Direct synchronous `start`/`resume` bridge to `crate::engine::execute` in-process (zero IPC!).
//! - Atomic rollback: any Python or engine error restores `state.scene` & `state.ref_image` untouched!

use crate::engine::execute;
use crate::scene::ProjectState;
use monty::{MontyRun, RunProgress};
use monty_types::{
    CompileOptions, ExcType, ExtFunctionResult, MontyException, MontyObject, MontyUuid,
    NameLookupResult, ObjectRef, PrintWriter, ResourceLimits, ResourceTracker,
};
use serde_json::{Map, Value as Json, json};
use std::time::Duration;

#[allow(dead_code)]
pub struct SandboxOutput {
    pub stdout: Vec<String>,
    pub warnings: Vec<String>,
    pub last_png: Option<Vec<u8>>,
    pub steps: usize,
    pub calls: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct ScriptRunOpts {
    pub rollback: bool,
    pub nested: bool,
    pub external_tx: bool,
}

impl Default for ScriptRunOpts {
    fn default() -> Self {
        Self { rollback: true, nested: false, external_tx: false }
    }
}

const KARV_CMDS: &[&str] = &[
    "docs", "guide", "schema", "set_prelude", "get_prelude", "new", "exec", "batch",
    "stage", "stage_end", "module_begin", "module_end", "set_var", "get_var", "vars", "param", "include",
    "define_material", "bbox", "part_info", "bone_pos", "socket_pos", "surface_point", "attach_to_socket", "set_group",
    "clay_init", "clay_add", "clay_remove", "clay_build", "clay_list",
    "add_part", "loft", "extrude", "lathe", "hollow_frame", "gem", "wrap_band",
    "tube", "ribbon", "spike", "sweep", "body", "body_hull", "card", "leaf_card", "foliage_card", "mirror_part",
    "set_material", "material", "boolean", "bevel", "shell", "cut_mesh", "inset_extrude", "array", "array_curve",
    "zone_set", "zone_from_bones", "zone_list",
    "sculpt_curve", "deform_arap", "subdivide_zone", "fit_2d", "tex_displace", "inflate_2d_shape",
    "hair_groom", "fur_groom", "cloth_fit", "cloth_drape",
    "uv_unwrap", "uv_transform", "paint_wear", "displace_detail", "place_on", "align_part", "align", "scatter_on",
    "tex_new", "tex_load", "tex_from_part", "tex_list", "tex_delete",
    "tex_transform", "tex_pop_transform", "tex_reset_transform",
    "tex_layer_begin", "tex_layer_end", "tex_clip", "tex_unclip",
    "tex_fill", "tex_poly", "tex_path", "tex_rect", "tex_round_rect",
    "tex_circle", "tex_ellipse", "tex_arc", "tex_line",
    "tex_brush", "tex_blade", "tex_crack", "tex_scatter", "tex_text",
    "tex_noise", "tex_expr", "tex_filter",
    "tex_bake", "tex_bake_mesh", "tex_project", "tex_project_multiview", "tex_zone_mask", "tex_inspect", "tex_apply", "tex_export", "tex_uv_guide",
    "tex_fbm", "tex_voronoi",
    "morph_save", "morph_set", "morph_list",
    "rig_template", "rig_add_bone", "rig_remove_bone", "rig_add_socket", "rig_remove_socket", "rig_list", "rig_transform",
    "rig_bind_part", "rig_auto_bind", "rig_skin_part", "rig_transfer_weights", "rig_set_weights", "rig_apply_pose_as_rest", "pose_to_rest", "rig_inspect", "rig_xray",
    "pose_set", "pose_reset",
    "anim_create", "anim_keyframe", "anim_get", "anim_delete_keyframe", "anim_ik", "anim_preset", "anim_list", "anim_delete", "anim_diagnose", "anim_sheet", "anim_video", "turntable",
    "conform", "conform_group", "measure_gap", "contact", "sculpt", "paint_fill", "group_transform", "group_visible",
    "solo_group", "move_verts", "duplicate", "merge", "join", "transform", "rename", "visible",
    "shade", "recolor", "mirror", "delete", "list_parts", "subdivide", "decimate", "make_lods", "game_budget",
    "bake_ao", "symmetrize", "lattice_init", "lattice_move", "lattice_bake", "lattice_clear",
    "handles_init", "handles_list", "handle_move", "undo", "redo", "snapshot", "snap",
    "restore", "snapshots", "plan_set", "approve_part", "lock_part", "stage_status",
    "list_projects", "ref_set", "ref_calibrate", "ref_solve_camera", "ref_unproject",
    "ref_point", "ref_ruler", "caliper",
    "ref_measure_feature", "ref_analyze", "ref_trace_seed", "ref_trace_set",
    "ref_trace_edit", "ref_trace_clear", "ref_trace_view", "ref_trace_to_3d", "fit_to_ref", "ref_grid",
    "ref_pick", "ref_palette", "ref_crop", "ref_measure", "ref_contour", "ref_compare",
    "part_compare", "inspect", "diff", "export", "import_mesh", "mesh_diagnose",
    "mesh_repair", "split_islands", "bake_textures",
    "light_add", "light_list", "light_delete", "light_clear", "set_environment",
    "save", "open", "stats",
];

fn make_karv_module(params: &std::collections::BTreeMap<String, Json>) -> MontyObject {
    let id = MontyUuid::try_from_slice(&[0xC1, 0x5E, 0x10, 0x06, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
        .expect("static 16-byte uuid");
    let mut attrs: Vec<(MontyObject, MontyObject)> = KARV_CMDS
        .iter()
        .map(|&name| {
            (
                MontyObject::string(name),
                MontyObject::function(format!("karv.{name}"), None),
            )
        })
        .collect();
    let p_obj = MontyObject::dict(
        params
            .iter()
            .map(|(k, v)| (MontyObject::string(k.as_str()), json_to_obj(v))),
    );
    attrs.push((MontyObject::string("params"), p_obj));
    MontyObject::module("karv", id, attrs)
}

fn suggest_karv_cmd(unknown: &str) -> Option<&'static str> {
    let mut best: Option<(&'static str, usize)> = None;
    for &c in KARV_CMDS {
        let d = str_levenshtein(unknown, c);
        if d <= 3 && best.map(|(_, bd)| d < bd).unwrap_or(true) {
            best = Some((c, d));
        }
    }
    best.map(|(c, _)| c)
}

fn str_levenshtein(a: &str, b: &str) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

struct JsonBudget {
    nodes_left: usize,
    bytes_left: usize,
}

/// Convert Monty `ObjectRef` into `serde_json::Value`, rejecting NaN/Inf, unsupported types,
/// and exponential DAG memory amplification bombs (capped at 100k nodes / 16 MB / depth 64).
fn obj_to_json(obj: &ObjectRef<'_>, budget: &mut JsonBudget, depth: usize) -> Result<Json, String> {
    if depth > 64 {
        return Err("command argument nesting exceeds maximum depth (64)".into());
    }
    if budget.nodes_left == 0 {
        return Err("command argument payload too large (exceeded 100,000 JSON nodes)".into());
    }
    budget.nodes_left -= 1;
    if obj.type_name() == "NoneType" {
        return Ok(Json::Null);
    }
    if let Some(b) = obj.as_bool() {
        return Ok(Json::Bool(b));
    }
    if let Some(i) = obj.as_int() {
        return Ok(Json::Number(i.into()));
    }
    if let Some(f) = obj.as_float() {
        if !f.is_finite() {
            return Err(format!("non-finite float '{f}' is not allowed in karv commands"));
        }
        return serde_json::Number::from_f64(f)
            .map(Json::Number)
            .ok_or_else(|| format!("invalid float '{f}'"));
    }
    if let Some(s) = obj.as_str() {
        if s.len() > budget.bytes_left {
            return Err("command argument payload too large (exceeded 16 MB string limit)".into());
        }
        budget.bytes_left -= s.len();
        return Ok(Json::String(s.to_owned()));
    }
    if let Some(pairs) = obj.pairs() {
        let mut map = Map::new();
        for (k, v) in pairs {
            let key = k
                .as_str()
                .map(|s| s.to_owned())
                .unwrap_or_else(|| k.py_repr());
            if key.len() > budget.bytes_left {
                return Err("command argument payload too large (exceeded 16 MB limit)".into());
            }
            budget.bytes_left -= key.len();
            map.insert(key, obj_to_json(&v, budget, depth + 1)?);
        }
        return Ok(Json::Object(map));
    }
    if let Some(items) = obj.items() {
        let mut out = Vec::with_capacity(items.len().min(budget.nodes_left + 1));
        for it in &items {
            out.push(obj_to_json(it, budget, depth + 1)?);
        }
        return Ok(Json::Array(out));
    }
    Err(format!("unsupported argument type '{}' (expected None/bool/int/float/str/list/tuple/dict)", obj.type_name()))
}

/// Convert `serde_json::Value` back into native `MontyObject`.
fn json_to_obj(v: &Json) -> MontyObject {
    match v {
        Json::Null => MontyObject::none(),
        Json::Bool(b) => MontyObject::bool(*b),
        Json::Number(n) => {
            if let Some(i) = n.as_i64() {
                MontyObject::int(i)
            } else {
                MontyObject::float(n.as_f64().unwrap_or(0.0))
            }
        }
        Json::String(s) => MontyObject::string(s.as_str()),
        Json::Array(arr) => MontyObject::list(arr.iter().map(json_to_obj)),
        Json::Object(map) => MontyObject::dict(
            map.iter()
                .map(|(k, val)| (MontyObject::string(k.as_str()), json_to_obj(val))),
        ),
    }
}

/// Build the command JSON payload from `karv.<method>(*pos, **kw)`.
/// Strictly validates positional arity so extra positional arguments NEVER silently drop!
fn build_cmd_payload(method: &str, pos: &[Json], kw: &Map<String, Json>) -> Result<Json, String> {
    let mut obj = kw.clone();
    let bind_pos = |obj: &mut Map<String, Json>, names: &[&str]| -> Result<(), String> {
        if pos.len() > names.len() {
            return Err(format!(
                "karv.{method}() takes at most {} positional argument(s), got {} (pass extra options as keyword arguments)",
                names.len(),
                pos.len()
            ));
        }
        for (i, &k) in names.iter().enumerate() {
            if let Some(v) = pos.get(i) {
                obj.entry(k).or_insert_with(|| v.clone());
            }
        }
        Ok(())
    };
    match method {
        "exec" => {
            if pos.len() > 1 {
                return Err(format!("karv.exec() takes at most 1 positional argument, got {}", pos.len()));
            }
            if let Some(d) = pos.first().and_then(|v| v.as_object()) {
                for (k, v) in d {
                    obj.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
        }
        "batch" => {
            obj.insert("cmd".into(), json!("batch"));
            bind_pos(&mut obj, &["commands"])?;
        }
        "new" => {
            obj.insert("cmd".into(), json!("new"));
            bind_pos(&mut obj, &["name"])?;
        }
        "stage" => {
            obj.insert("cmd".into(), json!("stage"));
            bind_pos(&mut obj, &["name", "key"])?;
        }
        "stage_end" => {
            obj.insert("cmd".into(), json!("stage_end"));
            bind_pos(&mut obj, &["name"])?;
        }
        "module_begin" => {
            obj.insert("cmd".into(), json!("module_begin"));
            bind_pos(&mut obj, &["name"])?;
        }
        "module_end" => {
            obj.insert("cmd".into(), json!("module_end"));
            bind_pos(&mut obj, &["name"])?;
        }
        "set_var" => {
            obj.insert("cmd".into(), json!("set_var"));
            bind_pos(&mut obj, &["key", "value"])?;
        }
        "get_var" => {
            obj.insert("cmd".into(), json!("get_var"));
            bind_pos(&mut obj, &["key", "default"])?;
        }
        "vars" => {
            obj.insert("cmd".into(), json!("vars"));
            bind_pos(&mut obj, &[])?;
        }
        "define_material" => {
            obj.insert("cmd".into(), json!("define_material"));
            bind_pos(&mut obj, &["name", "preset"])?;
        }
        "zone_set" => {
            obj.insert("cmd".into(), json!("zone_set"));
            bind_pos(&mut obj, &["part", "zone"])?;
        }
        "zone_from_bones" => {
            obj.insert("cmd".into(), json!("zone_from_bones"));
            bind_pos(&mut obj, &["part", "min_weight"])?;
        }
        "zone_list" => {
            obj.insert("cmd".into(), json!("zone_list"));
            bind_pos(&mut obj, &["part"])?;
        }
        "sculpt_curve" => {
            obj.insert("cmd".into(), json!("sculpt_curve"));
            bind_pos(&mut obj, &["part", "points", "mode"])?;
        }
        "deform_arap" => {
            obj.insert("cmd".into(), json!("deform_arap"));
            bind_pos(&mut obj, &["part", "handles"])?;
        }
        "subdivide_zone" => {
            obj.insert("cmd".into(), json!("subdivide_zone"));
            bind_pos(&mut obj, &["part", "zone", "levels"])?;
        }
        "fit_2d" => {
            obj.insert("cmd".into(), json!("fit_2d"));
            bind_pos(&mut obj, &["part"])?;
        }
        "tex_displace" => {
            obj.insert("cmd".into(), json!("tex_displace"));
            bind_pos(&mut obj, &["part", "canvas", "strength_m"])?;
        }
        "inflate_2d_shape" => {
            obj.insert("cmd".into(), json!("inflate_2d_shape"));
            bind_pos(&mut obj, &["name", "mask_canvas", "thickness_m"])?;
        }
        "hair_groom" | "fur_groom" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["name", "scalp_part"])?;
        }
        "cloth_fit" | "cloth_drape" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["part", "target", "offset_mm"])?;
        }
        "rig_apply_pose_as_rest" | "pose_to_rest" => {
            obj.insert("cmd".into(), json!("rig_apply_pose_as_rest"));
            bind_pos(&mut obj, &[])?;
        }
        "rig_inspect" | "rig_xray" => {
            obj.insert("cmd".into(), json!("rig_inspect"));
            bind_pos(&mut obj, &["out", "zoom_bone"])?;
        }
        "tex_project_multiview" => {
            obj.insert("cmd".into(), json!("tex_project_multiview"));
            bind_pos(&mut obj, &["name", "part"])?;
        }
        "tex_zone_mask" => {
            obj.insert("cmd".into(), json!("tex_zone_mask"));
            bind_pos(&mut obj, &["name", "part", "zone"])?;
        }
        "bbox" | "part_info" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["part"])?;
        }
        "bone_pos" => {
            obj.insert("cmd".into(), json!("bone_pos"));
            bind_pos(&mut obj, &["bone", "posed"])?;
        }
        "socket_pos" => {
            obj.insert("cmd".into(), json!("socket_pos"));
            bind_pos(&mut obj, &["socket", "posed"])?;
        }
        "surface_point" => {
            obj.insert("cmd".into(), json!("surface_point"));
            bind_pos(&mut obj, &["target", "point"])?;
        }
        "attach_to_socket" => {
            obj.insert("cmd".into(), json!("attach_to_socket"));
            bind_pos(&mut obj, &["part", "socket"])?;
        }
        "set_group" => {
            obj.insert("cmd".into(), json!("set_group"));
            bind_pos(&mut obj, &["part", "group"])?;
        }
        "tex_from_part" => {
            obj.insert("cmd".into(), json!("tex_from_part"));
            bind_pos(&mut obj, &["name", "part"])?;
        }
        "anim_get" => {
            obj.insert("cmd".into(), json!("anim_get"));
            bind_pos(&mut obj, &["clip", "bone"])?;
        }
        "anim_delete_keyframe" => {
            obj.insert("cmd".into(), json!("anim_delete_keyframe"));
            bind_pos(&mut obj, &["clip", "bone", "time"])?;
        }
        "import_mesh" => {
            obj.insert("cmd".into(), json!("import_mesh"));
            bind_pos(&mut obj, &["path"])?;
        }
        "mesh_diagnose" | "mesh_repair" | "split_islands" | "bake_textures" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["part"])?;
        }
        "undo" | "redo" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["steps"])?;
        }
        "list_parts" => {
            obj.insert("cmd".into(), json!("list_parts"));
            bind_pos(&mut obj, &["group"])?;
        }
        "stats" | "summary" | "stage_status" | "list_projects" | "snapshots" | "tex_list" | "guide" | "get_prelude" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &[])?;
        }
        "snapshot" | "snap" | "restore" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["name"])?;
        }
        "add_part" => {
            obj.insert("cmd".into(), json!("add_part"));
            bind_pos(&mut obj, &["name", "kind"])?;
        }
        "loft" | "extrude" | "lathe" | "hollow_frame" | "gem" | "wrap_band" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["name"])?;
        }
        "tube" => {
            obj.insert("cmd".into(), json!("tube"));
            bind_pos(&mut obj, &["name", "points", "radius"])?;
        }
        "ribbon" => {
            obj.insert("cmd".into(), json!("ribbon"));
            bind_pos(&mut obj, &["name", "points", "width", "thickness"])?;
        }
        "spike" => {
            obj.insert("cmd".into(), json!("spike"));
            bind_pos(&mut obj, &["name", "base", "tip", "r_base"])?;
        }
        "sweep" => {
            obj.insert("cmd".into(), json!("sweep"));
            bind_pos(&mut obj, &["name", "path"])?;
        }
        "body" | "body_hull" => {
            obj.insert("cmd".into(), json!("body"));
            bind_pos(&mut obj, &["name", "plan", "top", "bottom"])?;
        }
        "card" | "leaf_card" | "foliage_card" => {
            obj.insert("cmd".into(), json!("card"));
            bind_pos(&mut obj, &["name", "width", "length"])?;
        }
        "mirror_part" => {
            obj.insert("cmd".into(), json!("mirror_part"));
            bind_pos(&mut obj, &["part", "to"])?;
        }
        "set_prelude" => {
            obj.insert("cmd".into(), json!("set_prelude"));
            bind_pos(&mut obj, &["code"])?;
        }
        "ref_solve_camera" => {
            obj.insert("cmd".into(), json!("ref_solve_camera"));
            bind_pos(&mut obj, &["pairs"])?;
        }
        "ref_unproject" => {
            obj.insert("cmd".into(), json!("ref_unproject"));
            bind_pos(&mut obj, &["x", "y", "plane_z"])?;
        }
        "duplicate" => {
            obj.insert("cmd".into(), json!("duplicate"));
            bind_pos(&mut obj, &["part", "to"])?;
        }
        "merge" | "join" => {
            obj.insert("cmd".into(), json!("merge"));
            bind_pos(&mut obj, &["into", "parts"])?;
        }
        "rename" => {
            obj.insert("cmd".into(), json!("rename"));
            bind_pos(&mut obj, &["part", "to"])?;
        }
        "cut_mesh" => {
            obj.insert("cmd".into(), json!("cut_mesh"));
            bind_pos(&mut obj, &["part", "to"])?;
        }
        "visible" => {
            obj.insert("cmd".into(), json!("visible"));
            bind_pos(&mut obj, &["part", "visible"])?;
        }
        "shade" => {
            obj.insert("cmd".into(), json!("shade"));
            bind_pos(&mut obj, &["part", "flat"])?;
        }
        "recolor" | "paint_fill" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["part", "color"])?;
        }
        "subdivide" => {
            obj.insert("cmd".into(), json!("subdivide"));
            bind_pos(&mut obj, &["part", "levels"])?;
        }
        "decimate" => {
            obj.insert("cmd".into(), json!("decimate"));
            bind_pos(&mut obj, &["part", "target_tris"])?;
        }
        "mirror" | "symmetrize" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["part", "axis"])?;
        }
        "transform" => {
            obj.insert("cmd".into(), json!("transform"));
            bind_pos(&mut obj, &["part", "translate"])?;
        }
        "move_verts" => {
            obj.insert("cmd".into(), json!("move_verts"));
            bind_pos(&mut obj, &["part", "delta"])?;
        }
        "clay_init" | "clay_build" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["part", "res"])?;
        }
        "clay_remove" => {
            obj.insert("cmd".into(), json!("clay_remove"));
            bind_pos(&mut obj, &["part", "id"])?;
        }
        "clay_list" => {
            obj.insert("cmd".into(), json!("clay_list"));
            bind_pos(&mut obj, &["part"])?;
        }
        "lattice_init" => {
            obj.insert("cmd".into(), json!("lattice_init"));
            bind_pos(&mut obj, &["part", "nx", "ny", "nz"])?;
        }
        "lattice_move" | "handle_move" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["part", "id", "delta"])?;
        }
        "handles_init" => {
            obj.insert("cmd".into(), json!("handles_init"));
            bind_pos(&mut obj, &["part", "count"])?;
        }
        "lattice_bake" | "lattice_clear" | "handles_list" | "delete" | "bake_ao" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["part"])?;
        }
        "plan_set" => {
            obj.insert("cmd".into(), json!("plan_set"));
            bind_pos(&mut obj, &["stages"])?;
        }
        "conform_group" => {
            obj.insert("cmd".into(), json!("conform_group"));
            bind_pos(&mut obj, &["parts", "target"])?;
        }
        "ref_palette" => {
            obj.insert("cmd".into(), json!("ref_palette"));
            bind_pos(&mut obj, &["count"])?;
        }
        "ref_measure" | "ref_measure_feature" | "ref_contour" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["crop"])?;
        }
        "part_compare" => {
            obj.insert("cmd".into(), json!("part_compare"));
            if pos.len() > 1 {
                return Err(format!("karv.part_compare() takes at most 1 positional argument, got {}", pos.len()));
            }
            if let Some(a) = pos.first() {
                if let Some(s) = a.as_str() {
                    if s.to_ascii_lowercase().ends_with(".png") {
                        obj.entry("out").or_insert_with(|| a.clone());
                    } else {
                        obj.entry("only_part").or_insert_with(|| a.clone());
                    }
                }
            }
        }
        "ref_compare" | "inspect" | "diff" | "ref_grid" | "ref_crop"
        | "ref_analyze" | "ref_trace_view" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["out"])?;
        }
        "ref_point" => {
            obj.insert("cmd".into(), json!("ref_point"));
            bind_pos(&mut obj, &["x", "y"])?;
        }
        "ref_calibrate" => {
            obj.insert("cmd".into(), json!("ref_calibrate"));
            bind_pos(&mut obj, &["height"])?;
        }
        "ref_ruler" | "caliper" => {
            obj.insert("cmd".into(), json!("ref_ruler"));
            if pos.len() > 5 {
                return Err(format!("karv.{method}() takes at most 5 positional arguments, got {}", pos.len()));
            }
            if pos.len() >= 4 && pos[0].is_number() {
                obj.insert("p0".into(), json!([pos[0], pos[1]]));
                obj.insert("p1".into(), json!([pos[2], pos[3]]));
                if let Some(lbl) = pos.get(4) {
                    obj.entry("label").or_insert_with(|| lbl.clone());
                }
            } else if pos.len() == 2 && pos[0].is_array() && pos[1].is_array() {
                obj.insert("p0".into(), pos[0].clone());
                obj.insert("p1".into(), pos[1].clone());
            } else if pos.len() == 1 {
                obj.insert("spans".into(), pos[0].clone());
            } else if !pos.is_empty() {
                return Err(format!("karv.{method}() invalid positional arguments (expected (x0,y0,x1,y1[,label]), (p0,p1), or (spans,))"));
            }
        }
        "ref_trace_seed" | "ref_trace_set" | "ref_trace_edit" | "ref_trace_clear" | "ref_trace_to_3d" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["name"])?;
        }
        "fit_to_ref" => {
            obj.insert("cmd".into(), json!("fit_to_ref"));
            bind_pos(&mut obj, &["part", "ref_crop"])?;
        }
        "approve_part" => {
            obj.insert("cmd".into(), json!("approve_part"));
            bind_pos(&mut obj, &["part", "iou"])?;
        }
        "lock_part" => {
            obj.insert("cmd".into(), json!("lock_part"));
            bind_pos(&mut obj, &["part", "lock"])?;
        }
        "schema" => {
            if let Some(prev) = obj.get("cmd").cloned() {
                if prev.as_str() != Some("schema") {
                    obj.entry("filter").or_insert(prev);
                }
            }
            obj.insert("cmd".into(), json!("schema"));
            bind_pos(&mut obj, &["filter"])?;
        }
        "ref_set" | "export" | "save" | "open" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["path"])?;
        }
        "ref_pick" => {
            obj.insert("cmd".into(), json!("ref_pick"));
            bind_pos(&mut obj, &["x", "y", "x1", "y1"])?;
        }
        "docs" => {
            if let Some(prev) = obj.get("cmd").cloned() {
                if prev.as_str() != Some("docs") {
                    obj.entry("command").or_insert(prev);
                }
            }
            obj.insert("cmd".into(), json!("docs"));
            bind_pos(&mut obj, &["topic"])?;
        }
        "measure_gap" | "contact" | "conform" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["part", "target"])?;
        }
        "set_material" | "material" => {
            obj.insert("cmd".into(), json!("set_material"));
            bind_pos(&mut obj, &["part", "preset"])?;
        }
        "boolean" => {
            obj.insert("cmd".into(), json!("boolean"));
            bind_pos(&mut obj, &["part", "other", "op"])?;
        }
        "bevel" => {
            obj.insert("cmd".into(), json!("bevel"));
            bind_pos(&mut obj, &["part", "width", "segments"])?;
        }
        "shell" => {
            obj.insert("cmd".into(), json!("shell"));
            bind_pos(&mut obj, &["part", "thickness"])?;
        }
        "inset_extrude" => {
            obj.insert("cmd".into(), json!("inset_extrude"));
            bind_pos(&mut obj, &["part", "inset", "extrude"])?;
        }
        "array" => {
            obj.insert("cmd".into(), json!("array"));
            bind_pos(&mut obj, &["part", "count", "offset"])?;
        }
        "array_curve" => {
            obj.insert("cmd".into(), json!("array_curve"));
            bind_pos(&mut obj, &["part", "path", "count"])?;
        }
        "uv_unwrap" => {
            obj.insert("cmd".into(), json!("uv_unwrap"));
            bind_pos(&mut obj, &["part", "mode"])?;
        }
        "uv_transform" | "make_lods" | "game_budget" | "paint_wear" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["part"])?;
        }
        "tex_new" => {
            obj.insert("cmd".into(), json!("tex_new"));
            bind_pos(&mut obj, &["name", "size"])?;
        }
        "tex_load" => {
            obj.insert("cmd".into(), json!("tex_load"));
            bind_pos(&mut obj, &["name", "path", "channel"])?;
        }
        "tex_poly" | "tex_crack" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["name", "points"])?;
        }
        "tex_path" => {
            obj.insert("cmd".into(), json!("tex_path"));
            bind_pos(&mut obj, &["name", "d"])?;
        }
        "tex_rect" | "tex_round_rect" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["name", "x", "y", "w", "h"])?;
        }
        "tex_circle" => {
            obj.insert("cmd".into(), json!("tex_circle"));
            bind_pos(&mut obj, &["name", "cx", "cy", "r"])?;
        }
        "tex_ellipse" => {
            obj.insert("cmd".into(), json!("tex_ellipse"));
            bind_pos(&mut obj, &["name", "cx", "cy", "rx", "ry"])?;
        }
        "tex_arc" => {
            obj.insert("cmd".into(), json!("tex_arc"));
            bind_pos(&mut obj, &["name", "cx", "cy", "r", "start_deg", "end_deg"])?;
        }
        "tex_line" => {
            obj.insert("cmd".into(), json!("tex_line"));
            if pos.len() == 2 {
                bind_pos(&mut obj, &["name", "points"])?;
            } else {
                bind_pos(&mut obj, &["name", "x0", "y0", "x1", "y1"])?;
            }
        }
        "tex_brush" | "tex_blade" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["name", "x", "y", "len", "width", "angle_deg"])?;
        }
        "tex_text" => {
            obj.insert("cmd".into(), json!("tex_text"));
            bind_pos(&mut obj, &["name", "text", "x", "y"])?;
        }
        "tex_noise" | "tex_scatter" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["name", "kind"])?;
        }
        "tex_expr" => {
            obj.insert("cmd".into(), json!("tex_expr"));
            bind_pos(&mut obj, &["name", "channel", "expr"])?;
        }
        "tex_filter" => {
            obj.insert("cmd".into(), json!("tex_filter"));
            bind_pos(&mut obj, &["name", "filter"])?;
        }
        "tex_apply" | "tex_bake_mesh" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["name", "part"])?;
        }
        "tex_uv_guide" => {
            obj.insert("cmd".into(), json!("tex_uv_guide"));
            bind_pos(&mut obj, &["part", "background", "size"])?;
        }
        "tex_fbm" => {
            obj.insert("cmd".into(), json!("tex_fbm"));
            bind_pos(&mut obj, &["u", "v", "freq", "octaves", "seed"])?;
        }
        "tex_voronoi" => {
            obj.insert("cmd".into(), json!("tex_voronoi"));
            bind_pos(&mut obj, &["u", "v", "freq", "jitter", "seed"])?;
        }
        "tex_fill" => {
            obj.insert("cmd".into(), json!("tex_fill"));
            bind_pos(&mut obj, &["name", "color"])?;
        }
        "tex_inspect" => {
            obj.insert("cmd".into(), json!("tex_inspect"));
            bind_pos(&mut obj, &["name", "view"])?;
        }
        "tex_clip" | "tex_unclip" | "tex_layer_begin" | "tex_layer_end"
        | "tex_transform" | "tex_pop_transform" | "tex_reset_transform"
        | "tex_bake" | "tex_export" | "tex_delete" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["name"])?;
        }
        "tex_project" => {
            obj.insert("cmd".into(), json!("tex_project"));
            bind_pos(&mut obj, &["name", "decal", "part"])?;
        }
        "displace_detail" => {
            obj.insert("cmd".into(), json!("displace_detail"));
            bind_pos(&mut obj, &["part", "detail_type", "strength"])?;
        }
        "place_on" => {
            obj.insert("cmd".into(), json!("place_on"));
            bind_pos(&mut obj, &["part", "target", "point"])?;
        }
        "align_part" | "align" => {
            obj.insert("cmd".into(), json!("align_part"));
            bind_pos(&mut obj, &["part", "target"])?;
        }
        "scatter_on" => {
            obj.insert("cmd".into(), json!("scatter_on"));
            bind_pos(&mut obj, &["part", "target", "count"])?;
        }
        "morph_save" => {
            obj.insert("cmd".into(), json!("morph_save"));
            bind_pos(&mut obj, &["part", "name"])?;
        }
        "morph_set" => {
            obj.insert("cmd".into(), json!("morph_set"));
            bind_pos(&mut obj, &["part", "name", "weight"])?;
        }
        "morph_list" => {
            obj.insert("cmd".into(), json!("morph_list"));
            bind_pos(&mut obj, &["part"])?;
        }
        "rig_template" => {
            obj.insert("cmd".into(), json!("rig_template"));
            bind_pos(&mut obj, &["preset"])?;
        }
        "rig_add_bone" => {
            obj.insert("cmd".into(), json!("rig_add_bone"));
            bind_pos(&mut obj, &["name", "head", "tail"])?;
        }
        "rig_remove_bone" | "rig_remove_socket" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["name"])?;
        }
        "rig_add_socket" => {
            obj.insert("cmd".into(), json!("rig_add_socket"));
            bind_pos(&mut obj, &["name", "bone", "pos"])?;
        }
        "rig_list" | "pose_reset" | "anim_list" | "light_list" | "light_clear" | "set_environment" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &[])?;
        }
        "rig_transform" => {
            obj.insert("cmd".into(), json!("rig_transform"));
            bind_pos(&mut obj, &["translate"])?;
        }
        "rig_bind_part" => {
            obj.insert("cmd".into(), json!("rig_bind_part"));
            bind_pos(&mut obj, &["part", "bone"])?;
        }
        "rig_auto_bind" => {
            obj.insert("cmd".into(), json!("rig_auto_bind"));
            bind_pos(&mut obj, &["mode", "joint_blend"])?;
        }
        "rig_skin_part" => {
            obj.insert("cmd".into(), json!("rig_skin_part"));
            bind_pos(&mut obj, &["part", "mode"])?;
        }
        "rig_transfer_weights" => {
            obj.insert("cmd".into(), json!("rig_transfer_weights"));
            bind_pos(&mut obj, &["part", "source"])?;
        }
        "rig_set_weights" => {
            obj.insert("cmd".into(), json!("rig_set_weights"));
            bind_pos(&mut obj, &["part", "bone", "weight"])?;
        }
        "sculpt" => {
            obj.insert("cmd".into(), json!("sculpt"));
            bind_pos(&mut obj, &["part", "brush"])?;
        }
        "clay_add" => {
            obj.insert("cmd".into(), json!("clay_add"));
            bind_pos(&mut obj, &["part", "id", "shape"])?;
        }
        "turntable" => {
            obj.insert("cmd".into(), json!("turntable"));
            bind_pos(&mut obj, &["out"])?;
        }
        "anim_video" | "anim_sheet" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["clip", "out"])?;
        }
        "pose_set" => {
            obj.insert("cmd".into(), json!("pose_set"));
            bind_pos(&mut obj, &["bone", "rot_deg"])?;
        }
        "anim_create" => {
            obj.insert("cmd".into(), json!("anim_create"));
            bind_pos(&mut obj, &["name", "duration"])?;
        }
        "anim_keyframe" => {
            obj.insert("cmd".into(), json!("anim_keyframe"));
            bind_pos(&mut obj, &["clip", "time", "bone", "rot_deg"])?;
        }
        "anim_ik" => {
            obj.insert("cmd".into(), json!("anim_ik"));
            bind_pos(&mut obj, &["clip", "target", "keys"])?;
        }
        "anim_preset" => {
            obj.insert("cmd".into(), json!("anim_preset"));
            bind_pos(&mut obj, &["preset", "name"])?;
        }
        "anim_delete" | "anim_diagnose" => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["clip"])?;
        }
        "light_add" => {
            obj.insert("cmd".into(), json!("light_add"));
            bind_pos(&mut obj, &["name", "kind", "pos"])?;
        }
        "light_delete" => {
            obj.insert("cmd".into(), json!("light_delete"));
            bind_pos(&mut obj, &["name"])?;
        }
        "group_transform" => {
            obj.insert("cmd".into(), json!("group_transform"));
            bind_pos(&mut obj, &["group", "translate"])?;
        }
        "solo_group" => {
            obj.insert("cmd".into(), json!("solo_group"));
            bind_pos(&mut obj, &["group"])?;
        }
        "group_visible" => {
            obj.insert("cmd".into(), json!("group_visible"));
            bind_pos(&mut obj, &["group", "visible"])?;
        }
        _ => {
            obj.insert("cmd".into(), json!(method));
            bind_pos(&mut obj, &["part"])?;
        }
    }
    Ok(Json::Object(obj))
}

thread_local! {
    static SCRIPT_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
struct ScriptDepthGuard;
impl Drop for ScriptDepthGuard {
    fn drop(&mut self) {
        SCRIPT_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

fn is_valid_py_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else { return false; };
    (first.is_ascii_alphabetic() || first == '_') && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_builtin_or_stdlib_mod(m: &str) -> bool {
    matches!(
        m,
        "karv" | "math" | "json" | "re" | "itertools" | "collections" | "functools"
        | "dataclasses" | "typing" | "random" | "string" | "copy" | "enum" | "operator"
        | "heapq" | "bisect" | "statistics" | "datetime" | "decimal" | "fractions"
        | "numbers" | "abc" | "types" | "sys" | "os" | "pathlib" | "io" | "time"
    )
}

/// Lexically normalize a path (resolving `.` and `..` without touching the filesystem).
fn lexically_normalize_path(p: &std::path::Path) -> std::path::PathBuf {
    use std::path::Component;
    let mut out = std::path::PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Safely resolve a script-relative path without probing host disk outside sandbox or leaking existence oracles.
/// Allows legitimate intra-project relative paths (e.g. `../common.py` inside `projects_dir`) while enforcing
/// strict canonical containment inside `projects_dir` whenever `prefer_projects_dir || strict_sandbox` is active!
fn resolve_script_relative_path(state: &ProjectState, raw_p: &str) -> Result<std::path::PathBuf, String> {
    let raw = std::path::Path::new(raw_p);
    if raw.is_absolute() {
        return crate::engine::resolve_read_path(state, raw_p);
    }
    if let Some(ref sd) = state.script_dir {
        let joined_norm = lexically_normalize_path(&sd.join(raw));
        let proj_norm = lexically_normalize_path(&state.projects_dir);
        if state.strict_sandbox || state.prefer_projects_dir {
            if let Ok(rel_from_proj) = joined_norm.strip_prefix(&proj_norm) {
                let rel_str = rel_from_proj.to_string_lossy();
                if let Ok(rp) = crate::engine::resolve_read_path(state, &rel_str) {
                    if rp.is_file() {
                        return Ok(rp);
                    }
                }
            } else if state.strict_sandbox {
                return Err(format!("sandbox path violation: '{raw_p}' resolves outside projects_dir"));
            }
        } else if let Ok(rp) = crate::engine::resolve_read_path(state, &joined_norm.to_string_lossy()) {
            if rp.is_file() {
                return Ok(rp);
            }
        }
    }
    crate::engine::resolve_read_path(state, raw_p)
}

fn resolve_local_py_module(state: &ProjectState, mod_name: &str) -> Option<std::path::PathBuf> {
    if is_builtin_or_stdlib_mod(mod_name) {
        return None;
    }
    let segs: Vec<&str> = mod_name.split('.').collect();
    if segs.is_empty() || !segs.iter().all(|s| is_valid_py_ident(s)) {
        return None;
    }
    let mut rel = std::path::PathBuf::new();
    for (i, seg) in segs.iter().enumerate() {
        if i + 1 == segs.len() {
            rel.push(format!("{seg}.py"));
        } else {
            rel.push(seg);
        }
    }
    let rel_s = rel.to_string_lossy();
    if let Ok(verified) = resolve_script_relative_path(state, &rel_s) {
        if verified.is_file() {
            return Some(verified);
        }
    }
    None
}

/// Update Python triple-quoted string state (`Some("\"\"\"")` / `Some("'''")` / `None`) across a line.
/// Returns `true` if the line *starts* inside a triple-quoted string.
fn advance_triple_quote_state(line: &str, in_tq: &mut Option<[u8; 3]>) -> bool {
    let started_inside = in_tq.is_some();
    let b = line.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    let mut in_single: Option<u8> = None;
    while i < n {
        if let Some(tq) = *in_tq {
            if b[i] == b'\\' && i + 1 < n {
                i += 2;
                continue;
            }
            if i + 2 < n && b[i] == tq[0] && b[i + 1] == tq[1] && b[i + 2] == tq[2] {
                *in_tq = None;
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }
        if let Some(q) = in_single {
            if b[i] == b'\\' && i + 1 < n {
                i += 2;
                continue;
            }
            if b[i] == q {
                in_single = None;
            }
            i += 1;
            continue;
        }
        if b[i] == b'#' {
            break;
        }
        if i + 2 < n && ((b[i] == b'"' && b[i + 1] == b'"' && b[i + 2] == b'"')
            || (b[i] == b'\'' && b[i + 1] == b'\'' && b[i + 2] == b'\''))
        {
            *in_tq = Some([b[i], b[i + 1], b[i + 2]]);
            i += 3;
            continue;
        }
        if b[i] == b'"' || b[i] == b'\'' {
            in_single = Some(b[i]);
        }
        i += 1;
    }
    started_inside
}

/// Extract top-level public symbols (`def`, `class`, assignments, imports) from a local Python module.
fn extract_py_exports(src: &str) -> Vec<String> {
    let mut exports = Vec::new();
    let mut push_uniq = |name: &str| {
        if is_valid_py_ident(name) && !name.starts_with("__") && !exports.iter().any(|x| x == name) {
            exports.push(name.to_string());
        }
    };
    let mut in_tq: Option<[u8; 3]> = None;
    let lines: Vec<&str> = src.lines().collect();
    let mut li = 0usize;
    while li < lines.len() {
        let line = lines[li];
        let started_inside = advance_triple_quote_state(line, &mut in_tq);
        li += 1;
        if started_inside || line.starts_with(' ') || line.starts_with('\t') {
            continue;
        }
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with('@') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("def ").or_else(|| t.strip_prefix("class ")) {
            let ident: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
            push_uniq(&ident);
            continue;
        }
        if let Some(rest) = t.strip_prefix("import ") {
            for item in rest.split('#').next().unwrap_or("").split(',') {
                let it = item.trim();
                if let Some((_, alias)) = it.split_once(" as ") {
                    push_uniq(alias.trim());
                } else {
                    push_uniq(it.split('.').next().unwrap_or("").trim());
                }
            }
            continue;
        }
        if let Some(rest) = t.strip_prefix("from ") {
            let mut full = rest.split('#').next().unwrap_or("").to_string();
            if full.contains('(') && !full.contains(')') {
                while li < lines.len() {
                    let nl = lines[li];
                    let _ = advance_triple_quote_state(nl, &mut in_tq);
                    li += 1;
                    let part = nl.split('#').next().unwrap_or("");
                    full.push(' ');
                    full.push_str(part);
                    if part.contains(')') { break; }
                }
            }
            if let Some((_, after)) = full.split_once(" import ") {
                let clean = after.trim().trim_matches(|c| c == '(' || c == ')');
                for item in clean.split(',') {
                    let it = item.trim();
                    if let Some((_, alias)) = it.split_once(" as ") {
                        push_uniq(alias.trim());
                    } else {
                        push_uniq(it);
                    }
                }
            }
            continue;
        }
        // Top-level assignment(s), including `;`-separated statements (`a = mod.a; b = mod.b`)!
        for stmt in t.split('#').next().unwrap_or("").split(';') {
            let s = stmt.trim();
            if let Some((lhs, _)) = s.split_once('=') {
                if !lhs.ends_with(['!', '<', '>', '+', '-', '*', '/', '%', '&', '|', '^']) {
                    let lhs_clean = lhs.split(':').next().unwrap_or("").trim();
                    for part in lhs_clean.split(',') {
                        let p = part.trim();
                        if is_valid_py_ident(p) {
                            push_uniq(p);
                        }
                    }
                }
            }
        }
    }
    exports
}

struct LocalImportCtx {
    prelude: String,
    loaded: std::collections::HashMap<std::path::PathBuf, (String, Vec<String>)>,
    visiting: std::collections::HashSet<std::path::PathBuf>,
    next_id: usize,
}

fn expand_local_imports_rec(
    state: &ProjectState,
    source: &str,
    ctx: &mut LocalImportCtx,
) -> Result<String, String> {
    if !source.contains("import ") {
        return Ok(source.to_string());
    }
    let lines: Vec<&str> = source.lines().collect();
    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len());
    let mut in_tq: Option<[u8; 3]> = None;
    let mut li = 0usize;
    while li < lines.len() {
        let line = lines[li];
        let started_inside = advance_triple_quote_state(line, &mut in_tq);
        li += 1;
        if started_inside || line.starts_with(' ') || line.starts_with('\t') {
            out_lines.push(line.to_string());
            continue;
        }
        let code_only = line.split('#').next().unwrap_or("").trim();
        // Case 1: `import mod [as alias]` (supports dotted `import pkg.sub` via nested `__KarvMod`!)
        if let Some(rest) = code_only.strip_prefix("import ") {
            let items: Vec<&str> = rest.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
            let mut any_local = false;
            let mut stmts: Vec<String> = Vec::new();
            for item in &items {
                let (mod_name, alias_opt) = if let Some((m, a)) = item.split_once(" as ") {
                    (m.trim(), Some(a.trim()))
                } else {
                    (*item, None)
                };
                if let Some(mod_path) = resolve_local_py_module(state, mod_name) {
                    any_local = true;
                    let (var_name, _exports) = load_local_module(state, &mod_path, ctx)?;
                    if let Some(alias) = alias_opt {
                        stmts.push(format!("{alias} = {var_name}"));
                    } else {
                        let segs: Vec<&str> = mod_name.split('.').collect();
                        if segs.len() == 1 {
                            stmts.push(format!("{} = {var_name}", segs[0]));
                        } else {
                            // Build nested namespace `pkg.sub = __karv_mod_N` cleanly!
                            stmts.push(format!("{} = __KarvMod()", segs[0]));
                            let mut chain = segs[0].to_string();
                            for seg in &segs[1..segs.len() - 1] {
                                chain.push('.');
                                chain.push_str(seg);
                                stmts.push(format!("{chain} = __KarvMod()"));
                            }
                            chain.push('.');
                            chain.push_str(segs[segs.len() - 1]);
                            stmts.push(format!("{chain} = {var_name}"));
                        }
                    }
                } else {
                    stmts.push(format!("import {item}"));
                }
            }
            if any_local {
                out_lines.push(stmts.join("; "));
            } else {
                out_lines.push(line.to_string());
            }
            continue;
        }
        // Case 2: `from mod import a, b as c` (supports multiline `from mod import (\n a,\n b\n)`!)
        if let Some(rest) = code_only.strip_prefix("from ") {
            if let Some((mod_part, items_start)) = rest.split_once(" import ") {
                let mod_name = mod_part.trim();
                let mut raw_block = vec![line.to_string()];
                let mut items_buf = items_start.to_string();
                let mut extra_blank_lines = 0usize;
                if items_buf.contains('(') && !items_buf.contains(')') {
                    while li < lines.len() {
                        let nl = lines[li];
                        let _ = advance_triple_quote_state(nl, &mut in_tq);
                        li += 1;
                        raw_block.push(nl.to_string());
                        extra_blank_lines += 1;
                        let part = nl.split('#').next().unwrap_or("");
                        items_buf.push(' ');
                        items_buf.push_str(part);
                        if part.contains(')') { break; }
                    }
                }
                if let Some(mod_path) = resolve_local_py_module(state, mod_name) {
                    let (var_name, exports) = load_local_module(state, &mod_path, ctx)?;
                    let clean_items = items_buf.trim().trim_matches(|c| c == '(' || c == ')');
                    let mut stmts: Vec<String> = Vec::new();
                    if clean_items.trim() == "*" {
                        for sym in &exports {
                            stmts.push(format!("{sym} = {var_name}.{sym}"));
                        }
                    } else {
                        for item in clean_items.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                            let (sym, alias) = if let Some((s, a)) = item.split_once(" as ") {
                                (s.trim(), a.trim())
                            } else {
                                (item, item)
                            };
                            stmts.push(format!("{alias} = {var_name}.{sym}"));
                        }
                    }
                    out_lines.push(if stmts.is_empty() { "pass".to_string() } else { stmts.join("; ") });
                    // Preserve original line count so traceback line numbers remain exact!
                    for _ in 0..extra_blank_lines {
                        out_lines.push(String::new());
                    }
                    continue;
                } else {
                    out_lines.extend(raw_block);
                    continue;
                }
            }
        }
        out_lines.push(line.to_string());
    }
    Ok(out_lines.join("\n"))
}

fn load_local_module(
    state: &ProjectState,
    mod_path: &std::path::Path,
    ctx: &mut LocalImportCtx,
) -> Result<(String, Vec<String>), String> {
    let canon = std::fs::canonicalize(mod_path).unwrap_or_else(|_| mod_path.to_path_buf());
    if let Some(existing) = ctx.loaded.get(&canon) {
        return Ok(existing.clone());
    }
    if ctx.visiting.contains(&canon) {
        return Err(format!("circular local Python import detected involving '{}'", mod_path.display()));
    }
    ctx.visiting.insert(canon.clone());
    let raw = std::fs::read_to_string(&canon)
        .map_err(|e| format!("failed to read local module '{}': {e}", mod_path.display()))?;
    let mut sub_state_dir_exports = extract_py_exports(&raw);
    let expanded_body = expand_local_imports_rec(state, &raw, ctx)?;
    // Also pick up any symbols created by rewritten local `from x import y` lines
    for sym in extract_py_exports(&expanded_body) {
        if !sub_state_dir_exports.contains(&sym) {
            sub_state_dir_exports.push(sym);
        }
    }
    if ctx.prelude.is_empty() {
        ctx.prelude.push_str("class __KarvMod:\n    pass\n");
    }
    let idx = ctx.next_id;
    ctx.next_id += 1;
    let var_name = format!("__karv_mod_{idx}");
    ctx.prelude.push_str(&format!("def __karv_load_mod_{idx}():\n"));
    let mut any_body = false;
    let mut in_tq: Option<[u8; 3]> = None;
    for l in expanded_body.lines() {
        let started_inside = advance_triple_quote_state(l, &mut in_tq);
        if started_inside {
            // Preserve exact contents of multiline triple-quoted strings without adding 4-space indentation!
            ctx.prelude.push_str(l);
            ctx.prelude.push('\n');
            any_body = true;
        } else if l.trim().is_empty() {
            ctx.prelude.push('\n');
        } else {
            ctx.prelude.push_str("    ");
            ctx.prelude.push_str(l);
            ctx.prelude.push('\n');
            any_body = true;
        }
    }
    if !any_body {
        ctx.prelude.push_str("    pass\n");
    }
    ctx.prelude.push_str("    __km = __KarvMod()\n");
    for sym in &sub_state_dir_exports {
        ctx.prelude.push_str(&format!("    __km.{sym} = {sym}\n"));
    }
    ctx.prelude.push_str("    return __km\n");
    ctx.prelude.push_str(&format!("{var_name} = __karv_load_mod_{idx}()\n"));
    ctx.visiting.remove(&canon);
    ctx.loaded.insert(canon, (var_name.clone(), sub_state_dir_exports.clone()));
    Ok((var_name, sub_state_dir_exports))
}

/// Validate Python syntax via Monty compiler without executing (used by `set_prelude`).
pub fn validate_python_syntax(code: &str) -> Result<(), String> {
    let source = format!("import karv\n{code}");
    MontyRun::new(
        source,
        "<prelude>",
        vec!["karv".to_owned()],
        CompileOptions::default(),
    )
    .map(|_| ())
    .map_err(|e| format!("invalid Python prelude syntax: {e}"))
}

/// Rewrite `<karv_script>", line N` in Monty tracebacks so line numbers match the user's code (excluding hidden prelude lines).
fn adjust_traceback_lines(msg: &str, prelude_lines: usize) -> String {
    if prelude_lines == 0 {
        return msg.to_string();
    }
    let needle = "File \"<karv_script>\", line ";
    let mut out = String::with_capacity(msg.len() + 16);
    let mut rest = msg;
    while let Some(pos) = rest.find(needle) {
        out.push_str(&rest[..pos + needle.len()]);
        let after = &rest[pos + needle.len()..];
        let digits_len = after.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits_len > 0 {
            if let Ok(line_no) = after[..digits_len].parse::<usize>() {
                if line_no > prelude_lines {
                    out.push_str(&(line_no - prelude_lines).to_string());
                } else {
                    out.push_str(&format!("{line_no} (in prelude/import)"));
                }
            } else {
                out.push_str(&after[..digits_len]);
            }
            rest = &after[digits_len..];
        } else {
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// Backwards-compatible entry point (atomic rollback enabled, top-level run).
#[allow(dead_code)]
pub fn run_script(state: &mut ProjectState, source: &str, prelude_lines: usize) -> Result<SandboxOutput, String> {
    run_script_ex(state, source, prelude_lines, ScriptRunOpts::default())
}

/// Run a Python 3.x script inside the pure-Rust **`pydantic/monty`** sandbox.
/// Suppresses O(N²) inner undo/DiffBaseline cloning while running, aggregates inner warnings,
/// preserves `stdout` tail on errors, supports local sandboxed `import` + `karv.include()`,
/// and atomically rolls back on error (when `opts.rollback == true` and `!opts.nested`).
pub fn run_script_ex(
    state: &mut ProjectState,
    source: &str,
    prelude_lines: usize,
    opts: ScriptRunOpts,
) -> Result<SandboxOutput, String> {
    let depth = SCRIPT_DEPTH.with(|d| d.get());
    if !opts.nested && depth > 0 {
        return Err("nested script execution is not allowed (use karv.include('file.py') for modular sub-scripts)".into());
    }
    if depth >= 8 {
        return Err("maximum script include depth (8) exceeded".into());
    }
    SCRIPT_DEPTH.with(|d| d.set(depth + 1));
    let _depth_guard = ScriptDepthGuard;

    // Expand any local sibling Python imports (from script_dir / projects_dir) while keeping exact line numbers!
    let mut imp_ctx = LocalImportCtx {
        prelude: String::new(),
        loaded: std::collections::HashMap::new(),
        visiting: std::collections::HashSet::new(),
        next_id: 0,
    };
    let rewritten = expand_local_imports_rec(state, source, &mut imp_ctx)?;
    let (final_source, total_prelude_lines) = if !imp_ctx.prelude.is_empty() {
        let imp_lines = imp_ctx.prelude.bytes().filter(|&b| b == b'\n').count();
        (format!("{}{}", imp_ctx.prelude, rewritten), prelude_lines + imp_lines)
    } else {
        (rewritten, prelude_lines)
    };

    let do_outer_tx = !opts.nested;
    let backup = if do_outer_tx {
        Some((
            state.scene.clone(),
            state.ref_image.clone(),
            state.tex_canvases.clone(), // O(1) Arc refcount clones!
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
    if do_outer_tx && !opts.external_tx {
        // Reset per-run stage chain hash so re-running a script without karv.new() still hits cached stages!
        state.stage_chain_hash.clear();
        state.active_stage = None;
        state.active_module = None;
    }

    let prev_suppress = state.suppress_undo;
    if do_outer_tx {
        state.suppress_undo = true;
    }

    let mut out_buf = String::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut last_png: Option<Vec<u8>> = None;
    let mut calls = 0usize;

    let run_res: Result<(), String> = (|| {
        let wall_start = std::time::Instant::now();
        let runner = MontyRun::new(
            final_source,
            "<karv_script>",
            vec!["karv".to_owned()],
            CompileOptions::default(),
        )
        .map_err(|exc| exc.to_string())?;

        let limits = ResourceLimits::default()
            .max_memory(512 * 1024 * 1024)
            .max_recursion_depth(256)
            .max_suspensions(250_000)
            .max_turn_duration(Duration::from_secs(120));
        let tracker = ResourceTracker::new(limits);

        let mut engine_render_time = Duration::ZERO;
        let mut progress = runner
            .start(
                vec![make_karv_module(&state.script_params)],
                tracker,
                PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
            )
            .map_err(|exc| exc.to_string())?;

        loop {
            match progress {
                RunProgress::Complete(_) => break,
                RunProgress::FunctionCall(call) => {
                    if wall_start.elapsed().saturating_sub(engine_render_time) > Duration::from_secs(120) {
                        return Err("script exceeded 120s wall-clock limit".into());
                    }
                    let raw_name = call.function_name.as_str();
                    let Some(method) = raw_name.strip_prefix("karv.") else {
                        let msg = format!("name '{raw_name}' is not defined");
                        progress = call
                            .resume(
                                ExtFunctionResult::Error(MontyException::new(ExcType::NameError, Some(msg))),
                                PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
                            )
                            .map_err(|exc| exc.to_string())?;
                        continue;
                    };
                    let method = method.to_owned();
                    if !KARV_CMDS.contains(&method.as_str()) {
                        let hint = suggest_karv_cmd(&method)
                            .map(|h| format!("; did you mean 'karv.{h}'?"))
                            .unwrap_or_default();
                        let msg = format!("unknown command: '{raw_name}'{hint}");
                        progress = call
                            .resume(
                                ExtFunctionResult::Error(MontyException::new(ExcType::AttributeError, Some(msg))),
                                PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
                            )
                            .map_err(|exc| exc.to_string())?;
                        continue;
                    }
                    let mut conv_err: Option<String> = None;
                    let mut pos: Vec<Json> = Vec::new();
                    let mut budget = JsonBudget { nodes_left: 100_000, bytes_left: 16 * 1024 * 1024 };
                    for a in call.args.args() {
                        match obj_to_json(&a, &mut budget, 0) {
                            Ok(v) => pos.push(v),
                            Err(e) => { conv_err = Some(e); break; }
                        }
                    }
                    let mut kw = Map::new();
                    if conv_err.is_none() {
                        for (k, v) in call.args.kwargs() {
                            if let Some(ks) = k.as_str() {
                                match obj_to_json(&v, &mut budget, 0) {
                                    Ok(jv) => { kw.insert(ks.to_owned(), jv); }
                                    Err(e) => { conv_err = Some(e); break; }
                                }
                            } else {
                                conv_err = Some("keyword argument name must be str".into());
                                break;
                            }
                        }
                    }
                    if let Some(e) = conv_err {
                        progress = call
                            .resume(
                                ExtFunctionResult::Error(MontyException::new(ExcType::ValueError, Some(e))),
                                PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
                            )
                            .map_err(|exc| exc.to_string())?;
                        continue;
                    }
                    if calls >= 250_000 {
                        return Err("script exceeded 250000 engine-call limit".into());
                    }

                    // Fast built-in Python-only helpers (`karv.param`, `karv.include`)
                    if method == "param" {
                        if pos.len() > 2 {
                            progress = call
                                .resume(
                                    ExtFunctionResult::Error(MontyException::new(
                                        ExcType::TypeError,
                                        Some(format!("karv.param() takes at most 2 positional arguments, got {}", pos.len())),
                                    )),
                                    PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
                                )
                                .map_err(|exc| exc.to_string())?;
                            continue;
                        }
                        let key = pos.first().and_then(|v| v.as_str())
                            .or_else(|| kw.get("key").and_then(|v| v.as_str()))
                            .unwrap_or("");
                        let def_v = pos.get(1).or_else(|| kw.get("default")).cloned().unwrap_or(Json::Null);
                        let val = state.script_params.get(key).cloned().unwrap_or(def_v);
                        progress = call
                            .resume(
                                ExtFunctionResult::Return(json_to_obj(&val)),
                                PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
                            )
                            .map_err(|exc| exc.to_string())?;
                        continue;
                    }
                    if method == "include" {
                        let raw_p = pos.first().and_then(|v| v.as_str())
                            .or_else(|| kw.get("path").and_then(|v| v.as_str()))
                            .unwrap_or("");
                        let bad_kw = kw.keys().find(|k| !matches!(k.as_str(), "path" | "params"));
                        if raw_p.is_empty() || pos.len() > 1 || bad_kw.is_some() {
                            let err_m = if let Some(bk) = bad_kw {
                                format!("karv.include() got unexpected keyword argument '{bk}'")
                            } else {
                                "karv.include(path, params=...) requires a single file path string".into()
                            };
                            progress = call
                                .resume(
                                    ExtFunctionResult::Error(MontyException::new(ExcType::TypeError, Some(err_m))),
                                    PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
                                )
                                .map_err(|exc| exc.to_string())?;
                            continue;
                        }
                        let sub_params_opt = if let Some(pv) = kw.get("params").filter(|v| !v.is_null()) {
                            match pv.as_object() {
                                Some(o) => Some(o.clone()),
                                None => {
                                    progress = call
                                        .resume(
                                            ExtFunctionResult::Error(MontyException::new(
                                                ExcType::TypeError,
                                                Some("karv.include() 'params' must be a dict".into()),
                                            )),
                                            PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
                                        )
                                        .map_err(|exc| exc.to_string())?;
                                    continue;
                                }
                            }
                        } else {
                            None
                        };
                        let cand_path = resolve_script_relative_path(state, raw_p);
                        let ext_res = match cand_path.and_then(|rp| {
                            let code = std::fs::read_to_string(&rp)
                                .map_err(|e| format!("failed to read '{}': {e}", rp.display()))?;
                            Ok((rp, code))
                        }) {
                            Ok((rp, sub_code)) => {
                                let prev_dir = state.script_dir.clone();
                                let prev_p = state.script_params.clone();
                                if let Some(sp) = sub_params_opt {
                                    for (k, v) in sp {
                                        state.script_params.insert(k, v);
                                    }
                                }
                                state.script_dir = rp.parent().map(|p| p.to_path_buf());
                                let sub_res = run_script_ex(state, &sub_code, 0, ScriptRunOpts { rollback: false, nested: true, external_tx: false });
                                state.script_dir = prev_dir;
                                state.script_params = prev_p;
                                match sub_res {
                                    Ok(sub_out) => {
                                        for line in sub_out.stdout {
                                            if out_buf.len() < 120 * 1024 {
                                                out_buf.push_str(&line);
                                                out_buf.push('\n');
                                            }
                                        }
                                        for w in sub_out.warnings {
                                            if warnings.len() < 32 && !warnings.contains(&w) {
                                                warnings.push(w);
                                            }
                                        }
                                        if let Some(png) = sub_out.last_png {
                                            last_png = Some(png);
                                        }
                                        calls += sub_out.calls;
                                        ExtFunctionResult::Return(json_to_obj(&json!({
                                            "ok": true, "cmd": "include",
                                            "path": rp.display().to_string(),
                                            "calls": sub_out.calls
                                        })))
                                    }
                                    Err(e) => ExtFunctionResult::Error(MontyException::new(
                                        ExcType::RuntimeError,
                                        Some(format!("karv.include('{raw_p}') failed: {e}")),
                                    )),
                                }
                            }
                            Err(e) => ExtFunctionResult::Error(MontyException::new(
                                ExcType::RuntimeError,
                                Some(format!("karv.include('{raw_p}') failed: {e}")),
                            )),
                        };
                        progress = call
                            .resume(ext_res, PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)))
                            .map_err(|exc| exc.to_string())?;
                        continue;
                    }

                    let payload = match build_cmd_payload(&method, &pos, &kw) {
                        Ok(p) => p,
                        Err(e) => {
                            progress = call
                                .resume(
                                    ExtFunctionResult::Error(MontyException::new(ExcType::TypeError, Some(e))),
                                    PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
                                )
                                .map_err(|exc| exc.to_string())?;
                            continue;
                        }
                    };
                    calls += 1;
                    let is_heavy_render = matches!(
                        method.as_str(),
                        "anim_video" | "turntable" | "anim_sheet" | "inspect" | "ref_compare" | "part_compare"
                    );
                    let rt0 = if is_heavy_render { Some(std::time::Instant::now()) } else { None };
                    let res_opt = execute(state, &payload);
                    if let Some(t) = rt0 {
                        engine_render_time += t.elapsed();
                    }
                    let ext_res = match res_opt {
                        Ok(exec_res) => {
                            if let Some(png) = exec_res.png_bytes {
                                last_png = Some(png);
                            }
                            // Aggregate inner warnings so karv_script never silently swallows engine warnings!
                            if let Some(w_arr) = exec_res.json.get("warnings").and_then(|v| v.as_array()) {
                                for wv in w_arr {
                                    if let Some(ws) = wv.as_str() {
                                        let entry = format!("[#{calls} {method}] {ws}");
                                        if warnings.len() < 32 && !warnings.contains(&entry) {
                                            warnings.push(entry);
                                        }
                                    }
                                }
                            }
                            // Ergonomic direct Python values for flow-control & variable getters
                            let py_val = match method.as_str() {
                                "stage" => MontyObject::bool(exec_res.json.get("run").and_then(|v| v.as_bool()).unwrap_or(true)),
                                "get_var" => json_to_obj(exec_res.json.get("value").unwrap_or(&Json::Null)),
                                "vars" => json_to_obj(exec_res.json.get("vars").unwrap_or(&Json::Null)),
                                _ => json_to_obj(&exec_res.json),
                            };
                            ExtFunctionResult::Return(py_val)
                        }
                        Err(e) => ExtFunctionResult::Error(MontyException::new(
                            ExcType::RuntimeError,
                            Some(format!("karv.{method} failed: {e}")),
                        )),
                    };
                    progress = call
                        .resume(ext_res, PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)))
                        .map_err(|exc| exc.to_string())?;
                }
                RunProgress::NameLookup(lookup) => {
                    let reply = if lookup.name == "karv" {
                        NameLookupResult::Value(make_karv_module(&state.script_params))
                    } else {
                        NameLookupResult::Undefined
                    };
                    progress = lookup
                        .resume(reply, PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)))
                        .map_err(|exc| exc.to_string())?;
                }
                RunProgress::OsCall(os_call) => {
                    let ext = match &os_call.function_call {
                        monty_types::OsFunctionCall::Import(args) if args.module == "karv" => {
                            ExtFunctionResult::Return(make_karv_module(&state.script_params))
                        }
                        monty_types::OsFunctionCall::Import(args) => ExtFunctionResult::Error(
                            MontyException::new(ExcType::ModuleNotFoundError, Some(format!("No module named '{}' (sandboxed)", args.module))),
                        ),
                        other => ExtFunctionResult::Error(
                            MontyException::new(ExcType::PermissionError, Some(format!("OS access blocked ({other:?})"))),
                        ),
                    };
                    progress = os_call
                        .resume(ext, PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)))
                        .map_err(|exc| exc.to_string())?;
                }
                RunProgress::ResolveFutures(_) => {
                    return Err("async futures are not supported".into());
                }
            }
        }
        Ok(())
    })();

    // Always restore suppress_undo flag!
    state.suppress_undo = prev_suppress;

    if let Err(exc_s) = run_res {
        let mut rolled_tag = "";
        if opts.rollback {
            if let Some((sc, rf, tc, ul, rd, sn, bl, af, se, he, scache, act_st, act_mod, sch)) = backup {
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
                rolled_tag = " (rolled back)";
            }
        } else if do_outer_tx && !opts.external_tx {
            state.active_stage = None;
            state.active_module = None;
            rolled_tag = " (rollback=false: partial state kept for inspection)";
        }
        let mut msg = format!("{}{}", adjust_traceback_lines(&exc_s, total_prelude_lines), rolled_tag);
        if !out_buf.is_empty() {
            let tail: Vec<&str> = out_buf.lines().rev().take(40).collect::<Vec<_>>().into_iter().rev().collect();
            if !tail.is_empty() {
                msg.push_str("\n--- stdout before error ---\n");
                msg.push_str(&tail.join("\n"));
            }
        }
        return Err(msg);
    }

    if do_outer_tx && !opts.external_tx {
        // Never leak unclosed stage/module handles into subsequent unrelated commands!
        state.active_stage = None;
        state.active_module = None;
    }

    // Collapse all per-command mutations inside a successful outer script into ONE atomic undo entry
    // and capture a single pre-script diff baseline!
    if let Some((backup_scene, _, _, backup_undo, _, _, _, _, backup_scene_epoch, backup_history_epoch, _, _, _, _)) = backup {
        if calls > 0
            && state.scene_epoch == backup_scene_epoch
            && state.history_epoch == backup_history_epoch
            && state.scene.revision != backup_scene.revision
        {
            if !backup_scene.parts.is_empty() {
                state.last_baseline = crate::scene::DiffBaseline::capture(&backup_scene, "before_script");
            }
            state.undo_stack = backup_undo;
            state.undo_stack.push_back(backup_scene);
            while state.undo_stack.len() > 32 {
                state.undo_stack.pop_front();
            }
            state.redo_stack.clear();
        }
    }

    let stdout: Vec<String> = out_buf
        .lines()
        .take(200)
        .map(|s| s.to_owned())
        .collect();

    Ok(SandboxOutput {
        stdout,
        warnings,
        last_png,
        steps: calls,
        calls,
    })
}
