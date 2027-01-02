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
use crate::scene::{CachedImage, ProjectState, SceneData};
use monty::{MontyRun, RunProgress};
use monty_types::{
    CompileOptions, ExcType, ExtFunctionResult, MontyException, MontyObject, MontyUuid,
    NameLookupResult, ObjectRef, PrintWriter, ResourceLimits, ResourceTracker,
};
use serde_json::{Map, Value as Json, json};
use std::time::Duration;

pub struct SandboxOutput {
    pub stdout: Vec<String>,
    pub last_png: Option<Vec<u8>>,
    pub steps: usize,
    pub calls: usize,
}

const KARV_CMDS: &[&str] = &[
    "docs", "guide", "schema", "set_prelude", "get_prelude", "new", "exec", "batch",
    "clay_init", "clay_add", "clay_remove", "clay_build",
    "add_part", "loft", "extrude", "lathe", "hollow_frame", "gem", "wrap_band",
    "tube", "ribbon", "spike", "sweep", "body", "body_hull", "card", "leaf_card", "foliage_card", "mirror_part",
    "set_material", "material", "boolean", "bevel", "shell", "cut_mesh", "inset_extrude", "array", "array_curve",
    "uv_unwrap", "uv_transform", "paint_wear", "displace_detail", "place_on", "align_part", "align", "scatter_on",
    "tex_new", "tex_load", "tex_list", "tex_delete",
    "tex_transform", "tex_pop_transform", "tex_reset_transform",
    "tex_layer_begin", "tex_layer_end", "tex_clip", "tex_unclip",
    "tex_fill", "tex_poly", "tex_path", "tex_rect", "tex_round_rect",
    "tex_circle", "tex_ellipse", "tex_arc", "tex_line",
    "tex_brush", "tex_blade", "tex_crack", "tex_scatter", "tex_text",
    "tex_noise", "tex_expr", "tex_filter",
    "tex_bake", "tex_bake_mesh", "tex_project", "tex_inspect", "tex_apply", "tex_export", "tex_uv_guide",
    "tex_fbm", "tex_voronoi",
    "morph_save", "morph_set", "morph_list",
    "rig_template", "rig_add_bone", "rig_remove_bone", "rig_add_socket", "rig_remove_socket", "rig_list", "rig_transform",
    "rig_bind_part", "rig_auto_bind", "rig_skin_part", "rig_transfer_weights", "rig_set_weights",
    "pose_set", "pose_reset",
    "anim_create", "anim_keyframe", "anim_ik", "anim_preset", "anim_list", "anim_delete", "anim_diagnose", "anim_sheet", "anim_video", "turntable",
    "conform", "conform_group", "measure_gap", "contact", "sculpt", "paint_fill", "group_transform", "group_visible",
    "solo_group", "move_verts", "duplicate", "merge", "transform", "rename", "visible",
    "shade", "recolor", "mirror", "delete", "list_parts", "subdivide", "decimate", "make_lods", "game_budget",
    "bake_ao", "symmetrize", "lattice_init", "lattice_move", "lattice_bake",
    "handles_init", "handles_list", "handle_move", "undo", "redo", "snapshot", "snap",
    "restore", "snapshots", "plan_set", "approve_part", "lock_part", "stage_status",
    "list_projects", "ref_set", "ref_calibrate", "ref_solve_camera", "ref_unproject",
    "ref_point", "ref_ruler", "caliper",
    "ref_measure_feature", "ref_analyze", "ref_trace_seed", "ref_trace_set",
    "ref_trace_edit", "ref_trace_view", "ref_trace_to_3d", "fit_to_ref", "ref_grid",
    "ref_pick", "ref_palette", "ref_crop", "ref_measure", "ref_contour", "ref_compare",
    "part_compare", "inspect", "diff", "export", "import_mesh", "mesh_diagnose",
    "mesh_repair", "split_islands", "bake_textures",
    "light_add", "light_list", "light_delete", "light_clear", "set_environment",
    "save", "open", "stats",
];

fn make_karv_module() -> MontyObject {
    let id = MontyUuid::try_from_slice(&[0xC1, 0x5E, 0x10, 0x06, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
        .expect("static 16-byte uuid");
    let attrs: Vec<(MontyObject, MontyObject)> = KARV_CMDS
        .iter()
        .map(|&name| {
            (
                MontyObject::string(name),
                MontyObject::function(format!("karv.{name}"), None),
            )
        })
        .collect();
    MontyObject::module("karv", id, attrs)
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
fn build_cmd_payload(method: &str, pos: &[Json], kw: &Map<String, Json>) -> Json {
    let mut obj = kw.clone();
    match method {
        "exec" => {
            if let Some(d) = pos.first().and_then(|v| v.as_object()) {
                for (k, v) in d {
                    obj.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
        }
        "batch" => {
            obj.insert("cmd".into(), json!("batch"));
            if let Some(c) = pos.first() {
                obj.insert("commands".into(), c.clone());
            }
        }
        "new" => {
            obj.insert("cmd".into(), json!("new"));
            if let Some(n) = pos.first() {
                obj.insert("name".into(), n.clone());
            }
        }
        "import_mesh" => {
            obj.insert("cmd".into(), json!("import_mesh"));
            if let Some(p) = pos.first() { obj.entry("path").or_insert_with(|| p.clone()); }
        }
        "mesh_diagnose" | "mesh_repair" | "split_islands" | "bake_textures" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
        }
        "stats" | "summary" | "undo" | "redo" | "stage_status" | "list_parts" | "list_projects" => {
            obj.insert("cmd".into(), json!(method));
            if (method == "undo" || method == "redo") && !obj.contains_key("steps") {
                if let Some(s) = pos.first() {
                    obj.insert("steps".into(), s.clone());
                }
            }
        }
        "snapshot" | "snap" | "restore" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(n) = pos.first() {
                obj.insert("name".into(), n.clone());
            }
        }
        "add_part" | "loft" | "extrude" | "lathe" | "hollow_frame" | "gem" | "wrap_band" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(n) = pos.first() {
                obj.insert("name".into(), n.clone());
            }
        }
        "tube" => {
            obj.insert("cmd".into(), json!("tube"));
            if let Some(n) = pos.first() { obj.insert("name".into(), n.clone()); }
            if let Some(pts) = pos.get(1) { obj.entry("points").or_insert_with(|| pts.clone()); }
            if let Some(r) = pos.get(2) { obj.entry("radius").or_insert_with(|| r.clone()); }
        }
        "ribbon" => {
            obj.insert("cmd".into(), json!("ribbon"));
            if let Some(n) = pos.first() { obj.insert("name".into(), n.clone()); }
            if let Some(pts) = pos.get(1) { obj.entry("points").or_insert_with(|| pts.clone()); }
            if let Some(w) = pos.get(2) { obj.entry("width").or_insert_with(|| w.clone()); }
            if let Some(t) = pos.get(3) { obj.entry("thickness").or_insert_with(|| t.clone()); }
        }
        "spike" => {
            obj.insert("cmd".into(), json!("spike"));
            if let Some(n) = pos.first() { obj.insert("name".into(), n.clone()); }
            if let Some(b) = pos.get(1) { obj.entry("base").or_insert_with(|| b.clone()); }
            if let Some(t) = pos.get(2) { obj.entry("tip").or_insert_with(|| t.clone()); }
            if let Some(r) = pos.get(3) { obj.entry("r_base").or_insert_with(|| r.clone()); }
        }
        "sweep" => {
            obj.insert("cmd".into(), json!("sweep"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(p) = pos.get(1) { obj.entry("path").or_insert_with(|| p.clone()); }
        }
        "body" | "body_hull" => {
            obj.insert("cmd".into(), json!("body"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(pl) = pos.get(1) { obj.entry("plan").or_insert_with(|| pl.clone()); }
            if let Some(tp) = pos.get(2) { obj.entry("top").or_insert_with(|| tp.clone()); }
            if let Some(bt) = pos.get(3) { obj.entry("bottom").or_insert_with(|| bt.clone()); }
        }
        "card" | "leaf_card" | "foliage_card" => {
            obj.insert("cmd".into(), json!("card"));
            if let Some(n) = pos.first() { obj.insert("name".into(), n.clone()); }
            if let Some(w) = pos.get(1) { obj.entry("width").or_insert_with(|| w.clone()); }
            if let Some(l) = pos.get(2) { obj.entry("length").or_insert_with(|| l.clone()); }
        }
        "mirror_part" => {
            obj.insert("cmd".into(), json!("mirror_part"));
            if let Some(p) = pos.first() { obj.insert("part".into(), p.clone()); }
            if let Some(t) = pos.get(1) { obj.entry("to").or_insert_with(|| t.clone()); }
        }
        "set_prelude" => {
            obj.insert("cmd".into(), json!("set_prelude"));
            if let Some(c) = pos.first() { obj.entry("code").or_insert_with(|| c.clone()); }
        }
        "ref_solve_camera" => {
            obj.insert("cmd".into(), json!("ref_solve_camera"));
            if let Some(ps) = pos.first() { obj.entry("pairs").or_insert_with(|| ps.clone()); }
        }
        "ref_unproject" => {
            obj.insert("cmd".into(), json!("ref_unproject"));
            if let Some(x) = pos.first() { obj.entry("x").or_insert_with(|| x.clone()); }
            if let Some(y) = pos.get(1) { obj.entry("y").or_insert_with(|| y.clone()); }
            if let Some(z) = pos.get(2) { obj.entry("plane_z").or_insert_with(|| z.clone()); }
        }
        "duplicate" => {
            obj.insert("cmd".into(), json!("duplicate"));
            if let Some(p) = pos.first() {
                obj.insert("part".into(), p.clone());
            }
            if let Some(t) = pos.get(1) {
                obj.insert("to".into(), t.clone());
            }
        }
        "merge" => {
            obj.insert("cmd".into(), json!("merge"));
            if let Some(i) = pos.first() {
                obj.insert("into".into(), i.clone());
            }
            if let Some(ps) = pos.get(1) {
                obj.insert("parts".into(), ps.clone());
            }
        }
        "rename" => {
            obj.insert("cmd".into(), json!("rename"));
            if let Some(p) = pos.first() { obj.insert("part".into(), p.clone()); }
            if let Some(t) = pos.get(1) { obj.insert("to".into(), t.clone()); }
        }
        "plan_set" => {
            obj.insert("cmd".into(), json!("plan_set"));
            if let Some(s) = pos.first() { obj.insert("stages".into(), s.clone()); }
        }
        "conform_group" => {
            obj.insert("cmd".into(), json!("conform_group"));
            if let Some(ps) = pos.first() { obj.insert("parts".into(), ps.clone()); }
            if let Some(t) = pos.get(1) { obj.insert("target".into(), t.clone()); }
        }
        "ref_palette" => {
            obj.insert("cmd".into(), json!("ref_palette"));
            if let Some(c) = pos.first() { obj.insert("count".into(), c.clone()); }
        }
        "ref_measure" => {
            obj.insert("cmd".into(), json!("ref_measure"));
            if let Some(c) = pos.first() { obj.insert("crop".into(), c.clone()); }
        }
        "part_compare" => {
            obj.insert("cmd".into(), json!("part_compare"));
            if let Some(a) = pos.first() {
                if let Some(s) = a.as_str() {
                    if s.to_ascii_lowercase().ends_with(".png") {
                        obj.insert("out".into(), a.clone());
                    } else {
                        obj.insert("only_part".into(), a.clone());
                    }
                }
            }
        }
        "ref_compare" | "inspect" | "diff" | "ref_grid" | "ref_crop"
        | "ref_analyze" | "ref_trace_view" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(o) = pos.first() {
                obj.insert("out".into(), o.clone());
            }
        }
        "ref_point" => {
            obj.insert("cmd".into(), json!("ref_point"));
            if let Some(x) = pos.first() {
                obj.insert("x".into(), x.clone());
            }
            if let Some(y) = pos.get(1) {
                obj.insert("y".into(), y.clone());
            }
        }
        "ref_measure_feature" | "ref_contour" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(c) = pos.first() {
                obj.insert("crop".into(), c.clone());
            }
        }
        "ref_calibrate" => {
            obj.insert("cmd".into(), json!("ref_calibrate"));
            if let Some(h) = pos.first() {
                obj.insert("height".into(), h.clone());
            }
        }
        "ref_ruler" | "caliper" => {
            obj.insert("cmd".into(), json!("ref_ruler"));
            if pos.len() >= 4 && pos[0].is_number() {
                obj.insert("p0".into(), json!([pos[0], pos[1]]));
                obj.insert("p1".into(), json!([pos[2], pos[3]]));
                if let Some(lbl) = pos.get(4) {
                    obj.entry("label").or_insert_with(|| lbl.clone());
                }
            } else if pos.len() == 2 && pos[0].is_array() && pos[1].is_array() {
                obj.insert("p0".into(), pos[0].clone());
                obj.insert("p1".into(), pos[1].clone());
            } else if let Some(sp) = pos.first() {
                obj.insert("spans".into(), sp.clone());
            }
        }
        "ref_trace_seed" | "ref_trace_set" | "ref_trace_edit" | "ref_trace_to_3d" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(n) = pos.first() {
                obj.insert("name".into(), n.clone());
            }
        }
        "fit_to_ref" => {
            obj.insert("cmd".into(), json!("fit_to_ref"));
            if let Some(p) = pos.first() {
                obj.insert("part".into(), p.clone());
            }
            if let Some(c) = pos.get(1) {
                obj.insert("ref_crop".into(), c.clone());
            }
        }
        "approve_part" | "lock_part" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(p) = pos.first() {
                obj.insert("part".into(), p.clone());
            }
        }
        "schema" => {
            if let Some(prev) = obj.get("cmd").cloned() {
                if prev.as_str() != Some("schema") {
                    obj.entry("filter").or_insert(prev);
                }
            }
            obj.insert("cmd".into(), json!("schema"));
            if let Some(f) = pos.first() {
                obj.insert("filter".into(), f.clone());
            }
        }
        "ref_set" | "export" | "save" | "open" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(p) = pos.first() {
                obj.insert("path".into(), p.clone());
            }
        }
        "ref_pick" => {
            obj.insert("cmd".into(), json!("ref_pick"));
            if let Some(x) = pos.first() {
                obj.insert("x".into(), x.clone());
            }
            if let Some(y) = pos.get(1) {
                obj.insert("y".into(), y.clone());
            }
            if let Some(x1) = pos.get(2) {
                obj.insert("x1".into(), x1.clone());
            }
            if let Some(y1) = pos.get(3) {
                obj.insert("y1".into(), y1.clone());
            }
        }
        "docs" => {
            if let Some(prev) = obj.get("cmd").cloned() {
                if prev.as_str() != Some("docs") {
                    obj.entry("command").or_insert(prev);
                }
            }
            obj.insert("cmd".into(), json!("docs"));
            if let Some(t) = pos.first() {
                obj.entry("topic").or_insert_with(|| t.clone());
            }
        }
        "measure_gap" | "contact" | "conform" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(t) = pos.get(1) { obj.entry("target").or_insert_with(|| t.clone()); }
        }
        "set_material" | "material" => {
            obj.insert("cmd".into(), json!("set_material"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(pr) = pos.get(1) { obj.entry("preset").or_insert_with(|| pr.clone()); }
        }
        "boolean" => {
            obj.insert("cmd".into(), json!("boolean"));
            if let Some(a) = pos.first() { obj.entry("part").or_insert_with(|| a.clone()); }
            if let Some(b) = pos.get(1) { obj.entry("other").or_insert_with(|| b.clone()); }
            if let Some(op) = pos.get(2) { obj.entry("op").or_insert_with(|| op.clone()); }
        }
        "bevel" => {
            obj.insert("cmd".into(), json!("bevel"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(w) = pos.get(1) { obj.entry("width").or_insert_with(|| w.clone()); }
            if let Some(s) = pos.get(2) { obj.entry("segments").or_insert_with(|| s.clone()); }
        }
        "shell" => {
            obj.insert("cmd".into(), json!("shell"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(t) = pos.get(1) { obj.entry("thickness").or_insert_with(|| t.clone()); }
        }
        "inset_extrude" => {
            obj.insert("cmd".into(), json!("inset_extrude"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(i) = pos.get(1) { obj.entry("inset").or_insert_with(|| i.clone()); }
            if let Some(e) = pos.get(2) { obj.entry("extrude").or_insert_with(|| e.clone()); }
        }
        "array" => {
            obj.insert("cmd".into(), json!("array"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(c) = pos.get(1) { obj.entry("count").or_insert_with(|| c.clone()); }
            if let Some(o) = pos.get(2) { obj.entry("offset").or_insert_with(|| o.clone()); }
        }
        "array_curve" => {
            obj.insert("cmd".into(), json!("array_curve"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(pt) = pos.get(1) { obj.entry("path").or_insert_with(|| pt.clone()); }
            if let Some(c) = pos.get(2) { obj.entry("count").or_insert_with(|| c.clone()); }
        }
        "uv_unwrap" => {
            obj.insert("cmd".into(), json!("uv_unwrap"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(m) = pos.get(1) { obj.entry("mode").or_insert_with(|| m.clone()); }
        }
        "uv_transform" => {
            obj.insert("cmd".into(), json!("uv_transform"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
        }
        "tex_new" => {
            obj.insert("cmd".into(), json!("tex_new"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(s) = pos.get(1) { obj.entry("size").or_insert_with(|| s.clone()); }
        }
        "tex_load" => {
            obj.insert("cmd".into(), json!("tex_load"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(p) = pos.get(1) { obj.entry("path").or_insert_with(|| p.clone()); }
            if let Some(c) = pos.get(2) { obj.entry("channel").or_insert_with(|| c.clone()); }
        }
        "tex_poly" | "tex_crack" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(pts) = pos.get(1) { obj.entry("points").or_insert_with(|| pts.clone()); }
        }
        "tex_path" => {
            obj.insert("cmd".into(), json!("tex_path"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(d) = pos.get(1) { obj.entry("d").or_insert_with(|| d.clone()); }
        }
        "tex_rect" | "tex_round_rect" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(x) = pos.get(1) { obj.entry("x").or_insert_with(|| x.clone()); }
            if let Some(y) = pos.get(2) { obj.entry("y").or_insert_with(|| y.clone()); }
            if let Some(w) = pos.get(3) { obj.entry("w").or_insert_with(|| w.clone()); }
            if let Some(h) = pos.get(4) { obj.entry("h").or_insert_with(|| h.clone()); }
        }
        "tex_circle" => {
            obj.insert("cmd".into(), json!("tex_circle"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(x) = pos.get(1) { obj.entry("cx").or_insert_with(|| x.clone()); }
            if let Some(y) = pos.get(2) { obj.entry("cy").or_insert_with(|| y.clone()); }
            if let Some(r) = pos.get(3) { obj.entry("r").or_insert_with(|| r.clone()); }
        }
        "tex_ellipse" => {
            obj.insert("cmd".into(), json!("tex_ellipse"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(x) = pos.get(1) { obj.entry("cx").or_insert_with(|| x.clone()); }
            if let Some(y) = pos.get(2) { obj.entry("cy").or_insert_with(|| y.clone()); }
            if let Some(rx) = pos.get(3) { obj.entry("rx").or_insert_with(|| rx.clone()); }
            if let Some(ry) = pos.get(4) { obj.entry("ry").or_insert_with(|| ry.clone()); }
        }
        "tex_arc" => {
            obj.insert("cmd".into(), json!("tex_arc"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(x) = pos.get(1) { obj.entry("cx").or_insert_with(|| x.clone()); }
            if let Some(y) = pos.get(2) { obj.entry("cy").or_insert_with(|| y.clone()); }
            if let Some(r) = pos.get(3) { obj.entry("r").or_insert_with(|| r.clone()); }
            if let Some(s) = pos.get(4) { obj.entry("start_deg").or_insert_with(|| s.clone()); }
            if let Some(e) = pos.get(5) { obj.entry("end_deg").or_insert_with(|| e.clone()); }
        }
        "tex_line" => {
            obj.insert("cmd".into(), json!("tex_line"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if pos.len() == 2 {
                if let Some(pts) = pos.get(1) { obj.entry("points").or_insert_with(|| pts.clone()); }
            } else {
                if let Some(x0) = pos.get(1) { obj.entry("x0").or_insert_with(|| x0.clone()); }
                if let Some(y0) = pos.get(2) { obj.entry("y0").or_insert_with(|| y0.clone()); }
                if let Some(x1) = pos.get(3) { obj.entry("x1").or_insert_with(|| x1.clone()); }
                if let Some(y1) = pos.get(4) { obj.entry("y1").or_insert_with(|| y1.clone()); }
            }
        }
        "tex_brush" | "tex_blade" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(x) = pos.get(1) { obj.entry("x").or_insert_with(|| x.clone()); }
            if let Some(y) = pos.get(2) { obj.entry("y").or_insert_with(|| y.clone()); }
            if let Some(l) = pos.get(3) { obj.entry("len").or_insert_with(|| l.clone()); }
            if let Some(w) = pos.get(4) { obj.entry("width").or_insert_with(|| w.clone()); }
            if let Some(a) = pos.get(5) { obj.entry("angle_deg").or_insert_with(|| a.clone()); }
        }
        "tex_text" => {
            obj.insert("cmd".into(), json!("tex_text"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(t) = pos.get(1) { obj.entry("text").or_insert_with(|| t.clone()); }
            if let Some(x) = pos.get(2) { obj.entry("x").or_insert_with(|| x.clone()); }
            if let Some(y) = pos.get(3) { obj.entry("y").or_insert_with(|| y.clone()); }
        }
        "tex_noise" | "tex_scatter" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(k) = pos.get(1) { obj.entry("kind").or_insert_with(|| k.clone()); }
        }
        "tex_expr" => {
            obj.insert("cmd".into(), json!("tex_expr"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(c) = pos.get(1) { obj.entry("channel").or_insert_with(|| c.clone()); }
            if let Some(e) = pos.get(2) { obj.entry("expr").or_insert_with(|| e.clone()); }
        }
        "tex_filter" => {
            obj.insert("cmd".into(), json!("tex_filter"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(f) = pos.get(1) { obj.entry("filter").or_insert_with(|| f.clone()); }
        }
        "tex_apply" => {
            obj.insert("cmd".into(), json!("tex_apply"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(p) = pos.get(1) { obj.entry("part").or_insert_with(|| p.clone()); }
        }
        "tex_uv_guide" => {
            obj.insert("cmd".into(), json!("tex_uv_guide"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
        }
        "tex_fbm" => {
            obj.insert("cmd".into(), json!("tex_fbm"));
            if let Some(u) = pos.first() { obj.entry("u").or_insert_with(|| u.clone()); }
            if let Some(v) = pos.get(1) { obj.entry("v").or_insert_with(|| v.clone()); }
            if let Some(f) = pos.get(2) { obj.entry("freq").or_insert_with(|| f.clone()); }
            if let Some(o) = pos.get(3) { obj.entry("octaves").or_insert_with(|| o.clone()); }
            if let Some(s) = pos.get(4) { obj.entry("seed").or_insert_with(|| s.clone()); }
        }
        "tex_voronoi" => {
            obj.insert("cmd".into(), json!("tex_voronoi"));
            if let Some(u) = pos.first() { obj.entry("u").or_insert_with(|| u.clone()); }
            if let Some(v) = pos.get(1) { obj.entry("v").or_insert_with(|| v.clone()); }
            if let Some(f) = pos.get(2) { obj.entry("freq").or_insert_with(|| f.clone()); }
            if let Some(j) = pos.get(3) { obj.entry("jitter").or_insert_with(|| j.clone()); }
            if let Some(s) = pos.get(4) { obj.entry("seed").or_insert_with(|| s.clone()); }
        }
        "tex_fill" | "tex_clip" | "tex_unclip" | "tex_layer_begin" | "tex_layer_end"
        | "tex_transform" | "tex_pop_transform" | "tex_reset_transform"
        | "tex_bake" | "tex_inspect" | "tex_export" | "tex_delete" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
        }
        "tex_bake_mesh" => {
            obj.insert("cmd".into(), json!("tex_bake_mesh"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(p) = pos.get(1) { obj.entry("part").or_insert_with(|| p.clone()); }
        }
        "tex_project" => {
            obj.insert("cmd".into(), json!("tex_project"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(d) = pos.get(1) { obj.entry("decal").or_insert_with(|| d.clone()); }
            if let Some(p) = pos.get(2) { obj.entry("part").or_insert_with(|| p.clone()); }
        }
        "make_lods" => {
            obj.insert("cmd".into(), json!("make_lods"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
        }
        "game_budget" => {
            obj.insert("cmd".into(), json!("game_budget"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
        }
        "paint_wear" => {
            obj.insert("cmd".into(), json!("paint_wear"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
        }
        "displace_detail" => {
            obj.insert("cmd".into(), json!("displace_detail"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(k) = pos.get(1) { obj.entry("detail_type").or_insert_with(|| k.clone()); }
            if let Some(s) = pos.get(2) { obj.entry("strength").or_insert_with(|| s.clone()); }
        }
        "place_on" => {
            obj.insert("cmd".into(), json!("place_on"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(t) = pos.get(1) { obj.entry("target").or_insert_with(|| t.clone()); }
            if let Some(pt) = pos.get(2) { obj.entry("point").or_insert_with(|| pt.clone()); }
        }
        "align_part" | "align" => {
            obj.insert("cmd".into(), json!("align_part"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(t) = pos.get(1) { obj.entry("target").or_insert_with(|| t.clone()); }
        }
        "scatter_on" => {
            obj.insert("cmd".into(), json!("scatter_on"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(t) = pos.get(1) { obj.entry("target").or_insert_with(|| t.clone()); }
            if let Some(c) = pos.get(2) { obj.entry("count").or_insert_with(|| c.clone()); }
        }
        "morph_save" => {
            obj.insert("cmd".into(), json!("morph_save"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(n) = pos.get(1) { obj.entry("name").or_insert_with(|| n.clone()); }
        }
        "morph_set" => {
            obj.insert("cmd".into(), json!("morph_set"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(n) = pos.get(1) { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(w) = pos.get(2) { obj.entry("weight").or_insert_with(|| w.clone()); }
        }
        "morph_list" => {
            obj.insert("cmd".into(), json!("morph_list"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
        }
        "rig_template" => {
            obj.insert("cmd".into(), json!("rig_template"));
            if let Some(p) = pos.first() { obj.entry("preset").or_insert_with(|| p.clone()); }
        }
        "rig_add_bone" => {
            obj.insert("cmd".into(), json!("rig_add_bone"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(h) = pos.get(1) { obj.entry("head").or_insert_with(|| h.clone()); }
            if let Some(t) = pos.get(2) { obj.entry("tail").or_insert_with(|| t.clone()); }
        }
        "rig_remove_bone" => {
            obj.insert("cmd".into(), json!("rig_remove_bone"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
        }
        "rig_add_socket" => {
            obj.insert("cmd".into(), json!("rig_add_socket"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(b) = pos.get(1) { obj.entry("bone").or_insert_with(|| b.clone()); }
            if let Some(p) = pos.get(2) { obj.entry("pos").or_insert_with(|| p.clone()); }
        }
        "rig_remove_socket" => {
            obj.insert("cmd".into(), json!("rig_remove_socket"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
        }
        "rig_list" | "pose_reset" | "anim_list" => {
            obj.insert("cmd".into(), json!(method));
        }
        "rig_transform" => {
            obj.insert("cmd".into(), json!("rig_transform"));
            if let Some(t) = pos.first() { obj.entry("translate").or_insert_with(|| t.clone()); }
        }
        "rig_bind_part" => {
            obj.insert("cmd".into(), json!("rig_bind_part"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(b) = pos.get(1) { obj.entry("bone").or_insert_with(|| b.clone()); }
        }
        "rig_auto_bind" => {
            obj.insert("cmd".into(), json!("rig_auto_bind"));
            if let Some(m) = pos.first() { obj.entry("mode").or_insert_with(|| m.clone()); }
            if let Some(jb) = pos.get(1) { obj.entry("joint_blend").or_insert_with(|| jb.clone()); }
        }
        "rig_skin_part" => {
            obj.insert("cmd".into(), json!("rig_skin_part"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(m) = pos.get(1) { obj.entry("mode").or_insert_with(|| m.clone()); }
        }
        "rig_transfer_weights" => {
            obj.insert("cmd".into(), json!("rig_transfer_weights"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(s) = pos.get(1) { obj.entry("source").or_insert_with(|| s.clone()); }
        }
        "rig_set_weights" => {
            obj.insert("cmd".into(), json!("rig_set_weights"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(b) = pos.get(1) { obj.entry("bone").or_insert_with(|| b.clone()); }
            if let Some(w) = pos.get(2) { obj.entry("weight").or_insert_with(|| w.clone()); }
        }
        "sculpt" => {
            obj.insert("cmd".into(), json!("sculpt"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(b) = pos.get(1) { obj.entry("brush").or_insert_with(|| b.clone()); }
        }
        "clay_add" => {
            obj.insert("cmd".into(), json!("clay_add"));
            if let Some(p) = pos.first() { obj.entry("part").or_insert_with(|| p.clone()); }
            if let Some(id) = pos.get(1) { obj.entry("id").or_insert_with(|| id.clone()); }
            if let Some(sh) = pos.get(2) { obj.entry("shape").or_insert_with(|| sh.clone()); }
        }
        "anim_video" | "turntable" => {
            obj.insert("cmd".into(), json!(method));
            if method == "turntable" {
                if let Some(o) = pos.first() { obj.entry("out").or_insert_with(|| o.clone()); }
            } else {
                if let Some(c) = pos.first() { obj.entry("clip").or_insert_with(|| c.clone()); }
                if let Some(o) = pos.get(1) { obj.entry("out").or_insert_with(|| o.clone()); }
            }
        }
        "pose_set" => {
            obj.insert("cmd".into(), json!("pose_set"));
            if let Some(b) = pos.first() { obj.entry("bone").or_insert_with(|| b.clone()); }
            if let Some(r) = pos.get(1) { obj.entry("rot_deg").or_insert_with(|| r.clone()); }
        }
        "anim_create" => {
            obj.insert("cmd".into(), json!("anim_create"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(d) = pos.get(1) { obj.entry("duration").or_insert_with(|| d.clone()); }
        }
        "anim_keyframe" => {
            obj.insert("cmd".into(), json!("anim_keyframe"));
            if let Some(c) = pos.first() { obj.entry("clip").or_insert_with(|| c.clone()); }
            if let Some(t) = pos.get(1) { obj.entry("time").or_insert_with(|| t.clone()); }
            if let Some(b) = pos.get(2) { obj.entry("bone").or_insert_with(|| b.clone()); }
            if let Some(r) = pos.get(3) { obj.entry("rot_deg").or_insert_with(|| r.clone()); }
        }
        "anim_ik" => {
            obj.insert("cmd".into(), json!("anim_ik"));
            if let Some(c) = pos.first() { obj.entry("clip").or_insert_with(|| c.clone()); }
            if let Some(t) = pos.get(1) { obj.entry("target").or_insert_with(|| t.clone()); }
            if let Some(k) = pos.get(2) { obj.entry("keys").or_insert_with(|| k.clone()); }
        }
        "anim_preset" => {
            obj.insert("cmd".into(), json!("anim_preset"));
            if let Some(p) = pos.first() { obj.entry("preset").or_insert_with(|| p.clone()); }
            if let Some(n) = pos.get(1) { obj.entry("name").or_insert_with(|| n.clone()); }
        }
        "anim_delete" | "anim_diagnose" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(c) = pos.first() { obj.entry("clip").or_insert_with(|| c.clone()); }
        }
        "light_add" => {
            obj.insert("cmd".into(), json!("light_add"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
            if let Some(k) = pos.get(1) { obj.entry("kind").or_insert_with(|| k.clone()); }
            if let Some(p) = pos.get(2) { obj.entry("pos").or_insert_with(|| p.clone()); }
        }
        "light_delete" => {
            obj.insert("cmd".into(), json!("light_delete"));
            if let Some(n) = pos.first() { obj.entry("name").or_insert_with(|| n.clone()); }
        }
        "light_list" | "light_clear" | "set_environment" => {
            obj.insert("cmd".into(), json!(method));
        }
        "anim_sheet" => {
            obj.insert("cmd".into(), json!("anim_sheet"));
            if let Some(c) = pos.first() { obj.entry("clip").or_insert_with(|| c.clone()); }
            if let Some(o) = pos.get(1) { obj.entry("out").or_insert_with(|| o.clone()); }
        }
        "group_transform" | "solo_group" | "group_visible" => {
            obj.insert("cmd".into(), json!(method));
            if let Some(g) = pos.first() {
                obj.insert("group".into(), g.clone());
            }
        }
        _ => {
            obj.insert("cmd".into(), json!(method));
            if let Some(p) = pos.first() {
                obj.insert("part".into(), p.clone());
            }
        }
    }
    Json::Object(obj)
}

thread_local! {
    static IN_SCRIPT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
struct ScriptDepthGuard;
impl Drop for ScriptDepthGuard {
    fn drop(&mut self) {
        IN_SCRIPT.with(|f| f.set(false));
    }
}

/// Run a real Python 3.x script inside the isolated pure-Rust **`pydantic/monty`** sandbox.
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
                    out.push_str(&format!("{line_no} (in prelude)"));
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

/// Atomically rolls back `state.scene` & `state.ref_image` if ANY Python or engine error occurs!
/// Collapses multi-step successful script mutations into ONE atomic undo entry!
pub fn run_script(state: &mut ProjectState, source: &str, prelude_lines: usize) -> Result<SandboxOutput, String> {
    let already_in = IN_SCRIPT.with(|f| f.get());
    if already_in {
        return Err("nested script execution is not allowed".into());
    }
    IN_SCRIPT.with(|f| f.set(true));
    let _depth_guard = ScriptDepthGuard;

    let backup_scene: SceneData = state.scene.clone();
    let backup_ref: Option<CachedImage> = state.ref_image.clone();
    let backup_tex = state.tex_canvases.clone();
    let backup_undo = state.undo_stack.clone();
    let backup_redo = state.redo_stack.clone();
    let backup_snaps = state.snapshots.clone();
    let backup_baseline = state.last_baseline.clone();
    let backup_file = state.active_file.clone();
    let backup_scene_epoch = state.scene_epoch;
    let backup_history_epoch = state.history_epoch;
    let rollback = |st: &mut ProjectState| {
        st.scene = backup_scene.clone();
        st.ref_image = backup_ref.clone();
        st.tex_canvases = backup_tex.clone();
        st.undo_stack = backup_undo.clone();
        st.redo_stack = backup_redo.clone();
        st.snapshots = backup_snaps.clone();
        st.last_baseline = backup_baseline.clone();
        st.active_file = backup_file.clone();
        st.scene_epoch = backup_scene_epoch;
        st.history_epoch = backup_history_epoch;
    };
    let fmt_err = |exc_s: String| -> String {
        format!("{} (rolled back)", adjust_traceback_lines(&exc_s, prelude_lines))
    };
    let wall_start = std::time::Instant::now();

    let runner = match MontyRun::new(
        source.to_owned(),
        "<karv_script>",
        vec!["karv".to_owned()],
        CompileOptions::default(),
    ) {
        Ok(r) => r,
        Err(exc) => return Err(fmt_err(exc.to_string())),
    };

    let limits = ResourceLimits::default()
        .max_memory(512 * 1024 * 1024)
        .max_recursion_depth(256)
        .max_suspensions(250_000)
        .max_turn_duration(Duration::from_secs(120));
    let tracker = ResourceTracker::new(limits);

    let mut out_buf = String::new();
    let mut last_png: Option<Vec<u8>> = None;
    let mut calls = 0usize;
    // Exclude time spent inside legitimate heavy Rust render/video commands from the 120s Python
    // infinite-loop budget so long pathtrace anim_video runs never trigger a false scene rollback!
    let mut engine_render_time = Duration::ZERO;

    let mut progress = match runner.start(
        vec![make_karv_module()],
        tracker,
        PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
    ) {
        Ok(p) => p,
        Err(exc) => {
            rollback(state);
            return Err(fmt_err(exc.to_string()));
        }
    };

    loop {
        match progress {
            RunProgress::Complete(_) => break,
            RunProgress::FunctionCall(call) => {
                if wall_start.elapsed().saturating_sub(engine_render_time) > Duration::from_secs(120) {
                    rollback(state);
                    return Err("script exceeded 120s wall-clock limit (rolled back)".into());
                }
                let raw_name = call.function_name.as_str();
                let Some(method) = raw_name.strip_prefix("karv.") else {
                    let msg = format!("name '{raw_name}' is not defined");
                    match call.resume(
                        ExtFunctionResult::Error(MontyException::new(ExcType::NameError, Some(msg))),
                        PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
                    ) {
                        Ok(next) => { progress = next; continue; }
                        Err(exc) => { rollback(state); return Err(fmt_err(exc.to_string())); }
                    }
                };
                let method = method.to_owned();
                if !KARV_CMDS.contains(&method.as_str()) {
                    let msg = format!("unknown command: '{raw_name}'");
                    match call.resume(
                        ExtFunctionResult::Error(MontyException::new(ExcType::AttributeError, Some(msg))),
                        PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
                    ) {
                        Ok(next) => { progress = next; continue; }
                        Err(exc) => { rollback(state); return Err(fmt_err(exc.to_string())); }
                    }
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
                    match call.resume(
                        ExtFunctionResult::Error(MontyException::new(ExcType::ValueError, Some(e))),
                        PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
                    ) {
                        Ok(next) => { progress = next; continue; }
                        Err(exc) => { rollback(state); return Err(fmt_err(exc.to_string())); }
                    }
                }
                if calls >= 250_000 {
                    rollback(state);
                    return Err("script exceeded 250000 engine-call limit (rolled back)".into());
                }
                let payload = build_cmd_payload(&method, &pos, &kw);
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
                        ExtFunctionResult::Return(json_to_obj(&exec_res.json))
                    }
                    Err(e) => ExtFunctionResult::Error(MontyException::new(
                        ExcType::RuntimeError,
                        Some(format!("karv.{method} failed: {e}")),
                    )),
                };
                match call.resume(ext_res, PrintWriter::CollectString(&mut out_buf, Some(128 * 1024))) {
                    Ok(next) => progress = next,
                    Err(exc) => { rollback(state); return Err(fmt_err(exc.to_string())); }
                }
            }
            RunProgress::NameLookup(lookup) => {
                let reply = if lookup.name == "karv" {
                    NameLookupResult::Value(make_karv_module())
                } else {
                    NameLookupResult::Undefined
                };
                match lookup.resume(reply, PrintWriter::CollectString(&mut out_buf, Some(128 * 1024))) {
                    Ok(next) => progress = next,
                    Err(exc) => { rollback(state); return Err(fmt_err(exc.to_string())); }
                }
            }
            RunProgress::OsCall(os_call) => {
                let ext = match &os_call.function_call {
                    monty_types::OsFunctionCall::Import(args) if args.module == "karv" => {
                        ExtFunctionResult::Return(make_karv_module())
                    }
                    monty_types::OsFunctionCall::Import(args) => ExtFunctionResult::Error(
                        MontyException::new(ExcType::ModuleNotFoundError, Some(format!("No module named '{}' (sandboxed)", args.module))),
                    ),
                    other => ExtFunctionResult::Error(
                        MontyException::new(ExcType::PermissionError, Some(format!("OS access blocked ({other:?})"))),
                    ),
                };
                match os_call.resume(
                    ext,
                    PrintWriter::CollectString(&mut out_buf, Some(128 * 1024)),
                ) {
                    Ok(next) => progress = next,
                    Err(exc) => { rollback(state); return Err(fmt_err(exc.to_string())); }
                }
            }
            RunProgress::ResolveFutures(_) => {
                rollback(state);
                return Err("async futures are not supported (rolled back)".into());
            }
        }
    }

    // Collapse all per-command mutations inside a successful script into ONE atomic undo entry
    // ONLY when the script stayed on the same project (scene_epoch unchanged) AND did not call undo/redo/restore (history_epoch unchanged)!
    if calls > 0
        && state.scene_epoch == backup_scene_epoch
        && state.history_epoch == backup_history_epoch
        && state.scene.revision != backup_scene.revision
    {
        state.undo_stack = backup_undo;
        state.undo_stack.push_back(backup_scene);
        while state.undo_stack.len() > 32 {
            state.undo_stack.pop_front();
        }
        state.redo_stack.clear();
    }

    let stdout: Vec<String> = out_buf
        .lines()
        .take(200)
        .map(|s| s.to_owned())
        .collect();

    Ok(SandboxOutput {
        stdout,
        last_png,
        steps: calls,
        calls,
    })
}
