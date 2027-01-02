use crate::docs::MCP_INSTRUCTIONS;
use crate::engine::execute;
use crate::io::{base64_encode, shrink_png_for_mcp};
use crate::scene::ProjectState;
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::path::PathBuf;

const MCP_MAX_PNG_BYTES: usize = 700_000;

/// Built-in MCP stdio server (JSON-RPC 2.0) using Progressive Disclosure:
/// - Lean `instructions` (< 1.1 KB) and ultra-compact `tools/list` (~7 KB total!)
/// - Dedicated `karv_docs` search/topic tool so full parameter schemas load only on demand
/// - Inline PNG images (`type: "image", mimeType: "image/png"`) capped cleanly <= 700 KB.
pub fn run_mcp_stdio(projects_dir: PathBuf, default_project: &str, strict_sandbox: bool) -> Result<(), String> {
    let mut state = ProjectState::new(default_project, projects_dir);
    state.prefer_projects_dir = true;
    state.strict_sandbox = strict_sandbox;
    let stdin = std::io::stdin();
    let mut reader = std::io::BufReader::new(stdin.lock());
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    const MAX_MCP_LINE_BYTES: usize = 32 * 1024 * 1024;

    loop {
        let mut raw_buf = Vec::new();
        let mut total = 0usize;
        let mut hit_eof = false;
        let mut too_large = false;
        loop {
            let chunk = match reader.fill_buf() {
                Ok(b) if b.is_empty() => { hit_eof = true; break; }
                Ok(b) => b,
                Err(_) => { hit_eof = true; break; }
            };
            if let Some(nl) = chunk.iter().position(|&b| b == b'\n') {
                let take = nl + 1;
                if total + take > MAX_MCP_LINE_BYTES {
                    too_large = true;
                } else {
                    raw_buf.extend_from_slice(&chunk[..take]);
                }
                reader.consume(take);
                break;
            } else {
                let take = chunk.len();
                if total + take > MAX_MCP_LINE_BYTES {
                    too_large = true;
                } else {
                    raw_buf.extend_from_slice(chunk);
                }
                total += take;
                reader.consume(take);
            }
        }
        if hit_eof && raw_buf.is_empty() && !too_large {
            break;
        }
        if too_large {
            let err = json!({ "jsonrpc": "2.0", "id": null, "error": { "code": -32600, "message": "MCP request line exceeds 32 MB limit" } });
            writeln!(out, "{err}").ok();
            out.flush().ok();
            continue;
        }
        let line = match String::from_utf8(raw_buf) {
            Ok(s) => s,
            Err(_) => {
                let err = json!({ "jsonrpc": "2.0", "id": null, "error": { "code": -32700, "message": "invalid UTF-8 in JSON-RPC request" } });
                writeln!(out, "{err}").ok();
                out.flush().ok();
                continue;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({ "jsonrpc": "2.0", "id": null, "error": { "code": -32700, "message": e.to_string() } });
                writeln!(out, "{err}").ok();
                out.flush().ok();
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(json!({}));

        if id.is_none() {
            continue;
        }
        let id_val = id.unwrap();

        let response = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "karv", "version": env!("CARGO_PKG_VERSION") },
                    "instructions": MCP_INSTRUCTIONS
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id_val, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": { "tools": tool_schemas() }
            }),
            "tools/call" => {
                let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let mut args = match params.get("arguments") {
                    Some(v) if !v.is_null() => v.clone(),
                    _ => json!({}),
                };
                let exec_res = map_tool_to_cmd(tool_name, &mut args)
                    .and_then(|mapped| execute(&mut state, &mapped));
                match exec_res {
                    Ok(res) => {
                        let mut content = vec![json!({
                            "type": "text",
                            "text": serde_json::to_string_pretty(&res.json).unwrap_or_default()
                        })];
                        if let Some(png) = res.png_bytes {
                            let compact = shrink_png_for_mcp(&png, MCP_MAX_PNG_BYTES);
                            content.push(json!({
                                "type": "image",
                                "data": base64_encode(&compact),
                                "mimeType": "image/png"
                            }));
                        }
                        if res.json.get("cmd").and_then(|v| v.as_str()) == Some("anim_video") {
                            if let (Some(p), Some(mime)) = (
                                res.json.get("path").and_then(|v| v.as_str()),
                                res.json.get("mime_type").and_then(|v| v.as_str()),
                            ) {
                                let uri = format!("file:///{}", p.replace('\\', "/").trim_start_matches('/'));
                                content.push(json!({
                                    "type": "resource_link",
                                    "uri": uri,
                                    "name": std::path::Path::new(p).file_name().and_then(|s| s.to_str()).unwrap_or("video.mp4"),
                                    "mimeType": mime
                                }));
                            }
                        }
                        let is_err = res.json.get("ok").and_then(|v| v.as_bool()) == Some(false);
                        json!({
                            "jsonrpc": "2.0",
                            "id": id_val,
                            "result": { "content": content, "isError": is_err }
                        })
                    }
                    Err(e) => json!({
                        "jsonrpc": "2.0",
                        "id": id_val,
                        "result": {
                            "content": [{ "type": "text", "text": format!("ERROR: {e}") }],
                            "isError": true
                        }
                    }),
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "error": { "code": -32601, "message": format!("Method not found: {method}") }
            }),
        };

        writeln!(out, "{response}").map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn allowed_actions_for_tool(tool: &str) -> Option<&'static [&'static str]> {
    match tool {
        "karv_project" => Some(&[
            "guide", "schema", "docs", "set_prelude", "get_prelude", "new", "open", "save",
            "list_projects", "list_parts", "stats", "game_budget", "undo", "redo", "snapshot", "restore",
            "snapshots", "ref_set", "plan_set", "approve_part", "lock_part", "stage_status",
            "stage", "stage_end", "module_begin", "module_end", "set_var", "get_var", "vars", "bbox", "part_info",
        ]),
        "karv_clay" => Some(&["clay_init", "clay_add", "clay_remove", "clay_list", "clay_build"]),
        "karv_part" => Some(&[
            "add_part", "create", "loft", "extrude", "lathe", "hollow_frame", "gem", "card", "leaf_card", "foliage_card", "tube", "ribbon", "spike", "sweep", "body", "body_hull", "silhouette_body",
            "mirror_part", "define_material", "set_material", "material", "mat", "set_group", "bbox", "part_info", "surface_point", "attach_to_socket",
            "boolean", "bevel", "shell", "solidify", "cut_mesh", "tailor_cut",
            "zone_set", "zone_from_bones", "zone_list",
            "sculpt_curve", "deform_arap", "subdivide_zone", "fit_2d", "tex_displace", "inflate_2d_shape",
            "hair_groom", "fur_groom", "cloth_fit", "cloth_drape",
            "inset_extrude", "inset", "array", "array_curve", "curve_array", "uv_unwrap", "paint_fill", "paint_faces", "paint_region",
            "paint_wear", "displace_detail", "place_on", "align_part", "align", "snap_align", "scatter_on", "duplicate", "dup", "merge", "join",
            "mirror", "symmetrize", "conform", "shrinkwrap", "wrap", "conform_group", "measure_gap",
            "contact", "wrap_band", "band", "group_transform", "group_visible", "solo_group",
            "move_verts", "transform", "move", "delete", "remove", "rename", "visible", "shade",
            "recolor", "subdivide", "decimate", "make_lods", "bake_ao", "uv_transform",
            "import_mesh", "import", "load_mesh", "import_glb", "import_obj", "import_stl",
            "mesh_diagnose", "mesh_repair", "split_islands", "bake_textures",
        ]),
        "karv_texture" => Some(&[
            "tex_new", "tex_load", "tex_from_part", "tex_list", "tex_delete",
            "tex_bake", "tex_bake_mesh", "tex_project", "tex_project_multiview", "tex_zone_mask", "tex_inspect", "tex_apply", "tex_export", "tex_uv_guide",
        ]),
        "karv_lattice" => Some(&["lattice_init", "lattice_move", "lattice_bake", "lattice_clear"]),
        "karv_handles" => Some(&["handles_init", "handle_move", "handles_list", "morph_save", "morph_set", "morph_list"]),
        "karv_rig" => Some(&[
            "rig_template", "rig_transform", "rig_add_bone", "rig_remove_bone", "rig_add_socket", "rig_remove_socket", "rig_list",
            "bone_pos", "socket_pos", "attach_to_socket",
            "rig_bind_part", "rig_auto_bind", "rig_skin_part", "rig_transfer_weights", "rig_set_weights", "rig_apply_pose_as_rest", "pose_to_rest", "rig_inspect", "rig_xray", "pose_set", "pose_reset",
            "morph_save", "morph_set", "morph_list",
        ]),
        "karv_anim" => Some(&[
            "anim_create", "anim_keyframe", "anim_get", "anim_delete_keyframe", "anim_ik", "anim_preset", "anim_list", "anim_delete",
            "anim_diagnose", "anim_sheet", "anim_video", "turntable",
        ]),
        "karv_inspect" => Some(&[
            "inspect", "render", "diff", "ref_compare", "part_compare", "rig_inspect", "rig_xray",
            "light_add", "light_list", "light_delete", "light_clear", "set_environment",
        ]),
        "karv_ref" => Some(&[
            "ref_set", "ref_measure", "ref_palette", "palette", "ref_grid", "ref_crop", "ref_pick",
            "pick_color", "ref_contour", "contour", "ref_calibrate", "calibrate", "ref_analyze", "analyze",
            "ref_ruler", "ruler", "ref_point", "point", "ref_measure_feature", "measure_feature",
            "ref_trace_seed", "ref_trace_set", "ref_trace", "ref_trace_edit", "ref_trace_view",
            "ref_trace_clear", "ref_trace_to_3d", "ref_solve_camera", "solve_camera",
            "ref_unproject", "unproject", "fit_to_ref", "fit_part_to_ref",
            "ref_compare", "part_compare",
        ]),
        _ => None,
    }
}

fn map_tool_to_cmd(tool: &str, args: &mut Value) -> Result<Value, String> {
    let obj = args.as_object_mut().ok_or_else(|| format!("arguments for '{tool}' must be a JSON object"))?;
    let cmd_str: String = match tool {
        "karv_docs" => "docs".to_string(),
        "karv_sculpt" => {
            // Allow sculpt brushes passed directly as `brush` (default cmd="sculpt")
            if let Some(act) = obj.get("action").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                if !matches!(act, "sculpt" | "sculpt_curve" | "deform_arap" | "grab" | "inflate" | "deflate" | "smooth" | "flatten" | "pinch" | "crease" | "stroke" | "noise" | "paint" | "paint_fill" | "paint_faces" | "paint_region" | "deform") {
                    return Err(format!("invalid action '{act}' for tool '{tool}'"));
                }
                act.to_string()
            } else {
                "sculpt".to_string()
            }
        }
        "karv_script" => "script".to_string(),
        "karv_batch" => "batch".to_string(),
        "karv_export" => "export".to_string(),
        "karv_inspect" => {
            let act = obj.get("action").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or("inspect");
            if let Some(allowed) = allowed_actions_for_tool(tool) {
                if !allowed.contains(&act) {
                    return Err(format!("invalid action '{act}' for tool '{tool}' (expected one of: {})", allowed.join(", ")));
                }
            }
            act.to_string()
        }
        _ => {
            let Some(allowed) = allowed_actions_for_tool(tool) else {
                return Err(format!("unknown MCP tool '{tool}'"));
            };
            let act = obj.get("action").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("tool '{tool}' requires an 'action' string (valid: {})", allowed.join(", ")))?;
            if !allowed.contains(&act) {
                return Err(format!("action '{act}' is not valid for tool '{tool}' (valid actions for '{tool}': {})", allowed.join(", ")));
            }
            act.to_string()
        }
    };

    if cmd_str == "schema" {
        if let Some(prev) = obj.get("cmd").cloned() {
            if prev.as_str() != Some("schema") {
                obj.entry("filter").or_insert(prev);
            }
        }
        obj.insert("cmd".into(), json!("schema"));
    } else if cmd_str == "docs" {
        if let Some(prev) = obj.get("cmd").cloned() {
            if tool == "karv_docs" || prev.as_str() != Some("docs") {
                obj.entry("command").or_insert(prev);
            }
        }
        obj.insert("cmd".into(), json!("docs"));
    } else {
        // Always enforce tool's resolved command (prevents cross-tool `cmd` smuggling!)
        obj.insert("cmd".into(), json!(cmd_str));
    }
    Ok(args.clone())
}

fn tool_schemas() -> Value {
    let ro = json!({ "readOnlyHint": true, "idempotentHint": true, "openWorldHint": false });
    let rw = json!({ "readOnlyHint": false, "destructiveHint": false, "openWorldHint": false });
    json!([
        {
            "name": "karv_docs",
            "description": "Wiki-style smart docs & batch schema lookup in 1 call: combine topics[], cmds[] (globs like 'rig_*' supported), and ranked OR/regex/synonym queries[] (e.g. 'cloth | hair | /^tex_bake/'), returning related commands & workflow tips automatically.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "topic": { "type": "string", "description": "Single topic or comma/pipe list (index, workflow, modeling, hardsurface, sculpt, materials, textures, lighting, reference, rigging, animation, morphs, export, script)" },
                    "topics": { "type": "array", "items": { "type": "string" }, "description": "Batch fetch multiple topic guides in 1 call" },
                    "cmd": { "type": "string", "description": "Single command, glob ('rig_*'), or comma/pipe list" },
                    "cmds": { "type": "array", "items": { "type": "string" }, "description": "Batch fetch multiple command schemas + related suggestions in 1 call" },
                    "query": { "type": "string", "description": "Ranked search supporting OR ('a | b'), /regex/, globs, domain synonyms & fuzzy matching" },
                    "queries": { "type": "array", "items": { "type": "string" }, "description": "Run multiple smart searches in 1 call" },
                    "regex": { "type": "boolean", "description": "Treat query/queries as case-insensitive regular expressions" },
                    "limit": { "type": "integer", "description": "Max commands returned per query (default 15, max 60)" },
                    "include_related_schemas": { "type": "boolean", "description": "Inline 1-line schemas for suggested related_commands" }
                }
            }
        },
        {
            "name": "karv_project",
            "description": "Projects, undo/redo, snapshots, script prelude, stages/locks, ref_set. Call karv_docs(cmd='<action>') for full params.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "action": { "type": "string", "enum": ["guide", "schema", "docs", "set_prelude", "get_prelude", "new", "open", "save", "list_projects", "list_parts", "stats", "game_budget", "undo", "redo", "snapshot", "restore", "snapshots", "ref_set", "plan_set", "approve_part", "lock_part", "stage_status", "stage", "stage_end", "module_begin", "module_end", "set_var", "get_var", "vars", "bbox", "part_info"] },
                    "name": { "type": "string" },
                    "part": { "type": "string" },
                    "path": { "type": "string" },
                    "filter": { "type": "string" },
                    "code": { "type": "string" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "karv_clay",
            "description": "SDF clay metaballs (smooth_union/subtract/intersect, sphere, ellipsoid, capsule, rbox, cylinder, torus, tube, plane) + Surface Nets build.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "action": { "type": "string", "enum": ["clay_init", "clay_add", "clay_remove", "clay_list", "clay_build"] },
                    "part": { "type": "string" },
                    "id": { "type": "string" },
                    "shape": { "type": "string" },
                    "op": { "type": "string" },
                    "res": { "type": "integer" }
                },
                "required": ["action", "part"]
            }
        },
        {
            "name": "karv_part",
            "description": "Create/edit/import/repair meshes (.glb/.gltf/.obj/.stl import_mesh, mesh_diagnose, mesh_repair, split_islands, bake_textures), hard-surface ops (boolean, bevel, shell, inset_extrude, array, crease subdivide), surface placement (place_on, scatter_on, conform), PBR materials (set_material, paint_wear, uv_unwrap, displace_detail). Call karv_docs(cmd='<action>') for full params.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "action": { "type": "string", "enum": ["add_part", "import_mesh", "mesh_diagnose", "mesh_repair", "split_islands", "bake_textures", "loft", "extrude", "lathe", "hollow_frame", "gem", "card", "tube", "ribbon", "spike", "sweep", "body", "mirror_part", "define_material", "set_material", "set_group", "bbox", "part_info", "surface_point", "attach_to_socket", "zone_set", "zone_from_bones", "zone_list", "sculpt_curve", "deform_arap", "subdivide_zone", "fit_2d", "tex_displace", "inflate_2d_shape", "hair_groom", "fur_groom", "cloth_fit", "cloth_drape", "boolean", "bevel", "shell", "cut_mesh", "inset_extrude", "array", "array_curve", "uv_unwrap", "uv_transform", "paint_fill", "paint_wear", "displace_detail", "place_on", "align_part", "scatter_on", "duplicate", "merge", "mirror", "symmetrize", "conform", "conform_group", "measure_gap", "contact", "wrap_band", "group_transform", "group_visible", "solo_group", "move_verts", "transform", "delete", "rename", "visible", "shade", "recolor", "subdivide", "decimate", "make_lods", "bake_ao"] },
                    "part": { "type": "string" },
                    "name": { "type": "string" },
                    "path": { "oneOf": [{ "type": "string" }, { "type": "array" }] },
                    "target": { "type": "string" },
                    "preset": { "type": "string" },
                    "color": { "type": "string" },
                    "render": { "type": "boolean" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "karv_sculpt",
            "description": "Sculpt brushes, deformers, and textured painting (grab, inflate, deflate, smooth, flatten, pinch, crease, stroke, noise, paint_fill, bend, twist, taper, squash, shear).",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "part": { "type": "string" },
                    "parts": { "type": "array", "items": { "type": "string" } },
                    "brush": { "type": "string", "enum": ["grab", "inflate", "deflate", "smooth", "flatten", "pinch", "crease", "stroke", "noise", "paint", "paint_fill", "paint_faces", "bend", "twist", "taper", "squash", "shear"] },
                    "pos": { "type": "array", "items": { "type": "number" } },
                    "radius": { "type": "number" },
                    "color": { "type": "string" },
                    "render": { "type": "boolean" }
                },
                "required": ["brush"]
            }
        },
        {
            "name": "karv_lattice",
            "description": "FFD lattice cage deformation with numbered nodes L0..Ln.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "action": { "type": "string", "enum": ["lattice_init", "lattice_move", "lattice_bake", "lattice_clear"] },
                    "part": { "type": "string" }
                },
                "required": ["action", "part"]
            }
        },
        {
            "name": "karv_handles",
            "description": "Surface landmark handles (#0..#N) for normal/vector sculpting pulls.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "action": { "type": "string", "enum": ["handles_init", "handles_list", "handle_move", "morph_save", "morph_set", "morph_list"] },
                    "part": { "type": "string" }
                },
                "required": ["action", "part"]
            }
        },
        {
            "name": "karv_rig",
            "description": "Skeleton templates (humanoid/humanoid_fingers/chibi/chibi_fingers/biped/quadruped), custom bones, rigid binding, joint-focused smooth skinning, posing, and morph targets. Call karv_docs(topic='rigging') for details.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "action": { "type": "string", "enum": ["rig_template", "rig_add_bone", "rig_remove_bone", "rig_add_socket", "rig_remove_socket", "rig_list", "bone_pos", "socket_pos", "attach_to_socket", "rig_transform", "rig_bind_part", "rig_auto_bind", "rig_skin_part", "rig_transfer_weights", "rig_set_weights", "rig_apply_pose_as_rest", "pose_to_rest", "rig_inspect", "rig_xray", "pose_set", "pose_reset", "morph_save", "morph_set", "morph_list"] },
                    "preset": { "type": "string" },
                    "part": { "type": "string" },
                    "bone": { "type": "string" },
                    "name": { "type": "string" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "karv_anim",
            "description": "Parametric cycles (idle/walk/run/jump/wave/attack/celebrate), custom keyframes, 8-12 frame visual contact sheets (anim_sheet), self-contained ultra-fast H.264 MP4/GIF export (anim_video/turntable), and 3D QA diagnostics.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "action": { "type": "string", "enum": ["anim_create", "anim_keyframe", "anim_get", "anim_delete_keyframe", "anim_ik", "anim_preset", "anim_list", "anim_delete", "anim_diagnose", "anim_sheet", "anim_video", "turntable"] },
                    "clip": { "type": "string" },
                    "preset": { "type": "string" },
                    "mode": { "type": "string", "enum": ["shaded", "toon", "studio", "pathtrace"] },
                    "lighting": { "type": "string" },
                    "samples": { "type": "integer" },
                    "bounces": { "type": "integer" },
                    "denoise": { "type": "boolean" },
                    "temporal": { "type": "boolean" },
                    "frames": { "type": "integer" },
                    "fps": { "type": "number" },
                    "turntable": { "type": "boolean" },
                    "skeleton": { "type": "boolean" },
                    "out": { "type": "string" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "karv_inspect",
            "description": "Render PNGs inline (shaded, studio PBR, Monte Carlo pathtrace + SVGF denoiser, multi-view sheet, skeleton, diff, ref_compare) and configure custom scene lights/environment.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "action": { "type": "string", "enum": ["inspect", "diff", "ref_compare", "part_compare", "rig_inspect", "rig_xray", "light_add", "light_list", "light_delete", "light_clear", "set_environment"] },
                    "mode": { "type": "string", "enum": ["shaded", "toon", "studio", "pathtrace", "clay", "flat", "unlit", "lookdev_strip", "rig_xray", "wire", "normal", "uv", "depth", "zones", "diff"] },
                    "lighting": { "type": "string", "enum": ["studio", "daylight", "miami", "sunset", "night_neon", "dramatic"] },
                    "samples": { "type": "integer" },
                    "bounces": { "type": "integer" },
                    "denoise": { "type": "boolean" },
                    "exposure": { "type": "number" },
                    "aperture": { "type": "number" },
                    "focus_dist": { "type": "number" },
                    "target": { "type": "array" },
                    "dist": { "type": "number" },
                    "sheet": { "type": "boolean" },
                    "view": { "type": "string" },
                    "only_part": { "type": "string" },
                    "only": { "type": "string" },
                    "zoom_part": { "type": "string" },
                    "region": { "type": "array" },
                    "transparent_bg": { "type": "boolean" },
                    "outline_px": { "type": "integer" },
                    "outline_color": { "type": "string" },
                    "skeleton": { "type": "boolean" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "out": { "type": "string" }
                }
            }
        },
        {
            "name": "karv_ref",
            "description": "Reference image tools: ref_set, calibrate, solve_camera, unproject, ruler, palette, pick, grid, analyze, vector traces, fit_to_ref, ref_compare, part_compare. Call karv_docs(topic='reference') for details.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "action": { "type": "string", "enum": ["ref_set", "ref_calibrate", "ref_solve_camera", "ref_unproject", "ref_point", "ref_ruler", "ref_measure_feature", "ref_analyze", "ref_trace_seed", "ref_trace_set", "ref_trace_edit", "ref_trace_clear", "ref_trace_view", "ref_trace_to_3d", "fit_to_ref", "ref_grid", "ref_crop", "ref_pick", "ref_palette", "ref_measure", "ref_contour", "ref_compare", "part_compare"] },
                    "path": { "type": "string" },
                    "name": { "type": "string" },
                    "part": { "type": "string" },
                    "out": { "type": "string" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "karv_script",
            "description": "Run isolated Python 3 script(s) (`import karv`) in-process from inline `code`, a disk `.py` `path`, or ordered `paths[]` — supports local sibling `import`, `karv.include()`, `karv.stage()` caching, `karv.module_begin/end()`, `params` dict, and inline render return (512MB, 250k calls, 120s).",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "code": { "type": "string" },
                    "path": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "params": { "type": "object" },
                    "no_prelude": { "type": "boolean" },
                    "rollback": { "type": "boolean" },
                    "render": { "type": "boolean" },
                    "out": { "type": "string" }
                }
            }
        },
        {
            "name": "karv_batch",
            "description": "Run a JSON command array in order (atomic=true rolls back on error).",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "commands": { "type": "array", "items": { "type": "object" } },
                    "atomic": { "type": "boolean" },
                    "render": { "type": "boolean" }
                },
                "required": ["commands"]
            }
        },
        {
            "name": "karv_texture",
            "description": "Procedural 2D/PBR texture studio (Albedo+Height F32+Normal+Roughness+Metallic+Emissive+AO): manage, load PNGs, bake OpenGL/DirectX normals, inspect 4-panel lit sheet, apply to 3D parts, export PNGs, or render UV wireframe guides. Author drawings in karv_script via karv.tex_*; call karv_docs(topic='textures') for recipes.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "action": { "type": "string", "enum": ["tex_new", "tex_load", "tex_from_part", "tex_list", "tex_delete", "tex_bake", "tex_bake_mesh", "tex_project", "tex_project_multiview", "tex_zone_mask", "tex_inspect", "tex_apply", "tex_export", "tex_uv_guide"] },
                    "name": { "type": "string" },
                    "part": { "type": "string" },
                    "path": { "type": "string" },
                    "dir": { "oneOf": [{ "type": "string" }, { "type": "array" }] },
                    "out": { "type": "string" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "karv_export",
            "description": "Export game-ready .glb (glTF 2.0 PBR + baked normal/roughness maps + UVs + morphs + skins + animations), .obj, or .stl.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "additionalProperties": true,
                "properties": {
                    "path": { "type": "string" },
                    "format": { "type": "string", "enum": ["glb", "obj", "stl"] },
                    "bake_pose": { "type": "boolean" }
                },
                "required": ["path"]
            }
        }
    ])
}
