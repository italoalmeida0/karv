#![recursion_limit = "512"]
mod aaa_modeling;
mod daemon;
mod docs;
mod engine;
mod import;
mod io;
mod math;
mod mcp;
mod mesh;
mod modeling;
mod pathtrace;
mod py_sandbox;
mod raytrace;
mod ref_tools;
mod ref_vision;
mod render;
mod rig;
mod scene;
mod sculpt;
mod sdf;
mod tex2d;
mod video;

use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static EXPLICIT_PORT: AtomicBool = AtomicBool::new(false);
static DAEMON_SANDBOX: AtomicBool = AtomicBool::new(false);
static DAEMON_PROJECTS_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();

fn default_projects_dir() -> PathBuf {
    if let Ok(d) = std::env::var("KARV_PROJECTS_DIR") {
        return PathBuf::from(d);
    }
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".karv").join("projects")
}

fn main() {
    let raw_args: Vec<String> = std::env::args().collect();
    if raw_args.len() < 2 || raw_args[1] == "-h" || raw_args[1] == "--help" || raw_args[1] == "help" {
        print_help();
        return;
    }
    if matches!(raw_args[1].as_str(), "-v" | "-V" | "--version" | "version") {
        println!("karv {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    let mut port = std::env::var("KARV_PORT")
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok())
        .filter(|&p| p > 0)
        .unwrap_or(daemon::DEFAULT_PORT);
    if let Some(p_str) = get_flag(&raw_args, "--port") {
        match p_str.parse::<u16>() {
            Ok(p) if p > 0 => {
                port = p;
                EXPLICIT_PORT.store(true, Ordering::Relaxed);
            }
            _ => {
                eprintln!("ERROR: invalid --port '{p_str}' (expected integer 1..65535)");
                std::process::exit(1);
            }
        }
    }
    let is_local = has_flag(&raw_args, "--local");
    let strict_sandbox = has_flag(&raw_args, "--sandbox");
    let explicit_projects_dir = get_flag(&raw_args, "--projects-dir").is_some();
    let projects_dir = get_flag(&raw_args, "--projects-dir")
        .map(PathBuf::from)
        .unwrap_or_else(default_projects_dir);
    let local_enforce_dir = explicit_projects_dir || strict_sandbox;
    DAEMON_SANDBOX.store(strict_sandbox, Ordering::Relaxed);
    let _ = DAEMON_PROJECTS_DIR.set(if explicit_projects_dir { Some(projects_dir.clone()) } else { None });

    // Strip global flags (`--port N`, `--projects-dir D`, `--local`, `--sandbox`) so flags work in ANY position!
    let mut args = vec![raw_args[0].clone()];
    let mut skip = false;
    for a in raw_args.iter().skip(1) {
        if skip { skip = false; continue; }
        if a == "--port" || a == "--projects-dir" { skip = true; continue; }
        if a == "--local" || a == "--sandbox" { continue; }
        args.push(a.clone());
    }
    if args.len() < 2 || args[1] == "-h" || args[1] == "--help" || args[1] == "help" {
        print_help();
        return;
    }
    if matches!(args[1].as_str(), "-v" | "-V" | "--version" | "version") {
        println!("karv {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    let sub = args[1].as_str();
    // Intercept `-h` / `--help` on ANY subcommand BEFORE dispatching mutating actions or writing files!
    if args.iter().skip(2).any(|a| a == "-h" || a == "--help") {
        let cli_usage = match sub {
            "import" | "import-mesh" => Some("USAGE:\n  karv import <path.glb|gltf|obj|stl> [--replace] [--name n] [--group g] [--height m] [--scale s] [--ground] [--center] [--merge] [--split-islands] [--bake-colors] [--no-rig] [--no-anim] [--no-tex]"),
            "mesh-diagnose" => Some("USAGE:\n  karv mesh-diagnose [part]"),
            "mesh-repair" => Some("USAGE:\n  karv mesh-repair [part] [--fill-holes] [--ground] [--recenter]"),
            "split-islands" => Some("USAGE:\n  karv split-islands <part> [--min-tris N]"),
            "bake-textures" => Some("USAGE:\n  karv bake-textures [part]"),
            "docs" => Some("USAGE:\n  karv docs [topic] | --topic <name> | --query <keyword> | --cmd <command>"),
            _ => None,
        };
        if let Some(u) = cli_usage {
            println!("{u}\n");
        }
        let cmd_key = match sub {
            "import" | "import-mesh" => "import_mesh".to_string(),
            _ => sub.replace('-', "_"),
        };
        let v = docs::query_docs(None, None, Some(&cmd_key));
        if v.get("ok").and_then(|x| x.as_bool()) == Some(true) {
            println!("{}", serde_json::to_string_pretty(&v).unwrap());
        } else if cli_usage.is_none() {
            print_help();
        }
        return;
    }
    let result = match sub {
        "guide" => { print_guide(); Ok(()) }
        "docs" => {
            let topic_flag = get_flag(&args, "--topic").or_else(|| get_flag(&args, "--topics"));
            let arg = topic_flag.or_else(|| args.get(2).map(|s| s.as_str()).filter(|s| !s.starts_with('-')));
            let q = get_flag(&args, "--query").or_else(|| get_flag(&args, "--queries"));
            let c = get_flag(&args, "--cmd").or_else(|| get_flag(&args, "--cmds"));
            let is_rx = has_flag(&args, "--regex");
            let inc_rel = has_flag(&args, "--related");
            let lim = get_flag(&args, "--limit").and_then(|s| s.parse::<u64>().ok());
            let mut req = serde_json::Map::new();
            if let Some(t) = arg {
                if q.is_none() && c.is_none() || get_flag(&args, "--topic").is_some() || get_flag(&args, "--topics").is_some() {
                    req.insert("topic".into(), json!(t));
                }
            }
            if let Some(qv) = q { req.insert("query".into(), json!(qv)); }
            if let Some(cv) = c { req.insert("command".into(), json!(cv)); }
            if is_rx { req.insert("regex".into(), json!(true)); }
            if inc_rel { req.insert("include_related_schemas".into(), json!(true)); }
            if let Some(l) = lim { req.insert("limit".into(), json!(l)); }
            let v = docs::query_docs_json(&Value::Object(req));
            println!("{}", serde_json::to_string_pretty(&v).unwrap());
            if v.get("ok").and_then(|x| x.as_bool()) == Some(false) {
                std::process::exit(1);
            }
            Ok(())
        }
        "schema" => { print_schema(args.get(2).map(|s| s.as_str())); Ok(()) }
        "eval" => {
            let code = args.get(2).cloned().unwrap_or_default();
            let payload = json!({ "cmd": "script", "code": code });
            if is_local {
                let mut state = scene::ProjectState::new("eval", projects_dir);
                state.prefer_projects_dir = local_enforce_dir;
                state.strict_sandbox = strict_sandbox;
                match engine::execute(&mut state, &payload) {
                    Ok(res) => {
                        println!("{}", serde_json::to_string_pretty(&res.json).unwrap_or_default());
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                call_daemon(port, &payload)
            }
        }
        "ref-grid" => {
            let mut v = json!({ "cmd": "ref_grid", "out": get_flag(&args, "--out").unwrap_or("ref_grid.png") });
            if let Some(d) = get_flag(&args, "--div").and_then(|s| s.parse::<u64>().ok()) { v["divisions"] = json!(d); }
            if let Some(c) = get_flag(&args, "--crop") { v["crop"] = parse_num_list(c); }
            call_daemon(port, &v)
        }
        "ref-pick" => {
            let Some(x) = args.get(2).and_then(|s| s.parse::<f64>().ok()) else {
                eprintln!("ERROR: ref-pick requires numeric <x> <y> [x1 y1]");
                std::process::exit(1);
            };
            let Some(y) = args.get(3).and_then(|s| s.parse::<f64>().ok()) else {
                eprintln!("ERROR: ref-pick requires numeric <x> <y> [x1 y1]");
                std::process::exit(1);
            };
            let mut v = json!({ "cmd": "ref_pick", "x": x, "y": y });
            if let (Some(x1), Some(y1)) = (args.get(4).and_then(|s| s.parse::<f64>().ok()), args.get(5).and_then(|s| s.parse::<f64>().ok())) {
                v["x1"] = json!(x1);
                v["y1"] = json!(y1);
            }
            if let Some(r) = get_flag(&args, "--radius").and_then(|s| s.parse::<u64>().ok()) { v["radius"] = json!(r); }
            call_daemon(port, &v)
        }
        "ref-palette" => {
            let n = args.get(2).and_then(|s| s.parse::<u64>().ok()).unwrap_or(12);
            call_daemon(port, &json!({ "cmd": "ref_palette", "count": n }))
        }
        "ref-measure" => {
            let mut v = json!({ "cmd": "ref_measure" });
            if let Some(c) = get_flag(&args, "--crop") { v["crop"] = parse_num_list(c); }
            call_daemon(port, &v)
        }
        "ref-analyze" => {
            let mut v = json!({ "cmd": "ref_analyze", "out": get_flag(&args, "--out").unwrap_or("ref_analyze.png") });
            if let Some(c) = get_flag(&args, "--crop") { v["crop"] = parse_num_list(c); }
            if let Some(w) = get_flag(&args, "--width").and_then(|s| s.parse::<u64>().ok()) { v["width"] = json!(w); }
            if let Some(h) = get_flag(&args, "--height").and_then(|s| s.parse::<u64>().ok()) { v["height"] = json!(h); }
            call_daemon(port, &v)
        }
        "ref-calibrate" => {
            let mut v = json!({ "cmd": "ref_calibrate" });
            if let Some(h) = args.get(2).and_then(|s| s.parse::<f64>().ok()) { v["height"] = json!(h); }
            if let Some(c) = get_flag(&args, "--crop") { v["crop"] = parse_num_list(c); }
            if let Some(cx) = get_flag(&args, "--center-x").and_then(|s| s.parse::<f64>().ok()) { v["center_x"] = json!(cx); }
            if let Some(u) = get_flag(&args, "--unit-height").and_then(|s| s.parse::<f64>().ok()) { v["unit_height"] = json!(u); }
            if let Some(uy) = get_flag(&args, "--unit-y") { v["unit_y"] = parse_num_list(uy); }
            if has_flag(&args, "--reset") { v["reset"] = json!(true); }
            call_daemon(port, &v)
        }
        "ref-ruler" | "caliper" => {
            let mut v = json!({ "cmd": "ref_ruler" });
            if let (Some(x0), Some(y0), Some(x1), Some(y1)) = (
                args.get(2).and_then(|s| s.parse::<f64>().ok()),
                args.get(3).and_then(|s| s.parse::<f64>().ok()),
                args.get(4).and_then(|s| s.parse::<f64>().ok()),
                args.get(5).and_then(|s| s.parse::<f64>().ok()),
            ) {
                v["p0"] = json!([x0, y0]);
                v["p1"] = json!([x1, y1]);
            }
            if let Some(lbl) = get_flag(&args, "--label") { v["label"] = json!(lbl); }
            if let Some(out) = get_flag(&args, "--out") { v["out"] = json!(out); }
            if let Some(c) = get_flag(&args, "--crop") { v["crop"] = parse_num_list(c); }
            if let Some(w) = get_flag(&args, "--width").and_then(|s| s.parse::<u64>().ok()) { v["width"] = json!(w); }
            if let Some(h) = get_flag(&args, "--height").and_then(|s| s.parse::<u64>().ok()) { v["height"] = json!(h); }
            call_daemon(port, &v)
        }
        "ref-point" => {
            let Some(x) = args.get(2).and_then(|s| s.parse::<f64>().ok()) else { eprintln!("ERROR: ref-point requires numeric <x> <y>"); std::process::exit(1); };
            let Some(y) = args.get(3).and_then(|s| s.parse::<f64>().ok()) else { eprintln!("ERROR: ref-point requires numeric <x> <y>"); std::process::exit(1); };
            call_daemon(port, &json!({ "cmd": "ref_point", "x": x, "y": y }))
        }
        "ref-feature" => {
            let mut v = json!({ "cmd": "ref_measure_feature" });
            if let Some(c) = get_flag(&args, "--crop") { v["crop"] = parse_num_list(c); }
            if let Some(col) = get_flag(&args, "--color") { v["color"] = json!(col); }
            if let Some(t) = get_flag(&args, "--tol").and_then(|s| s.parse::<f64>().ok()) { v["tolerance"] = json!(t); }
            if let Some(n) = get_flag(&args, "--slices").and_then(|s| s.parse::<u64>().ok()) { v["slices"] = json!(n); }
            call_daemon(port, &v)
        }
        "fit-to-ref" => {
            let part = args.get(2).map(|s| s.as_str()).unwrap_or("");
            let mut v = json!({ "cmd": "fit_to_ref", "part": part });
            if let Some(c) = get_flag(&args, "--crop") { v["ref_crop"] = parse_num_list(c); }
            if let Some(col) = get_flag(&args, "--color") { v["color"] = json!(col); }
            if let Some(t) = get_flag(&args, "--tol").and_then(|s| s.parse::<f64>().ok()) { v["tolerance"] = json!(t); }
            call_daemon(port, &v)
        }
        "ref-contour" => {
            let mut v = json!({ "cmd": "ref_contour" });
            if let Some(c) = get_flag(&args, "--crop") { v["crop"] = parse_num_list(c); }
            if let Some(mb) = get_flag(&args, "--map-box") { v["map_box"] = parse_num_list(mb); }
            if let Some(col) = get_flag(&args, "--color") { v["color"] = json!(col); }
            if let Some(n) = get_flag(&args, "--samples").and_then(|s| s.parse::<u64>().ok()) { v["samples"] = json!(n); }
            if let Some(t) = get_flag(&args, "--tol").and_then(|s| s.parse::<f64>().ok()) { v["tolerance"] = json!(t); }
            call_daemon(port, &v)
        }
        "part-compare" => {
            let mut v = json!({ "cmd": "part_compare", "out": get_flag(&args, "--out").unwrap_or("part_compare.png") });
            if let Some(p) = get_flag(&args, "--only") { v["only_part"] = json!(p); }
            if let Some(ps) = get_flag(&args, "--parts") {
                v["parts"] = json!(ps.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect::<Vec<_>>());
            }
            if let Some(c) = get_flag(&args, "--crop") { v["ref_crop"] = parse_num_list(c); }
            if let Some(yaw) = get_flag(&args, "--yaw").and_then(|s| s.parse::<f64>().ok()) { v["yaw"] = json!(yaw); }
            if let Some(pitch) = get_flag(&args, "--pitch").and_then(|s| s.parse::<f64>().ok()) { v["pitch"] = json!(pitch); }
            if let Some(w) = get_flag(&args, "--width").and_then(|s| s.parse::<u64>().ok()) { v["width"] = json!(w); }
            if let Some(h) = get_flag(&args, "--height").and_then(|s| s.parse::<u64>().ok()) { v["height"] = json!(h); }
            call_daemon(port, &v)
        }
        "list-parts" => call_daemon(port, &json!({ "cmd": "list_parts" })),
        "approve" => {
            let part = args.get(2).map(|s| s.as_str()).unwrap_or("");
            let iou = get_flag(&args, "--iou").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            call_daemon(port, &json!({ "cmd": "approve_part", "part": part, "iou": iou }))
        }
        "stage" => call_daemon(port, &json!({ "cmd": "stage_status" })),
        "serve" => {
            let proj = get_flag(&args, "--project").unwrap_or("default");
            daemon::run_daemon(port, projects_dir, proj, strict_sandbox)
        }
        "mcp" => {
            let proj = get_flag(&args, "--project").unwrap_or("default");
            mcp::run_mcp_stdio(projects_dir, proj, strict_sandbox)
        }
        "stop" => match daemon::send_request(port, "/stop", Some(&json!({}))) {
            Ok((_, body)) => {
                println!("{body}");
                Ok(())
            }
            Err(e) => Err(e),
        },
        "health" => match daemon::send_request(port, "/health", None) {
            Ok((status, body)) => {
                println!("{body}");
                let is_karv = status == 200
                    && serde_json::from_str::<Value>(&body)
                        .ok()
                        .and_then(|v| v.get("daemon").and_then(|x| x.as_str()).map(|s| s == "karv"))
                        .unwrap_or(false);
                if is_karv {
                    Ok(())
                } else {
                    Err(format!("port {port} did not return a healthy karv daemon response (HTTP {status})"))
                }
            }
            Err(e) => Err(e),
        },
        "status" => match daemon::send_request(port, "/status", None) {
            Ok((status, body)) => {
                println!("{body}");
                let is_karv = status == 200
                    && serde_json::from_str::<Value>(&body)
                        .ok()
                        .and_then(|v| v.get("daemon").and_then(|x| x.as_str()).map(|s| s == "karv"))
                        .unwrap_or(false);
                if is_karv {
                    Ok(())
                } else {
                    Err(format!("port {port} did not return a healthy karv daemon status (HTTP {status})"))
                }
            }
            Err(e) => Err(e),
        },
        "exec" => {
            let raw = args.get(2).cloned().unwrap_or_else(|| {
                use std::io::Read;
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s).ok();
                s
            });
            let v: Value = serde_json::from_str(&raw).unwrap_or_else(|e| {
                eprintln!("ERROR: invalid JSON: {e}");
                std::process::exit(1);
            });
            if is_local {
                let mut state = scene::ProjectState::new("exec", projects_dir);
                state.prefer_projects_dir = local_enforce_dir;
                state.strict_sandbox = strict_sandbox;
                match engine::execute(&mut state, &v) {
                    Ok(res) => {
                        println!("{}", serde_json::to_string_pretty(&res.json).unwrap_or_default());
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                call_daemon(port, &v)
            }
        }
        "script" | "run" => {
            let mut paths: Vec<String> = Vec::new();
            let mut params_map = serde_json::Map::new();
            let mut open_path: Option<String> = None;
            let mut save_path: Option<String> = None;
            let mut out_img: Option<String> = None;
            let mut no_prelude = false;
            let mut rollback = true;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--local" | "--sandbox" => { i += 1; }
                    "--no-prelude" => { no_prelude = true; i += 1; }
                    "--no-rollback" => { rollback = false; i += 1; }
                    "--port" | "--projects-dir" => { i += 2; }
                    "--open" => {
                        open_path = args.get(i + 1).cloned();
                        i += 2;
                    }
                    "--save" => {
                        save_path = args.get(i + 1).cloned();
                        i += 2;
                    }
                    "--out" | "-o" => {
                        out_img = args.get(i + 1).cloned();
                        i += 2;
                    }
                    "--set" => {
                        if let Some(kv) = args.get(i + 1) {
                            if let Some((k, v_str)) = kv.split_once('=') {
                                let jv = serde_json::from_str::<Value>(v_str)
                                    .unwrap_or_else(|_| Value::String(v_str.to_string()));
                                params_map.insert(k.trim().to_string(), jv);
                            }
                        }
                        i += 2;
                    }
                    other if other.starts_with('-') && other != "-" => {
                        i += 1;
                    }
                    p => {
                        paths.push(p.to_string());
                        i += 1;
                    }
                }
            }
            if paths.is_empty() {
                Err("usage: karv run <script1.py> [script2.py ...] [--local] [--open f.karv.json] [--save out.karv.json] [--set k=v] [--no-prelude] [--no-rollback] [--out img.png]".into())
            } else {
                run_script_files(
                    port, &paths, is_local, projects_dir, local_enforce_dir, strict_sandbox,
                    open_path.as_deref(), save_path.as_deref(), out_img.as_deref(),
                    params_map, no_prelude, rollback,
                )
            }
        }
        // Ergonomic direct CLI commands talking to the live daemon!
        "new" => {
            let name = get_flag(&args, "--name")
                .or_else(|| args.get(2).map(|s| s.as_str()).filter(|s| !s.starts_with('-')))
                .unwrap_or("untitled");
            call_daemon(port, &json!({ "cmd": "new", "name": name }))
        }
        "open" => {
            let path = args.get(2).map(|s| s.as_str()).unwrap_or("");
            call_daemon(port, &json!({ "cmd": "open", "path": path }))
        }
        "save" => {
            let mut v = json!({ "cmd": "save" });
            if let Some(p) = args.get(2).filter(|s| !s.starts_with('-')) {
                v["path"] = json!(p);
            }
            call_daemon(port, &v)
        }
        "stats" => call_daemon(port, &json!({ "cmd": "stats" })),
        "undo" => {
            let steps = args.get(2).and_then(|s| s.parse::<u64>().ok()).unwrap_or(1);
            call_daemon(port, &json!({ "cmd": "undo", "steps": steps }))
        }
        "redo" => {
            let steps = args.get(2).and_then(|s| s.parse::<u64>().ok()).unwrap_or(1);
            call_daemon(port, &json!({ "cmd": "redo", "steps": steps }))
        }
        "snap" | "snapshot" => {
            let name = args.get(2).map(|s| s.as_str()).unwrap_or("checkpoint");
            call_daemon(port, &json!({ "cmd": "snapshot", "name": name }))
        }
        "restore" => {
            let name = args.get(2).map(|s| s.as_str()).unwrap_or("checkpoint");
            call_daemon(port, &json!({ "cmd": "restore", "name": name }))
        }
        "ref" => {
            let path = args.get(2).map(|s| s.as_str()).unwrap_or("");
            call_daemon(port, &json!({ "cmd": "ref_set", "path": path }))
        }
        "render" | "inspect" | "diff" | "ref-compare" => {
            let cmd_name = match sub {
                "diff" => "diff",
                "ref-compare" => "ref_compare",
                _ => "inspect",
            };
            let mut v = json!({ "cmd": cmd_name });
            if let Some(o) = get_flag(&args, "--out").or_else(|| get_flag(&args, "-o")) {
                v["out"] = json!(o);
            } else {
                v["out"] = json!(format!("karv_{}.png", cmd_name.replace('_', "-")));
            }
            if let Some(m) = get_flag(&args, "--mode") { v["mode"] = json!(m); }
            if let Some(l) = get_flag(&args, "--lighting") { v["lighting"] = json!(l); }
            if let Some(vw) = get_flag(&args, "--view") { v["view"] = json!(vw); v["sheet"] = json!(false); }
            if has_flag(&args, "--single") { v["sheet"] = json!(false); }
            if has_flag(&args, "--sheet") { v["sheet"] = json!(true); }
            if has_flag(&args, "--wire") { v["wire"] = json!(true); }
            if has_flag(&args, "--bbox") { v["bbox"] = json!(true); }
            if has_flag(&args, "--handles") { v["handles"] = json!(true); }
            if has_flag(&args, "--lattice") { v["lattice"] = json!(true); }
            if has_flag(&args, "--faces") { v["faces"] = json!(true); }
            if has_flag(&args, "--verts") { v["verts"] = json!(true); }
            if has_flag(&args, "--skeleton") { v["skeleton"] = json!(true); }
            if has_flag(&args, "--ssaa") { v["ssaa"] = json!(true); }
            if let Some(r) = get_flag(&args, "--ao-rays").and_then(|s| s.parse::<u64>().ok()) { v["ao_rays"] = json!(r); }
            if let Some(sp) = get_flag(&args, "--samples").or_else(|| get_flag(&args, "--spp")).and_then(|s| s.parse::<u64>().ok()) { v["samples"] = json!(sp); }
            if let Some(bn) = get_flag(&args, "--bounces").and_then(|s| s.parse::<u64>().ok()) { v["bounces"] = json!(bn); }
            if has_flag(&args, "--no-denoise") { v["denoise"] = json!(false); }
            if let Some(ex) = get_flag(&args, "--exposure").and_then(|s| s.parse::<f64>().ok()) { v["exposure"] = json!(ex); }
            if let Some(ap) = get_flag(&args, "--aperture").and_then(|s| s.parse::<f64>().ok()) { v["aperture"] = json!(ap); }
            if let Some(fd) = get_flag(&args, "--focus-dist").and_then(|s| s.parse::<f64>().ok()) { v["focus_dist"] = json!(fd); }
            if let Some(fv) = get_flag(&args, "--fov").and_then(|s| s.parse::<f64>().ok()) { v["fov_deg"] = json!(fv); }
            if let Some(ds) = get_flag(&args, "--dist").and_then(|s| s.parse::<f64>().ok()) { v["dist"] = json!(ds); }
            if let Some(tg) = get_flag(&args, "--target") {
                let nums: Vec<f64> = tg.split(',').filter_map(|p| p.trim().parse::<f64>().ok()).collect();
                if nums.len() == 3 { v["target"] = json!(nums); }
            }
            if let Some(ov) = get_flag(&args, "--overlay") { v["overlay"] = json!(ov); }
            if let Some(rm) = get_flag(&args, "--ref-marks") {
                let nums: Vec<f64> = rm.split(',').filter_map(|p| p.trim().parse::<f64>().ok()).collect();
                if nums.len() == 4 { v["ref_marks"] = json!(nums); }
            }
            if let Some(qm) = get_flag(&args, "--render-marks") {
                let nums: Vec<f64> = qm.split(',').filter_map(|p| p.trim().parse::<f64>().ok()).collect();
                if nums.len() == 4 { v["render_marks"] = json!(nums); }
            }
            if let Some(zb) = get_flag(&args, "--zoom-box") {
                let nums: Vec<f64> = zb.split(',').filter_map(|p| p.trim().parse::<f64>().ok()).collect();
                if nums.len() == 6 { v["zoom_box"] = json!(nums); }
            }
            if has_flag(&args, "--no-grid") { v["grid"] = json!(false); }
            if has_flag(&args, "--no-rulers") { v["rulers"] = json!(false); }
            if has_flag(&args, "--no-shadows") { v["shadows"] = json!(false); }
            if let Some(p) = get_flag(&args, "--zoom") { v["zoom_part"] = json!(p); }
            if let Some(p) = get_flag(&args, "--only") { v["only_part"] = json!(p); }
            if let Some(w) = get_flag(&args, "--width").and_then(|s| s.parse::<u64>().ok()) { v["width"] = json!(w); }
            if let Some(h) = get_flag(&args, "--height").and_then(|s| s.parse::<u64>().ok()) { v["height"] = json!(h); }
            if let Some(yaw) = get_flag(&args, "--yaw").and_then(|s| s.parse::<f64>().ok()) { v["yaw"] = json!(yaw); }
            if let Some(pitch) = get_flag(&args, "--pitch").and_then(|s| s.parse::<f64>().ok()) { v["pitch"] = json!(pitch); }
            call_daemon(port, &v)
        }
        "export" => {
            let path = args.get(2).map(|s| s.as_str()).unwrap_or("model.glb");
            let mut v = json!({ "cmd": "export", "path": path });
            if let Some(f) = get_flag(&args, "--format") { v["format"] = json!(f); }
            call_daemon(port, &v)
        }
        "handles" => {
            let part = args.get(2).map(|s| s.as_str()).unwrap_or("");
            let count = get_flag(&args, "--count").and_then(|s| s.parse::<u64>().ok()).unwrap_or(16);
            call_daemon(port, &json!({ "cmd": "handles_init", "part": part, "count": count }))
        }
        "lattice-init" => {
            let part = args.get(2).map(|s| s.as_str()).unwrap_or("");
            let n = get_flag(&args, "--n").and_then(|s| s.parse::<u64>().ok()).unwrap_or(3);
            call_daemon(port, &json!({ "cmd": "lattice_init", "part": part, "nx": n, "ny": n, "nz": n }))
        }
        "duplicate" | "dup" => {
            let from = args.get(2).map(|s| s.as_str()).unwrap_or("");
            let to = args.get(3).map(|s| s.as_str()).unwrap_or("");
            let mut v = json!({ "cmd": "duplicate", "part": from, "to": to });
            if has_flag(&args, "--mirror-x") { v["mirror_x"] = json!(true); }
            if let Some(off) = get_flag(&args, "--offset") { v["offset"] = parse_vec3_flag(off); }
            call_daemon(port, &v)
        }
        "delete" | "rm" => {
            let part = args.get(2).map(|s| s.as_str()).unwrap_or("");
            call_daemon(port, &json!({ "cmd": "delete", "part": part }))
        }
        "set-material" | "material" => {
            let part = args.get(2).map(|s| s.as_str()).unwrap_or("");
            let preset = args.get(3).map(|s| s.as_str()).unwrap_or("default");
            let mut v = json!({ "cmd": "set_material", "part": part, "preset": preset });
            if let Some(m) = get_flag(&args, "--metallic").and_then(|s| s.parse::<f64>().ok()) { v["metallic"] = json!(m); }
            if let Some(r) = get_flag(&args, "--roughness").and_then(|s| s.parse::<f64>().ok()) { v["roughness"] = json!(r); }
            if let Some(bt) = get_flag(&args, "--bump") { v["bump_type"] = json!(bt); }
            call_daemon(port, &v)
        }
        "boolean" => {
            let a = args.get(2).map(|s| s.as_str()).unwrap_or("");
            let b = args.get(3).map(|s| s.as_str()).unwrap_or("");
            let op = args.get(4).map(|s| s.as_str()).unwrap_or("subtract");
            let mut v = json!({ "cmd": "boolean", "part": a, "other": b, "op": op });
            if let Some(to) = get_flag(&args, "--to") { v["to"] = json!(to); }
            if let Some(res) = get_flag(&args, "--res").and_then(|s| s.parse::<u64>().ok()) { v["res"] = json!(res); }
            call_daemon(port, &v)
        }
        "bevel" => {
            let part = args.get(2).map(|s| s.as_str()).unwrap_or("");
            let width = args.get(3).and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.015);
            let segs = get_flag(&args, "--segments").and_then(|s| s.parse::<u64>().ok()).unwrap_or(2);
            call_daemon(port, &json!({ "cmd": "bevel", "part": part, "width": width, "segments": segs }))
        }
        "rig-template" => {
            let preset = args.get(2).map(|s| s.as_str()).unwrap_or("humanoid");
            call_daemon(port, &json!({ "cmd": "rig_template", "preset": preset }))
        }
        "rig-auto-bind" => call_daemon(port, &json!({ "cmd": "rig_auto_bind" })),
        "anim-preset" => {
            let preset = args.get(2).map(|s| s.as_str()).unwrap_or("walk");
            let mut v = json!({ "cmd": "anim_preset", "preset": preset });
            if let Some(n) = get_flag(&args, "--name") { v["name"] = json!(n); }
            call_daemon(port, &v)
        }
        "anim-sheet" => {
            let clip = args.get(2).map(|s| s.as_str()).unwrap_or("walk");
            let mut v = json!({ "cmd": "anim_sheet", "clip": clip, "out": get_flag(&args, "--out").unwrap_or("anim_sheet.png") });
            if let Some(f) = get_flag(&args, "--frames").and_then(|s| s.parse::<u64>().ok()) { v["frames"] = json!(f); }
            if let Some(vw) = get_flag(&args, "--view") { v["view"] = json!(vw); }
            if has_flag(&args, "--skeleton") { v["skeleton"] = json!(true); }
            call_daemon(port, &v)
        }
        "anim-diagnose" => {
            let clip = args.get(2).map(|s| s.as_str()).unwrap_or("walk");
            call_daemon(port, &json!({ "cmd": "anim_diagnose", "clip": clip }))
        }
        "anim-video" | "turntable" => {
            let is_tt = sub == "turntable" || has_flag(&args, "--turntable");
            let mut v = json!({ "cmd": "anim_video", "turntable": is_tt });
            if !is_tt {
                if let Some(c) = args.get(2).filter(|s| !s.starts_with('-')) { v["clip"] = json!(c); }
            }
            if let Some(o) = get_flag(&args, "--out").or_else(|| get_flag(&args, "-o")) { v["out"] = json!(o); }
            if let Some(f) = get_flag(&args, "--frames").and_then(|s| s.parse::<u64>().ok()) { v["frames"] = json!(f); }
            if let Some(fps) = get_flag(&args, "--fps").and_then(|s| s.parse::<u64>().ok()) { v["fps"] = json!(fps); }
            if let Some(m) = get_flag(&args, "--mode") { v["mode"] = json!(m); }
            if let Some(l) = get_flag(&args, "--lighting") { v["lighting"] = json!(l); }
            if let Some(w) = get_flag(&args, "--width").and_then(|s| s.parse::<u64>().ok()) { v["width"] = json!(w); }
            if let Some(h) = get_flag(&args, "--height").and_then(|s| s.parse::<u64>().ok()) { v["height"] = json!(h); }
            if let Some(sp) = get_flag(&args, "--samples").or_else(|| get_flag(&args, "--spp")).and_then(|s| s.parse::<u64>().ok()) { v["samples"] = json!(sp); }
            if let Some(bn) = get_flag(&args, "--bounces").and_then(|s| s.parse::<u64>().ok()) { v["bounces"] = json!(bn); }
            if has_flag(&args, "--no-denoise") { v["denoise"] = json!(false); }
            if has_flag(&args, "--no-temporal") { v["temporal"] = json!(false); }
            if has_flag(&args, "--skeleton") { v["skeleton"] = json!(true); }
            call_daemon(port, &v)
        }
        "import" | "import-mesh" => {
            // Strictly validate flags BEFORE spawning daemon; pick first positional path arg
            let value_flags = ["--name", "--group", "--height", "--scale"];
            let bool_flags = [
                "--replace", "--ground", "--center", "--split-islands",
                "--bake-colors", "--merge", "--no-rig", "--no-anim", "--no-tex",
            ];
            let mut path = "";
            let mut bad_flag: Option<String> = None;
            let mut skip_v = false;
            for a in args.iter().skip(2) {
                if skip_v { skip_v = false; continue; }
                if value_flags.contains(&a.as_str()) { skip_v = true; continue; }
                if bool_flags.contains(&a.as_str()) { continue; }
                if a.starts_with('-') {
                    bad_flag = Some(format!("unknown flag '{a}' for `karv import` (run `karv import --help` for usage)"));
                    break;
                }
                if path.is_empty() {
                    path = a.as_str();
                }
            }
            if let Some(e) = bad_flag {
                Err(e)
            } else if path.is_empty() {
                Err("usage: karv import <path.glb|gltf|obj|stl> [--replace] [--name n] [--group g] [--height m] [--scale s] [--ground] [--center] [--split-islands] [--bake-colors] [--no-rig] [--no-anim] [--no-tex]".into())
            } else if std::path::Path::new(path).is_absolute() && !std::path::Path::new(path).exists() {
                // Fail fast before auto-spawning a background daemon for a nonexistent absolute file!
                Err(format!("file not found '{path}'"))
            } else {
                let mut v = json!({ "cmd": "import_mesh", "path": path });
                if has_flag(&args, "--replace") { v["replace"] = json!(true); }
                if has_flag(&args, "--ground") { v["ground"] = json!(true); }
                if has_flag(&args, "--center") { v["center"] = json!(true); }
                if has_flag(&args, "--split-islands") { v["split_islands"] = json!(true); }
                if has_flag(&args, "--bake-colors") { v["bake_vertex_colors"] = json!(true); }
                if has_flag(&args, "--merge") { v["merge_primitives"] = json!(true); }
                if has_flag(&args, "--no-rig") { v["import_rig"] = json!(false); }
                if has_flag(&args, "--no-anim") { v["import_animations"] = json!(false); }
                if has_flag(&args, "--no-tex") { v["import_textures"] = json!(false); }
                if let Some(n) = get_flag(&args, "--name") { v["name"] = json!(n); }
                if let Some(g) = get_flag(&args, "--group") { v["group"] = json!(g); }
                let mut parse_err: Option<String> = None;
                if let Some(hs) = get_flag(&args, "--height") {
                    match hs.parse::<f64>() {
                        Ok(h) if h.is_finite() && h > 0.0 => { v["normalize_height"] = json!(h); }
                        _ => parse_err = Some(format!("invalid --height '{hs}': must be a finite positive number")),
                    }
                }
                if parse_err.is_none() {
                    if let Some(ss) = get_flag(&args, "--scale") {
                        match ss.parse::<f64>() {
                            Ok(sc) if sc.is_finite() && sc > 0.0 => { v["scale"] = json!(sc); }
                            _ => parse_err = Some(format!("invalid --scale '{ss}': must be a finite positive number")),
                        }
                    }
                }
                if let Some(e) = parse_err { Err(e) } else { call_daemon(port, &v) }
            }
        }
        "mesh-diagnose" => {
            let mut v = json!({ "cmd": "mesh_diagnose" });
            if let Some(p) = args.get(2).filter(|s| !s.starts_with('-')) { v["part"] = json!(p); }
            call_daemon(port, &v)
        }
        "mesh-repair" => {
            let mut v = json!({ "cmd": "mesh_repair" });
            if let Some(p) = args.get(2).filter(|s| !s.starts_with('-')) { v["part"] = json!(p); }
            if has_flag(&args, "--fill-holes") { v["fill_holes"] = json!(true); }
            if has_flag(&args, "--ground") { v["ground"] = json!(true); }
            if has_flag(&args, "--recenter") { v["recenter"] = json!(true); }
            call_daemon(port, &v)
        }
        "split-islands" => {
            let mut part = "";
            let mut bad_flag: Option<String> = None;
            let mut skip_v = false;
            for a in args.iter().skip(2) {
                if skip_v { skip_v = false; continue; }
                if a == "--min-tris" { skip_v = true; continue; }
                if a.starts_with('-') {
                    bad_flag = Some(format!("unknown flag '{a}' for `karv split-islands` (run `karv split-islands --help` for usage)"));
                    break;
                }
                if part.is_empty() {
                    part = a.as_str();
                }
            }
            if let Some(e) = bad_flag {
                Err(e)
            } else if part.is_empty() {
                Err("usage: karv split-islands <part> [--min-tris N]".into())
            } else {
                let mut v = json!({ "cmd": "split_islands", "part": part });
                if let Some(mt) = get_flag(&args, "--min-tris").and_then(|s| s.parse::<u64>().ok()) { v["min_tris"] = json!(mt); }
                call_daemon(port, &v)
            }
        }
        "bake-textures" => {
            let mut v = json!({ "cmd": "bake_textures" });
            if let Some(p) = args.get(2).filter(|s| !s.starts_with('-')) { v["part"] = json!(p); }
            call_daemon(port, &v)
        }
        "bench" => run_benchmark(projects_dir),
        _ => Err(format!("unknown subcommand '{sub}'. Run `karv --help` for usage.")),
    };

    if let Err(e) = result {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}

fn call_daemon(port: u16, payload: &Value) -> Result<(), String> {
    let req_dir = DAEMON_PROJECTS_DIR.get().and_then(|o| o.as_deref());
    let req_sb = DAEMON_SANDBOX.load(Ordering::Relaxed);
    // Only auto-spawn the convenience default daemon when user did NOT explicitly target a custom --port!
    if !EXPLICIT_PORT.load(Ordering::Relaxed) {
        daemon::ensure_daemon_running(port, req_dir, req_sb)?;
    }
    let (status, body) = daemon::send_request(port, "/exec", Some(payload))?;
    println!("{body}");
    if status >= 400 {
        return Err(format!("daemon returned HTTP {status}"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_script_files(
    port: u16,
    paths: &[String],
    local: bool,
    projects_dir: PathBuf,
    enforce_dir: bool,
    strict_sandbox: bool,
    open_path: Option<&str>,
    save_path: Option<&str>,
    out_img: Option<&str>,
    params_map: serde_json::Map<String, Value>,
    no_prelude: bool,
    rollback: bool,
) -> Result<(), String> {
    let all_py_files = paths.iter().all(|p| p != "-" && p.to_ascii_lowercase().ends_with(".py"));
    if all_py_files {
        // When talking to the default daemon, absolutize existing CWD-relative .py paths so `karv run examples/foo.py` works out of the box!
        let resolved_paths: Vec<String> = if !local && !strict_sandbox {
            paths.iter().map(|p| {
                let pb = PathBuf::from(p);
                if pb.is_relative() && pb.is_file() {
                    std::fs::canonicalize(&pb)
                        .or_else(|_| std::env::current_dir().map(|cwd| cwd.join(&pb)))
                        .map(|ap| ap.to_string_lossy().to_string())
                        .unwrap_or_else(|_| p.clone())
                } else {
                    p.clone()
                }
            }).collect()
        } else {
            paths.to_vec()
        };
        let mut payload = if resolved_paths.len() == 1 {
            json!({ "cmd": "script", "path": resolved_paths[0], "no_prelude": no_prelude, "rollback": rollback })
        } else {
            json!({ "cmd": "script", "paths": resolved_paths, "no_prelude": no_prelude, "rollback": rollback })
        };
        if !params_map.is_empty() {
            payload["params"] = Value::Object(params_map);
        }
        if let Some(o) = out_img {
            payload["out"] = json!(o);
        }
        if local {
            let mut state = scene::ProjectState::new("script", projects_dir);
            state.prefer_projects_dir = enforce_dir;
            state.strict_sandbox = strict_sandbox;
            if let Some(op) = open_path {
                engine::execute(&mut state, &json!({ "cmd": "open", "path": op }))?;
            }
            let res = engine::execute(&mut state, &payload)?;
            if let Some(sp) = save_path {
                engine::execute(&mut state, &json!({ "cmd": "save", "path": sp }))?;
            }
            println!("{}", serde_json::to_string_pretty(&res.json).unwrap_or_default());
            return Ok(());
        } else {
            if let Some(op) = open_path {
                call_daemon(port, &json!({ "cmd": "open", "path": op }))?;
            }
            call_daemon(port, &payload)?;
            if let Some(sp) = save_path {
                call_daemon(port, &json!({ "cmd": "save", "path": sp }))?;
            }
            return Ok(());
        }
    }

    // Legacy single-file stdin / JSON / JSONL / .karv runner (or multi-file mixed fallback)
    if paths.len() > 1 {
        return Err("multi-file `karv run` requires .py scripts".into());
    }
    let path = &paths[0];
    let (text, from_stdin) = if path == "-" {
        use std::io::Read;
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf).map_err(|e| format!("failed to read stdin: {e}"))?;
        (buf, true)
    } else {
        (std::fs::read_to_string(path).map_err(|e| format!("failed to read {path}: {e}"))?, false)
    };
    let trimmed = text.trim();
    let first_code_line = text
        .lines()
        .map(|l| l.trim())
        .find(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("//"))
        .unwrap_or("");
    let is_py = path.to_ascii_lowercase().ends_with(".py")
        || (from_stdin && !first_code_line.starts_with('[') && !first_code_line.starts_with('{'));
    if is_py {
        let mut payload = json!({ "cmd": "script", "code": text, "no_prelude": no_prelude, "rollback": rollback });
        if !params_map.is_empty() { payload["params"] = Value::Object(params_map); }
        if let Some(o) = out_img { payload["out"] = json!(o); }
        return if local {
            let mut state = scene::ProjectState::new("script", projects_dir);
            state.prefer_projects_dir = enforce_dir;
            state.strict_sandbox = strict_sandbox;
            if let Some(op) = open_path {
                engine::execute(&mut state, &json!({ "cmd": "open", "path": op }))?;
            }
            let res = engine::execute(&mut state, &payload)?;
            if let Some(sp) = save_path {
                engine::execute(&mut state, &json!({ "cmd": "save", "path": sp }))?;
            }
            println!("{}", serde_json::to_string_pretty(&res.json).unwrap_or_default());
            Ok(())
        } else {
            if let Some(op) = open_path { call_daemon(port, &json!({ "cmd": "open", "path": op }))?; }
            call_daemon(port, &payload)?;
            if let Some(sp) = save_path { call_daemon(port, &json!({ "cmd": "save", "path": sp }))?; }
            Ok(())
        };
    }
    let batch_payload = if trimmed.starts_with('[') {
        let cmds: Value = serde_json::from_str(trimmed).map_err(|e| format!("invalid JSON array: {e}"))?;
        json!({ "cmd": "batch", "commands": cmds, "atomic": rollback })
    } else if trimmed.starts_with('{') && serde_json::from_str::<Value>(trimmed).is_ok() {
        serde_json::from_str(trimmed).map_err(|e| format!("invalid JSON object: {e}"))?
    } else {
        let mut cmds = Vec::new();
        for (idx, line) in text.lines().enumerate() {
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') || l.starts_with("//") {
                continue;
            }
            let v: Value = serde_json::from_str(l)
                .map_err(|e| format!("line {} invalid JSON: {e}", idx + 1))?;
            cmds.push(v);
        }
        json!({ "cmd": "batch", "commands": cmds, "atomic": rollback })
    };

    if local {
        let mut state = scene::ProjectState::new("script", projects_dir);
        state.prefer_projects_dir = enforce_dir;
        state.strict_sandbox = strict_sandbox;
        if let Some(op) = open_path {
            engine::execute(&mut state, &json!({ "cmd": "open", "path": op }))?;
        }
        let res = engine::execute(&mut state, &batch_payload)?;
        if let Some(sp) = save_path {
            engine::execute(&mut state, &json!({ "cmd": "save", "path": sp }))?;
        }
        println!("{}", serde_json::to_string_pretty(&res.json).unwrap_or_default());
        Ok(())
    } else {
        if let Some(op) = open_path { call_daemon(port, &json!({ "cmd": "open", "path": op }))?; }
        call_daemon(port, &batch_payload)?;
        if let Some(sp) = save_path { call_daemon(port, &json!({ "cmd": "save", "path": sp }))?; }
        Ok(())
    }
}

fn run_benchmark(projects_dir: PathBuf) -> Result<(), String> {
    let mut state = scene::ProjectState::new("bench", projects_dir);
    let t0 = std::time::Instant::now();
    // Sculpt organic clay head + ears via SDF Surface Nets
    engine::execute(&mut state, &json!({ "cmd": "clay_init", "part": "head" }))?;
    engine::execute(&mut state, &json!({ "cmd": "clay_add", "part": "head", "id": "skull", "shape": "ellipsoid", "center": [0,1.0,0], "radii": [0.32,0.30,0.29], "color": "#f2c4a2" }))?;
    engine::execute(&mut state, &json!({ "cmd": "clay_add", "part": "head", "id": "cheek", "shape": "ellipsoid", "center": [0.16,0.92,0.12], "radii": [0.15,0.12,0.13], "mirror_x": true, "blend": 0.08, "color": "#f2c4a2" }))?;
    engine::execute(&mut state, &json!({ "cmd": "clay_add", "part": "head", "id": "chin", "shape": "sphere", "center": [0,0.77,0.12], "radius": 0.12, "blend": 0.09, "color": "#f2c4a2" }))?;
    engine::execute(&mut state, &json!({ "cmd": "clay_add", "part": "head", "id": "ear", "shape": "ellipsoid", "center": [0.33,0.96,-0.02], "radii": [0.06,0.08,0.04], "mirror_x": true, "blend": 0.04, "color": "#eab492" }))?;
    let t_sdf = std::time::Instant::now();
    let r_build = engine::execute(&mut state, &json!({ "cmd": "clay_build", "part": "head", "res": 40, "flat": true, "decimate_tris": 650 }))?;
    let sdf_ms = t_sdf.elapsed().as_secs_f64() * 1000.0;

    let t_sculpt = std::time::Instant::now();
    engine::execute(&mut state, &json!({ "cmd": "grab", "part": "head", "pos": [0,0.77,0.22], "radius": 0.18, "delta": [0,-0.02,0.05] }))?;
    engine::execute(&mut state, &json!({ "cmd": "pinch", "part": "head", "pos": [0,0.93,0.29], "radius": 0.09, "strength": 0.5 }))?;
    engine::execute(&mut state, &json!({ "cmd": "smooth", "part": "head", "pos": [0,0.95,0], "radius": 0.4, "iters": 3 }))?;
    let sculpt_ms = t_sculpt.elapsed().as_secs_f64() * 1000.0;

    let t_ren = std::time::Instant::now();
    let r_ren = engine::execute(&mut state, &json!({ "cmd": "inspect", "sheet": true, "width": 960, "height": 600, "handles": false, "rulers": true }))?;
    let ren_ms = t_ren.elapsed().as_secs_f64() * 1000.0;

    println!("{}", serde_json::to_string_pretty(&json!({
        "ok": true,
        "threads_cap": math::worker_threads(),
        "sdf_build_and_qem_ms": (sdf_ms * 10.0).round() / 10.0,
        "3_brush_sculpt_ops_ms": (sculpt_ms * 10.0).round() / 10.0,
        "6_panel_shadow_sheet_ms": (ren_ms * 10.0).round() / 10.0,
        "total_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
        "mesh_after_qem": { "verts": r_build.json["verts"], "tris": r_build.json["tris"] },
        "png_bytes": r_ren.png_bytes.as_ref().map(|b| b.len()).unwrap_or(0),
    })).unwrap());
    Ok(())
}

fn get_flag<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    for i in 0..args.len() {
        if args[i] == flag {
            return args.get(i + 1).map(|s| s.as_str());
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_vec3_flag(s: &str) -> Value {
    let vals: Vec<f64> = s
        .split(',')
        .filter_map(|p| p.trim().parse::<f64>().ok())
        .collect();
    if vals.len() == 3 {
        json!(vals)
    } else {
        json!([0.0, 0.0, 0.0])
    }
}

fn parse_num_list(s: &str) -> Value {
    json!(s.split(',').filter_map(|p| p.trim().parse::<f64>().ok()).collect::<Vec<_>>())
}

fn print_guide() {
    println!("{}", docs::GUIDE_TEXT);
}

fn print_schema(filter: Option<&str>) {
    let schemas = docs::schema_json();
    if let Some(k) = filter {
        if let Some(v) = schemas.get(k) {
            println!("{k}: {}", v.as_str().unwrap_or(""));
        } else {
            eprintln!("ERROR: unknown command '{k}'. Run `karv schema` to list all.");
            std::process::exit(1);
        }
        return;
    }
    println!("{}", serde_json::to_string_pretty(&schemas).unwrap());
}

fn print_help() {
    println!(
        "karv - CLI 3D sculpting engine and MCP server

USAGE:
  karv --version | -V | version               Print Karv version
  karv docs [topic|--query kw|--cmd name]     Progressive-disclosure docs & search
  karv guide                                  Print workflow and coordinate conventions
  karv schema [cmd]                           Print JSON parameter schema
  karv serve [--port 4729] [--project name] [--projects-dir dir] [--sandbox]
  karv mcp [--project name] [--projects-dir dir] [--sandbox]
  (--projects-dir sets default dir for relative paths and blocks '../' traversal; add --sandbox to jail absolute paths too)
  karv stop [--port 4729] | health | status   Manage daemon (or set KARV_PORT)
  karv new <project> | open <path> | save [path]
  karv list-parts | stage | approve <part> [--iou v]
  karv undo [n] | redo [n] | snap <name> | restore <name>
  karv ref <image.png|jpg>                    Load reference image
  karv ref-grid [--out p.png] [--div 10] [--crop x0,y0,x1,y1]
  karv ref-pick <x> <y> [x1 y1] [--radius 3]  Sample #HEX + dark/light pair
  karv ref-palette [count]                    Extract foreground palette
  karv ref-measure [--crop x0,y0,x1,y1]       Measure silhouette ratios
  karv ref-contour [--crop ...] [--color hex] Extract radial contour points
  karv ref-calibrate [h] [--crop ...] [--center-x x] [--unit-y y0,y1]
  karv ref-ruler [x0 y0 x1 y1] [--label s] [--out p.png] [--crop ...]
  karv ref-analyze [--crop ...] [--out p.png]
  karv ref-compare [--out cmp.png] [--yaw deg --pitch deg]
  karv part-compare --only <part> [--crop ...] [--out p.png]
  karv run <script.py|script.karv|script.json|-> [--local] [--projects-dir dir] [--sandbox]
  karv eval \"<code>\" [--local]                Execute inline Python script
  karv exec '<json>'                          Execute JSON command
  karv inspect [--out p.png] [--mode ...] [--lighting studio|daylight|miami|sunset|night_neon|dramatic]
                 [--sheet|--single --view ...] [--ssaa] [--zoom-box x0,y0,z0,x1,y1,z1]
                 [--wire] [--bbox] [--handles] [--lattice] [--faces] [--verts] [--skeleton] [--ao-rays N] [--zoom part] [--only part]
  karv set-material <part> <preset> [--metallic v] [--roughness v] [--bump kind]
  karv boolean <a> <b> <union|subtract|intersect> [--to name] [--res 64]
  karv bevel <part> [width] [--segments 2]
  karv rig-template [humanoid|humanoid_fingers|chibi|chibi_fingers|biped|quadruped] | rig-auto-bind
  karv anim-preset <idle|walk|run|jump|wave|attack|celebrate> [--name clip]
  karv anim-sheet <clip> [--frames 8] [--view hero] [--skeleton] [--out sheet.png]
  karv anim-video <clip> [--out walk.mp4|.gif] [--frames 24] [--fps 24] [--mode shaded|studio] [--skeleton]
  karv turntable [--out spin.mp4|.gif] [--frames 36] [--mode shaded|studio] [--lighting studio|daylight|miami|sunset|night_neon|dramatic]
  karv anim-diagnose <clip>
  karv diff [--out diff.png]                  Before/after displacement heatmap
  karv import <path.glb|gltf|obj|stl> [--replace] [--height m] [--ground] [--center] [--split-islands]
  karv mesh-diagnose [part] | mesh-repair [part] [--fill-holes] | split-islands <part> | bake-textures [part]
  karv export <path.glb|obj|stl>              Export game-ready 3D asset (PBR + rig + anim + morphs)
  karv bench                                  Benchmark core operations"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;
    use crate::render::{RenderMode, RenderOptions, render_scene};
    use crate::scene::{CachedImage, ProjectState};
    use serde_json::json;

    fn test_state(name: &str) -> ProjectState {
        let dir = std::env::temp_dir().join(format!("karv_test_{name}"));
        let _ = std::fs::create_dir_all(&dir);
        ProjectState::new(name, dir)
    }

    #[test]
    fn test_bvh_axis_aligned_face_ray() {
        let mut st = test_state("bvh_axis");
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "left", "shape": "box", "size": [0.5, 1.0, 0.5], "pos": [-0.25, 0.5, 0.0] })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "right", "shape": "box", "size": [0.5, 1.0, 0.5], "pos": [0.25, 0.5, 0.0] })).unwrap();
        let bvh = raytrace::SceneBvh::build(&st.scene, None, None);
        // Exact axis-aligned ray right on x=0 seam (dir.x == 0.0, dir.y == 0.0)
        let hit = bvh.trace_pt(Vec3::new(0.0, 0.5, 3.0), Vec3::new(0.0, 0.0, -1.0), 100.0);
        assert!(hit.is_some(), "axis-aligned ray on x=0 AABB face must hit");
        assert!(bvh.occluded(Vec3::new(0.0, 0.5, 3.0), Vec3::new(0.0, 0.0, -1.0), 100.0));
    }

    #[test]
    fn test_glass_preset_not_opaque_shadow() {
        let mut st = test_state("glass_shadow");
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "dome", "shape": "sphere", "size": [1.0, 1.0, 1.0], "pos": [0.0, 0.5, 0.0] })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "set_material", "part": "dome", "preset": "glass" })).unwrap();
        let bvh = raytrace::SceneBvh::build(&st.scene, None, None);
        assert!(!bvh.occluded(Vec3::new(0.0, 0.5, 0.0), Vec3::Y, 10.0), "built-in glass preset should not cast pitch-black opaque shadow");
    }

    #[test]
    fn test_cut_mesh_with_hem_and_offset() {
        let mut st = test_state("cut_mesh");
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "torso", "shape": "cylinder", "r_bot": 0.2, "r_top": 0.22, "height": 1.0, "sides": 24, "rings": 10 })).unwrap();
        let res = engine::execute(&mut st, &json!({
            "cmd": "cut_mesh",
            "part": "torso",
            "to": "shirt",
            "offset": 0.004,
            "y_min": -0.25,
            "y_max": 0.25,
            "hem_radius": 0.005,
            "hem_part": "shirt_hem",
            "hem_color": "#ffffff"
        })).unwrap();
        assert_eq!(res.json["ok"], json!(true));
        assert!(res.json["cut_loops"].as_u64().unwrap_or(0) >= 2);
        assert!(res.json["hem_tris"].as_u64().unwrap_or(0) > 0);
        let shirt = st.scene.parts.get("shirt").expect("shirt created");
        let bb = shirt.mesh.bbox();
        assert!((bb.min.y - (-0.25)).abs() < 0.01 && (bb.max.y - 0.25).abs() < 0.01, "exact cut bounds: {:?}", bb);
        assert!(st.scene.parts.contains_key("shirt_hem"), "separate hem_part created");
    }

    #[test]
    fn test_shade_ellipsoid_normal_transfer() {
        let mut st = test_state("shade_ellip");
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "head", "shape": "box", "size": [0.4, 0.5, 0.4], "segs": 3 })).unwrap();
        let res = engine::execute(&mut st, &json!({
            "cmd": "shade", "part": "head", "flat": false, "normal_target": "ellipsoid", "normal_blend": 1.0
        })).unwrap();
        assert_eq!(res.json["normal_target"], json!("ellipsoid"));
        let p = st.scene.parts.get("head").unwrap();
        assert!(!p.mesh.flat_shading);
        // Top-front-right corner normal should point smoothly diagonally outward instead of purely axis-aligned!
        let has_diag = p.mesh.normals.iter().any(|n| n.x.abs() > 0.3 && n.y.abs() > 0.3 && n.z.abs() > 0.3);
        assert!(has_diag, "ellipsoid normal blend should produce smooth outward normals");
    }

    #[test]
    fn test_toon_render_mode() {
        let mut st = test_state("toon_mode");
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "ball", "shape": "sphere", "size": [0.8, 0.8, 0.8], "pos": [0.0, 0.4, 0.0], "color": "#f2cfc0" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "set_material", "part": "ball", "preset": "skin" })).unwrap();
        let mut opts = RenderOptions::default();
        opts.mode = RenderMode::Toon;
        opts.sheet = false;
        opts.width = 160;
        opts.height = 160;
        let (fb, _) = render_scene(&st.scene, &opts, None, None);
        assert_eq!(fb.rgba.len(), 160 * 160 * 4);
        assert!(fb.sil_mask.iter().any(|&v| v), "toon mode must render visible foreground");
    }

    #[test]
    fn test_ref_compare_anaglyph_and_landmarks() {
        let mut st = test_state("ref_cmp");
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "box1", "shape": "box", "size": [0.6, 1.0, 0.4], "pos": [0.0, 0.5, 0.0], "color": "#336699" })).unwrap();
        // Synthesize a clean reference image from a front render of the same scene
        let mut ro = RenderOptions::default();
        ro.sheet = false;
        ro.view = "front".into();
        ro.show_grid = false;
        ro.show_rulers = false;
        ro.show_labels = false;
        ro.width = 240;
        ro.height = 240;
        let (ref_fb, _) = render_scene(&st.scene, &ro, None, None);
        st.ref_image = Some(CachedImage::new("synth.png".into(), ref_fb.w, ref_fb.h, ref_fb.rgba));
        let res = engine::execute(&mut st, &json!({
            "cmd": "ref_compare",
            "view": "front",
            "width": 240,
            "height": 240,
            "overlay": "anaglyph",
            "ref_marks": [0.5, 0.2, 0.5, 0.8],
            "render_marks": [0.5, 0.2, 0.5, 0.8]
        })).unwrap();
        let meta = &res.json["render_meta"];
        assert_eq!(meta["align_used"], json!("landmarks"));
        assert_eq!(meta["overlay"], json!("anaglyph"));
        assert!(meta["silhouette_iou"].as_f64().unwrap_or(0.0) > 0.90);
        assert!(meta["internal_edge_agree"].as_f64().unwrap_or(0.0) > 0.50);
    }

    #[test]
    fn test_light_delete_atomic_undo_and_morph_single_deform() {
        let mut st = test_state("undo_morph");
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "cube", "shape": "box", "size": [1.0, 1.0, 1.0] })).unwrap();
        let rev0 = st.scene.revision;
        let u0 = st.undo_stack.len();
        assert!(engine::execute(&mut st, &json!({ "cmd": "light_delete", "name": "missing" })).is_err());
        assert_eq!(st.scene.revision, rev0);
        assert_eq!(st.undo_stack.len(), u0);

        engine::execute(&mut st, &json!({ "cmd": "snapshot", "name": "rest" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "transform", "part": "cube", "scale": [2.0, 1.0, 1.0] })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "morph_save", "part": "cube", "name": "wide", "base_snapshot": "rest", "restore_base": true })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "morph_set", "part": "cube", "name": "wide", "weight": 1.0 })).unwrap();
        let baked = rig::evaluate_scene_deforms(&st.scene).expect("morph baked");
        assert!(baked.parts["cube"].mesh.morph_weights.is_empty(), "morph_weights cleared after bake to prevent 2x deformation");
        assert!(rig::evaluate_scene_deforms(&baked).is_none(), "second evaluate_scene_deforms must be a no-op");
    }

    #[test]
    fn test_mp4_rejects_odd_dims_and_encodes_bt601() {
        let mut st = test_state("mp4_bt601");
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "s", "shape": "sphere", "size": [0.8, 0.8, 0.8] })).unwrap();
        let odd_fb = render::Framebuffer::new(15, 16, [40, 80, 120]);
        let bad_p = st.projects_dir.join("odd.mp4");
        assert!(video::write_mp4_h264(&bad_p, &[odd_fb], 24, 22).is_err());
        let ok_fb1 = render::Framebuffer::new(64, 64, [40, 80, 120]);
        let ok_fb2 = render::Framebuffer::new(64, 64, [40, 80, 120]);
        let ok_p = st.projects_dir.join("ok.mp4");
        let nbytes = video::write_mp4_h264(&ok_p, &[ok_fb1, ok_fb2], 24, 22).unwrap();
        assert!(nbytes > 200);
        let raw = std::fs::read(&ok_p).unwrap();
        assert!(raw.windows(4).any(|w| w == b"avcC"));
        let _ = std::fs::remove_file(&ok_p);
    }

    #[test]
    fn test_cut_mesh_coarse_slab_corner_invert_and_skinned_hem() {
        let mut st = test_state("cut_p0");
        // Coarse 1-segment box spanning [-0.5, 0.5]: triangles cross BOTH y_min and y_max (previously failed!)
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "box_c", "shape": "box", "size": [1.0, 1.0, 1.0], "segs": 1 })).unwrap();
        let slab = engine::execute(&mut st, &json!({
            "cmd": "cut_mesh", "part": "box_c", "to": "slab", "y_min": -0.15, "y_max": 0.15, "hem_radius": 0.01
        })).unwrap();
        assert_eq!(slab.json["ok"], json!(true));
        let sbb = st.scene.parts["slab"].mesh.bbox();
        assert!((sbb.min.y - (-0.15)).abs() < 0.02 && (sbb.max.y - 0.15).abs() < 0.02);
        // Inverted complement cut (peels outside pieces cleanly!)
        let inv = engine::execute(&mut st, &json!({
            "cmd": "cut_mesh", "part": "box_c", "to": "not_corner", "x_min": 0.0, "y_min": 0.0, "invert": true
        })).unwrap();
        assert_eq!(inv.json["ok"], json!(true));
        assert!(inv.json["tris"].as_u64().unwrap_or(0) >= 6);
        // Plane null must NOT activate bogus y>=0 plane, and hem_part == to must error cleanly
        assert!(engine::execute(&mut st, &json!({ "cmd": "cut_mesh", "part": "box_c", "plane_point": null })).is_err());
        assert!(engine::execute(&mut st, &json!({ "cmd": "cut_mesh", "part": "box_c", "to": "x", "y_min": 0.0, "hem_radius": 0.01, "hem_part": "x" })).is_err());

        // Skinned cylinder cut with thickness + merged hem: bone 1 weights MUST survive on shell AND merged hem!
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "arm", "shape": "cylinder", "r_bot": 0.15, "r_top": 0.15, "height": 1.0, "sides": 16, "rings": 8 })).unwrap();
        {
            let m = &mut st.scene.parts.get_mut("arm").unwrap().mesh;
            let nv = m.positions.len();
            m.skin_joints = vec![[1, 0, 0, 0]; nv];
            m.skin_weights = vec![[1.0, 0.0, 0.0, 0.0]; nv];
            m.uvs = vec![[0.5, 0.5]; nv];
        }
        let sk = engine::execute(&mut st, &json!({
            "cmd": "cut_mesh", "part": "arm", "to": "sleeve", "y_min": -0.25, "y_max": 0.25, "thickness": 0.005, "hem_radius": 0.006, "hem_merge": true
        })).unwrap();
        assert_eq!(sk.json["ok"], json!(true));
        let sl = &st.scene.parts["sleeve"].mesh;
        assert_eq!(sl.skin_joints.len(), sl.positions.len());
        assert!(sl.skin_joints.iter().all(|j| j[0] == 1), "both shell and merged hem must inherit bone 1 (not bone 0!)");
    }

    #[test]
    fn test_shade_and_ref_compare_validation_edge_cases() {
        let mut st = test_state("val_edges");
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "p1", "shape": "sphere", "size": [0.5, 0.5, 0.5] })).unwrap();
        // part="all" with normal_target="ellipsoid" must report 0.75 (not 0.0!), and normal_blend-only must stay smooth!
        let r_all = engine::execute(&mut st, &json!({ "cmd": "shade", "part": "all", "normal_target": "ellipsoid", "mode": null })).unwrap();
        assert_eq!(r_all.json["flat"], json!(false));
        assert_eq!(r_all.json["normal_blend"], json!(0.75));
        let r_nb = engine::execute(&mut st, &json!({ "cmd": "shade", "part": "p1", "normal_blend": 0.5 })).unwrap();
        assert_eq!(r_nb.json["flat"], json!(false));
        assert!(!st.scene.parts["p1"].mesh.flat_shading);
        // XOR ref_marks without render_marks and invalid overlay must error cleanly
        assert!(engine::execute(&mut st, &json!({ "cmd": "inspect", "ref_marks": [0.1, 0.1, 0.9, 0.9] })).is_err());
        assert!(engine::execute(&mut st, &json!({ "cmd": "inspect", "overlay": "blnd" })).is_err());
        assert!(engine::execute(&mut st, &json!({ "cmd": "inspect", "align": "landmarks" })).is_err());
    }

    #[test]
    fn test_tex2d_pbr_canvas_bevel_crack_expr_and_bake() {
        let mut st = test_state("tex_pbr");
        assert_eq!(engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "stone", "size": 128, "tile": true, "bg": "#262418", "bg_height": 0.08, "rough": 0.92 })).unwrap().json["ok"], json!(true));
        assert_eq!(engine::execute(&mut st, &json!({ "cmd": "tex_noise", "name": "stone", "kind": "fbm", "channel": "albedo", "freq": 6, "ramp": ["#5c492e", "#94784d"], "alpha": 0.8 })).unwrap().json["ok"], json!(true));
        // Slab crossing edge (tests automatic 3x3 periodic wrapping!) with concentric ZBrush bevel + worn highlight + clip_next
        assert_eq!(engine::execute(&mut st, &json!({
            "cmd": "tex_poly", "name": "stone",
            "points": [[-20.0, 10.0], [50.0, 10.0], [50.0, 74.0], [-20.0, 74.0]],
            "grad": ["#c4a878", "#8f7349", "v"],
            "height": 0.88, "bevel": 8.0, "bevel_steps": 8, "bevel_edge_h": 0.20,
            "bevel_highlight": "#f2dec0", "tilt": [0.15, -0.10],
            "rough": 0.56, "shadow": [1.0, 3.0, 4.0, "#100c08", 0.75], "clip_next": true
        })).unwrap().json["ok"], json!(true));
        assert_eq!(engine::execute(&mut st, &json!({
            "cmd": "tex_crack", "name": "stone",
            "points": [[10.0, 20.0], [22.0, 40.0], [32.0, 56.0]], "width": [2.8, 0.4], "depth": 0.65
        })).unwrap().json["ok"], json!(true));
        assert_eq!(engine::execute(&mut st, &json!({ "cmd": "tex_unclip", "name": "stone" })).unwrap().json["ok"], json!(true));
        // Per-pixel Rust expression shader
        assert_eq!(engine::execute(&mut st, &json!({
            "cmd": "tex_expr", "name": "stone", "channel": "rough",
            "expr": "clamp(rough + (fbm(u, v, 8, 3, 7) - 0.5) * 0.12, 0.2, 0.98)"
        })).unwrap().json["ok"], json!(true));
        assert_eq!(engine::execute(&mut st, &json!({ "cmd": "tex_filter", "name": "stone", "filter": "edge_wear", "strength": 0.25 })).unwrap().json["ok"], json!(true));

        let b_gl = engine::execute(&mut st, &json!({ "cmd": "tex_bake", "name": "stone", "normal_strength": 3.0, "normal_format": "opengl", "ao_to_albedo": 0.15 })).unwrap();
        assert_eq!(b_gl.json["ok"], json!(true));
        // Edge-wrapping polygon must have low seam error!
        assert!(b_gl.json["seam_error_height"].as_f64().unwrap() < 0.08);

        // Verify DirectX Y-flip inverts green channel compared to OpenGL!
        let gl_g = st.tex_canvases["stone"].baked_normal.iter().skip(1).step_by(4).copied().collect::<Vec<u8>>();
        engine::execute(&mut st, &json!({ "cmd": "tex_bake", "name": "stone", "normal_strength": 3.0, "normal_format": "directx" })).unwrap();
        let dx_g = st.tex_canvases["stone"].baked_normal.iter().skip(1).step_by(4).copied().collect::<Vec<u8>>();
        assert!(gl_g.iter().zip(dx_g.iter()).any(|(&a, &b)| (a as i32 - b as i32).abs() > 20));
        // Inspect contact sheet PNG
        let ins = engine::execute(&mut st, &json!({ "cmd": "tex_inspect", "name": "stone", "view": "sheet", "tile_2x2": true, "size": 160 })).unwrap();
        assert!(ins.png_bytes.as_ref().map(|b| b.len()).unwrap_or(0) > 2000);
    }

    #[test]
    fn test_tex2d_scatter_layers_text_export_and_load_roundtrip() {
        let mut st = test_state("tex_scatter");
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "foliage", "size": 128, "tile": true, "bg": "#244c12" })).unwrap();
        let sc = engine::execute(&mut st, &json!({
            "cmd": "tex_scatter", "name": "foliage", "kind": "blade", "grid": 12,
            "wind_freq": 4.0, "wind_amp": 90.0, "colors": ["#214910", "#427617", "#94bd26"],
            "len": [12, 22], "width": [3, 6], "height": [0.3, 0.85], "rough": [0.55, 0.85], "seed": 42
        })).unwrap();
        assert_eq!(sc.json["drawn"], json!(144));
        engine::execute(&mut st, &json!({ "cmd": "tex_layer_begin", "name": "foliage" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "tex_text", "name": "foliage", "text": "KARV", "x": 64, "y": 48, "size": 24,
            "color": "#ffd966", "height": 0.95, "metallic": 0.9, "rough": 0.25
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_layer_end", "name": "foliage", "opacity": 0.95, "blend": "normal", "blur": 0.5 })).unwrap();

        let dir = st.projects_dir.join("tex_out");
        let exp = engine::execute(&mut st, &json!({
            "cmd": "tex_export", "name": "foliage", "dir": dir.to_string_lossy(),
            "maps": ["albedo", "normal", "roughness", "orm"]
        })).unwrap();
        assert_eq!(exp.json["files"].as_array().unwrap().len(), 4);
        let alb_path = exp.json["files"][0].as_str().unwrap();
        let ld = engine::execute(&mut st, &json!({ "cmd": "tex_load", "name": "reloaded", "path": alb_path, "channel": "albedo" })).unwrap();
        assert_eq!(ld.json["width"], json!(128));
    }

    #[test]
    fn test_tex2d_apply_slope_uv_viewport_normal_and_glb_export() {
        let mut st = test_state("tex_3d_roof");
        // Build a pitched gable roof prism + wall box
        engine::execute(&mut st, &json!({
            "cmd": "extrude", "name": "roof",
            "polygon": [[-1.6, 1.5], [0.0, 2.7], [1.6, 1.5], [1.45, 1.35], [0.0, 2.48], [-1.45, 1.35]],
            "depth": 3.0, "color": "#553322"
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "wall", "shape": "box", "size": [2.8, 1.6, 2.6], "pos": [0.0, 0.8, 0.0], "color": "#999999" })).unwrap();

        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "shingles", "size": 128, "tile": true, "bg": "#15202b", "bg_height": 0.1 })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_noise", "name": "shingles", "kind": "bricks", "channel": "height", "cols": 4, "rows": 8, "mortar": 0.06 })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_noise", "name": "shingles", "kind": "bricks", "channel": "albedo", "cols": 4, "rows": 8, "ramp": ["#1a2836", "#5c86a8"] })).unwrap();

        let ap_r = engine::execute(&mut st, &json!({
            "cmd": "tex_apply", "name": "shingles", "part": "roof", "uv_mode": "slope", "tile_size": 1.2, "normal_scale": 1.4
        })).unwrap();
        assert_eq!(ap_r.json["ok"], json!(true));
        let ap_w = engine::execute(&mut st, &json!({
            "cmd": "tex_apply", "name": "shingles", "part": "wall", "uv_mode": "world_box", "tile_size": 1.0
        })).unwrap();
        assert_eq!(ap_w.json["ok"], json!(true));
        assert!(engine::execute(&mut st, &json!({ "cmd": "uv_transform", "part": "roof", "uv_offset": [0.1, 0.05] })).unwrap().json["ok"] == json!(true));

        // Verify vertex color reset to white, textures bound, UV mode & shaded normal-mapped render & UV wireframe guide
        assert_eq!(st.scene.parts["roof"].mesh.colors[0], [1.0, 1.0, 1.0]);
        assert!(st.scene.parts["roof"].material.normal_tex.is_some());
        assert!(engine::execute(&mut st, &json!({ "cmd": "inspect", "mode": "uv", "sheet": false, "width": 160, "height": 160 })).unwrap().png_bytes.is_some());
        assert!(engine::execute(&mut st, &json!({ "cmd": "inspect", "mode": "shaded", "sheet": false, "width": 160, "height": 160 })).unwrap().png_bytes.is_some());
        assert!(engine::execute(&mut st, &json!({ "cmd": "inspect", "mode": "toon", "sheet": false, "width": 160, "height": 160 })).unwrap().png_bytes.is_some());
        assert!(engine::execute(&mut st, &json!({ "cmd": "tex_uv_guide", "part": "roof", "size": 256 })).unwrap().png_bytes.is_some());

        // Export GLB and verify embedded PBR texture references exist
        let glb = st.projects_dir.join("house_tex.glb");
        engine::execute(&mut st, &json!({ "cmd": "export", "path": glb.to_string_lossy() })).unwrap();
        let bytes = std::fs::read(&glb).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("baseColorTexture"));
        assert!(text.contains("normalTexture"));
        assert!(text.contains("metallicRoughnessTexture"));
    }

    #[test]
    fn test_tex2d_python_script_and_atomic_rollback() {
        let mut st = test_state("tex_py");
        let ok_res = engine::execute(&mut st, &json!({
            "cmd": "script",
            "code": "import karv\nkarv.tex_new('py_tex', 64)\nval = karv.tex_fbm(0.25, 0.5, 4, 3, 1)['value']\nassert 0.0 <= val <= 1.0\nkarv.tex_expr('py_tex', 'albedo', 'mix(#224466, #aaccff, fbm(u, v, 4, 3, 1))')\nkarv.tex_bake('py_tex', normal_strength=2.0)\n"
        })).unwrap();
        assert_eq!(ok_res.json["ok"], json!(true));
        assert!(st.tex_canvases.contains_key("py_tex"));

        // Failing script must roll back any newly created texture canvas cleanly!
        let err_res = engine::execute(&mut st, &json!({
            "cmd": "script",
            "code": "import karv\nkarv.tex_new('temp_bad', 64)\nraise RuntimeError('boom')\n"
        }));
        assert!(err_res.is_err());
        assert!(!st.tex_canvases.contains_key("temp_bad"), "tex_canvases must roll back on script error");
    }

    #[test]
    fn test_tex2d_audit_p0_p1_security_and_math_regressions() {
        let mut st = test_state("tex_audit");
        st.strict_sandbox = true;
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "t", "size": 64, "tile": true, "bg": "#000000" })).unwrap();

        // P0 #1: Path traversal via prefix must be rejected strictly!
        assert!(engine::execute(&mut st, &json!({ "cmd": "tex_export", "name": "t", "prefix": "../escape" })).is_err());
        assert!(engine::execute(&mut st, &json!({ "cmd": "tex_export", "name": "t", "prefix": "sub/escape" })).is_err());

        // P0 #2: Wrapped gradient across x=0 seam must be 100% symmetric (no double shader transform!)
        engine::execute(&mut st, &json!({
            "cmd": "tex_poly", "name": "t",
            "points": [[-16.0, 16.0], [16.0, 16.0], [16.0, 48.0], [-16.0, 48.0]],
            "grad": ["#ff2020", "#2020ff", "h"], "height": 0.8
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_bake", "name": "t" })).unwrap();
        let alb = &st.tex_canvases["t"].baked_albedo;
        let left_px = ((32 * 64 + 0) * 4) as usize;
        let right_px = ((32 * 64 + 63) * 4) as usize;
        assert!((alb[left_px] as i32 - alb[right_px] as i32).abs() <= 12, "wrapped gradient must match across seam!");

        // P0 #4: Export non-flat albedo + normal from polygon before expr overwrites height!
        let exp = engine::execute(&mut st, &json!({ "cmd": "tex_export", "name": "t", "prefix": "rt", "maps": ["albedo", "normal"] })).unwrap();
        let p_alb = exp.json["files"][0].as_str().unwrap();
        let p_nrm = exp.json["files"][1].as_str().unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_load", "name": "order_an", "path": p_alb, "channel": "albedo" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_load", "name": "order_an", "path": p_nrm, "channel": "normal" })).unwrap();
        std::sync::Arc::make_mut(st.tex_canvases.get_mut("order_an").unwrap()).ensure_baked();
        assert!(st.tex_canvases["order_an"].baked_albedo.iter().any(|&b| b > 100), "albedo must not be wiped after loading normal!");
        assert!(st.tex_canvases["order_an"].baked_normal.iter().step_by(4).any(|&r| (r as i32 - 128).abs() > 20), "loaded normal must be preserved!");

        engine::execute(&mut st, &json!({ "cmd": "tex_load", "name": "order_na", "path": p_nrm, "channel": "normal" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_load", "name": "order_na", "path": p_alb, "channel": "albedo" })).unwrap();
        std::sync::Arc::make_mut(st.tex_canvases.get_mut("order_na").unwrap()).ensure_baked();
        assert!(st.tex_canvases["order_na"].baked_albedo.iter().any(|&b| b > 100), "albedo must be baked after loading normal first!");
        assert!(st.tex_canvases["order_na"].baked_normal.iter().step_by(4).any(|&r| (r as i32 - 128).abs() > 20), "loaded normal must not be overwritten by flat height!");

        // P0 #3 & P1 #7: tex_expr reversed clamp, NaN/Inf, -2^2 precedence, and recursion limit must never panic!
        engine::execute(&mut st, &json!({ "cmd": "tex_expr", "name": "t", "channel": "height", "expr": "clamp(u, 0.8, 0.2) + pow(-1, 0.5) + (0.0/0.0)" })).unwrap();
        assert!(st.tex_canvases["t"].base.height.iter().all(|v| v.is_finite()));
        engine::execute(&mut st, &json!({ "cmd": "tex_expr", "name": "t", "channel": "height", "expr": "(-2^2 == -4) ? 0.75 : 0.1" })).unwrap();
        assert!((st.tex_canvases["t"].base.height[0] - 0.75).abs() < 1e-4, "-2^2 must evaluate to -4!");
        let deep = format!("{}1{}", "(".repeat(90), ")".repeat(90));
        assert!(engine::execute(&mut st, &json!({ "cmd": "tex_expr", "name": "t", "channel": "height", "expr": deep })).is_err());
        assert!(engine::execute(&mut st, &json!({ "cmd": "tex_scatter", "name": "t", "kind": "circle", "colors": [] })).is_err());

        // P1 #8 & #12: tex_apply with render=true + mode="shaded" must NOT collide with uv_mode; typos rejected; batch rollback & Python tex_arc/tex_voronoi!
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "wall", "shape": "box", "size": [1.0, 1.0, 1.0] })).unwrap();
        let ap = engine::execute(&mut st, &json!({ "cmd": "tex_apply", "name": "t", "part": "wall", "render": true, "mode": "shaded", "sheet": false, "width": 128, "height": 128 })).unwrap();
        assert!(ap.png_bytes.is_some());
        assert!(engine::execute(&mut st, &json!({ "cmd": "tex_bake", "name": "t", "nrm_strength": 2.0 })).is_err(), "parameter typo must be caught!");
        let b_err = engine::execute(&mut st, &json!({
            "cmd": "batch", "atomic": true,
            "commands": [
                { "cmd": "tex_new", "name": "leaked_tex", "size": 32 },
                { "cmd": "tex_delete" }
            ]
        }));
        assert!(b_err.is_err());
        assert!(!st.tex_canvases.contains_key("leaked_tex"), "atomic batch failure must roll back tex_canvases!");

        let py_ok = engine::execute(&mut st, &json!({
            "cmd": "script",
            "code": "import karv\nkarv.tex_new('py2', 64)\nkarv.tex_arc('py2', 32, 32, 16, 0, 180, color='#ffaa00')\nv = karv.tex_voronoi(0.3, 0.4, 6.0, 0.5, 9)\nassert 0.0 <= v['dist'] <= 1.5\n"
        })).unwrap();
        assert_eq!(py_ok.json["ok"], json!(true));
    }

    #[test]
    fn test_foliage_card_and_parametric_tube_loft_uvs() {
        let mut st = test_state("foliage_card_uv");
        // 1) Curved foliage card (axes: z, y, -y) -> smooth, double_sided, exact [0..1]^2 UVs
        engine::execute(&mut st, &json!({
            "cmd": "card", "name": "frond", "width": 0.4, "length": 0.8,
            "segs_u": 4, "segs_v": 6, "bend_deg": 40.0, "arch": 0.12, "cup": 0.08, "axis": "z"
        })).unwrap();
        let frond = &st.scene.parts["frond"];
        assert!(frond.material.double_sided, "card must default to double_sided=true");
        assert!(!frond.mesh.flat_shading, "card must default to smooth shading");
        assert_eq!(frond.mesh.positions.len(), 5 * 7);
        assert_eq!(frond.mesh.uvs.len(), frond.mesh.positions.len());
        assert!(!frond.mesh.uv_periodic_u && !frond.mesh.uv_periodic_v);
        // Base center vertex near origin, tip drooped downward in Y and extended forward in +Z
        let tip_y = frond.mesh.positions[6 * 5 + 2].y;
        let base_y = frond.mesh.positions[2].y;
        assert!(tip_y < base_y - 0.05, "bend_deg=40 must droop tip downward (base_y={base_y}, tip_y={tip_y})");
        assert!((frond.mesh.uvs[0][1] - 1.0).abs() < 1e-4, "axis=z card base must have v=1.0");
        assert!(frond.mesh.uvs[6 * 5][1].abs() < 1e-4, "axis=z card tip must have v=0.0");

        engine::execute(&mut st, &json!({
            "cmd": "card", "name": "moss", "width": 0.3, "length": 0.9, "axis": "-y", "bend_deg": 10.0
        })).unwrap();
        let moss = &st.scene.parts["moss"];
        assert!(moss.mesh.bbox().min.y < -0.7, "axis=-y card must hang downward");
        assert!(moss.mesh.uvs[0][1].abs() < 1e-4, "axis=-y top anchor must have v=0.0");

        // 2) Tube & loft: watertight topology BEFORE tex_apply, zero-smear seam-split UVs AFTER tex_apply & GLB export!
        engine::execute(&mut st, &json!({
            "cmd": "tube", "name": "trunk",
            "points": [[0.0, 0.0, 0.0, 0.25], [-0.2, 1.0, 0.0, 0.20], [-0.6, 2.2, 0.1, 0.14]],
            "sides": 10, "samples": 12
        })).unwrap();
        let diag = engine::execute(&mut st, &json!({ "cmd": "mesh_diagnose", "part": "trunk" })).unwrap();
        assert_eq!(diag.json["boundary_edges"], json!(0), "watertight tube must have 0 open boundary edges before UV seam split");
        assert!(st.scene.parts["trunk"].mesh.uv_periodic_u);

        // Subdivide watertight tube before tex_apply -> must preserve periodic UVs smoothly
        engine::execute(&mut st, &json!({ "cmd": "subdivide", "part": "trunk", "levels": 1, "smooth": true })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "bark", "size": 64, "bg": "#5a4228" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_apply", "name": "bark", "part": "trunk" })).unwrap();
        let tm = &st.scene.parts["trunk"].mesh;
        assert!(!tm.uv_periodic_u, "tex_apply must resolve periodic UV seam");
        for &[ia, ib, ic] in &tm.indices {
            let u0 = tm.uvs[ia as usize][0];
            let u1 = tm.uvs[ib as usize][0];
            let u2 = tm.uvs[ic as usize][0];
            let span = u0.max(u1).max(u2) - u0.min(u1).min(u2);
            assert!(span <= 0.55, "seam-split tube triangle must never wrap backward across U (span={span})");
        }

        // Loft UV check
        engine::execute(&mut st, &json!({
            "cmd": "loft", "name": "vase",
            "rings": [[0.0, 0.2, 0.2], [0.5, 0.3, 0.3], [1.0, 0.15, 0.15]], "sides": 12
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_apply", "name": "bark", "part": "vase", "uv_scale": [2.0, 1.0] })).unwrap();
        let vm = &st.scene.parts["vase"].mesh;
        assert_eq!(vm.uvs.len(), vm.positions.len());
        let max_u = vm.uvs.iter().map(|uv| uv[0]).fold(0.0f32, f32::max);
        assert!(max_u > 1.8, "tex_apply uv_scale=[2,1] must scale parametric UVs (max_u={max_u})");
    }

    #[test]
    fn test_scatter_on_merge_tint_pitch_roll_y_range_and_outward_z() {
        let mut st = test_state("scatter_foliage");
        // Leaning trunk + leaf card template
        engine::execute(&mut st, &json!({
            "cmd": "tube", "name": "trunk",
            "points": [[0.0, 0.0, 0.0, 0.35], [-0.3, 1.5, 0.0, 0.28], [-0.8, 3.0, 0.0, 0.20]],
            "sides": 12, "samples": 16
        })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "card", "name": "leaf_tmpl", "width": 0.25, "length": 0.45,
            "bend_deg": 30.0, "arch": 0.1, "cup": 0.06, "axis": "z"
        })).unwrap();
        // Scatter 620 instances (> 500 cap!) merged into ONE single Part, restricted to y_range [0.5, 2.2]
        let sc = engine::execute(&mut st, &json!({
            "cmd": "scatter_on", "part": "leaf_tmpl", "target": "trunk", "prefix": "trunk_leaves",
            "count": 620, "merge": true, "min_dist": 0.02,
            "up_axis": "z", "align_normal": true, "up_blend": 0.25,
            "normal_min_y": -0.35, "normal_max_y": 0.85, "y_range": [0.5, 2.2],
            "yaw_jitter_deg": 40.0, "pitch_range": [-12.0, 22.0], "roll_range": [-25.0, 25.0],
            "tint_colors": ["#2e6b1e", "#5b8f29", "#94a82a"], "color_jitter": 0.08, "seed": 42
        })).unwrap();
        assert_eq!(sc.json["merged"], json!(true));
        let created = sc.json["created"].as_u64().unwrap();
        assert!(created > 500, "merge=true must allow > 500 scattered instances (got {created})");
        assert_eq!(sc.json["parts"], json!(["trunk_leaves"]));

        let merged = &st.scene.parts["trunk_leaves"];
        assert!(merged.material.double_sided);
        assert_eq!(merged.mesh.uvs.len(), merged.mesh.positions.len());
        // Verify color variation across instances
        let min_r = merged.mesh.colors.iter().map(|c| c[0]).fold(1.0f32, f32::min);
        let max_r = merged.mesh.colors.iter().map(|c| c[0]).fold(0.0f32, f32::max);
        assert!(max_r - min_r > 0.25, "tint_colors must create distinct per-instance vertex colors (min_r={min_r}, max_r={max_r})");
        // Verify bounding box stays near y_range [0.5, 2.2] (accounting for leaf length 0.45)
        let bb = merged.mesh.bbox();
        assert!(bb.min.y > -0.15 && bb.max.y < 2.85, "y_range=[0.5,2.2] must constrain scattered leaves (bb.y={:.2}..{:.2})", bb.min.y, bb.max.y);
    }

    #[test]
    fn test_pathtrace_and_studio_backlit_foliage_transmission() {
        let mut st = test_state("backlit_foliage");
        // Vertical upright leaf card facing camera (+Z), with strong sun strictly BEHIND it (-Z)!
        engine::execute(&mut st, &json!({
            "cmd": "card", "name": "leaf", "width": 1.2, "length": 1.2,
            "segs_u": 2, "segs_v": 2, "bend_deg": 0.0, "arch": 0.0, "cup": 0.0,
            "pivot": "center", "axis": "y", "color": "#3d8c22"
        })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "light_add", "name": "back_sun", "kind": "sun",
            "pos": [0.0, 0.3, -5.0], "target": [0.0, 0.0, 0.0],
            "color": "#fff4d6", "intensity": 18.0, "size": 1.5
        })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "set_environment", "env_top": "#080c12", "env_bot": "#06080c", "env_strength": 0.15, "floor_enabled": false
        })).unwrap();

        let center_green = |png_bytes: &[u8]| -> f32 {
            let dec = png::Decoder::new(std::io::Cursor::new(png_bytes));
            let mut reader = dec.read_info().unwrap();
            let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
            let info = reader.next_frame(&mut buf).unwrap();
            let (w, h) = (info.width as usize, info.height as usize);
            let stride = match info.color_type { png::ColorType::Rgba => 4, _ => 3 };
            let mut sum_g = 0.0f32;
            let mut cnt = 0usize;
            for y in (h * 3 / 8)..(h * 5 / 8) {
                for x in (w * 3 / 8)..(w * 5 / 8) {
                    let o = (y * w + x) * stride;
                    sum_g += buf[o + 1] as f32;
                    cnt += 1;
                }
            }
            sum_g / cnt.max(1) as f32
        };

        // Opaque (subsurface=0)
        engine::execute(&mut st, &json!({ "cmd": "set_material", "part": "leaf", "double_sided": true, "roughness": 0.55, "subsurface": 0.0 })).unwrap();
        let pt_opaque = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "pathtrace", "sheet": false, "view": "front",
            "samples": 8, "bounces": 2, "denoise": false, "width": 96, "height": 96
        })).unwrap().png_bytes.unwrap();
        let g_opaque = center_green(&pt_opaque);

        // Backlit foliage (subsurface=0.65)
        engine::execute(&mut st, &json!({ "cmd": "set_material", "part": "leaf", "double_sided": true, "roughness": 0.55, "subsurface": 0.65 })).unwrap();
        let pt_trans = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "pathtrace", "sheet": false, "view": "front",
            "samples": 8, "bounces": 2, "denoise": false, "width": 96, "height": 96
        })).unwrap().png_bytes.unwrap();
        let g_trans = center_green(&pt_trans);
        assert!(g_trans > g_opaque + 25.0, "pathtrace backlit foliage must transmit strong sunlit green (opaque={g_opaque:.1}, trans={g_trans:.1})");

        // Studio mode backlit check (key_dir is (+0.54, +0.78, +0.42), so view from back yaw=180 sees backlit leaf!)
        let st_trans = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "studio", "lighting": "daylight", "sheet": false,
            "yaw": 180.0, "pitch": 5.0, "ao_rays": 4, "width": 96, "height": 96
        })).unwrap().png_bytes.unwrap();
        let g_studio_trans = center_green(&st_trans);
        engine::execute(&mut st, &json!({ "cmd": "set_material", "part": "leaf", "double_sided": true, "roughness": 0.55, "subsurface": 0.0 })).unwrap();
        let st_opaque = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "studio", "lighting": "daylight", "sheet": false,
            "yaw": 180.0, "pitch": 5.0, "ao_rays": 4, "width": 96, "height": 96
        })).unwrap().png_bytes.unwrap();
        let g_studio_opaque = center_green(&st_opaque);
        assert!(g_studio_trans > g_studio_opaque + 10.0, "studio backlit foliage must brighten backlit leaf (opaque={g_studio_opaque:.1}, trans={g_studio_trans:.1})");
    }

    #[test]
    fn test_tex2d_alpha_bleed_and_multithread_bake() {
        let mut st = test_state("tex_bleed_mt");
        // 1) Alpha-bleed cutout test at 256x256 (triggers multi-threading path too!)
        engine::execute(&mut st, &json!({
            "cmd": "tex_new", "name": "leaf_cut", "size": 256, "tile": false,
            "bg": "#000000", "alpha": 0.0, "bg_height": 0.0, "rough": 0.55
        })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "tex_circle", "name": "leaf_cut", "cx": 128, "cy": 128, "r": 70,
            "color": "#44aa22", "height": 0.72, "rough": 0.48
        })).unwrap();

        // Bake WITHOUT alpha_bleed -> cliff normal at border, black RGB outside
        engine::execute(&mut st, &json!({ "cmd": "tex_bake", "name": "leaf_cut", "normal_strength": 3.0, "alpha_bleed": 0 })).unwrap();
        let c0 = &st.tex_canvases["leaf_cut"];
        // Pixel just outside right edge of circle (x=201, y=128) is transparent (alpha=0)
        let out_o = (128 * 256 + 201) * 4;
        assert_eq!(c0.baked_albedo[out_o + 3], 0);
        assert_eq!(c0.baked_albedo[out_o + 1], 0, "without alpha_bleed, transparent border RGB is black");
        // Edge pixel just inside circle (x=197, y=128) has steep cliff normal X gradient
        let in_idx = 128 * 256 + 197;
        let cliff_nx_no_bleed = c0.baked_normal_xyz[in_idx][0].abs();

        // Bake WITH alpha_bleed=8 -> RGB dilated into alpha=0 pixels AND height cliff eliminated!
        engine::execute(&mut st, &json!({ "cmd": "tex_bake", "name": "leaf_cut", "normal_strength": 3.0, "alpha_bleed": 8 })).unwrap();
        let c1 = &st.tex_canvases["leaf_cut"];
        assert_eq!(c1.baked_albedo[out_o + 3], 0, "alpha_bleed must preserve original alpha=0");
        assert!(c1.baked_albedo[out_o + 1] > 140, "alpha_bleed must dilate green RGB into border alpha=0 pixels (got G={})", c1.baked_albedo[out_o + 1]);
        let cliff_nx_bleed = c1.baked_normal_xyz[in_idx][0].abs();
        assert!(cliff_nx_bleed < cliff_nx_no_bleed * 0.25, "alpha_bleed must eliminate false Scharr cliff normal on cutout edge (no_bleed={cliff_nx_no_bleed:.3}, bleed={cliff_nx_bleed:.3})");

        // 2) Multi-threaded tex_noise + tex_expr + tex_inspect at 256x256
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "mt_bark", "size": 256, "tile": true })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "tex_noise", "name": "mt_bark", "kind": "ridged", "channel": "height", "freq": 6.0, "octaves": 4
        })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "tex_expr", "name": "mt_bark", "channel": "albedo",
            "expr": "mix(#3a2818, #7d6144, clamp(height * 1.2, 0, 1))"
        })).unwrap();
        let insp = engine::execute(&mut st, &json!({ "cmd": "tex_inspect", "name": "mt_bark", "view": "sheet", "size": 256 })).unwrap();
        assert!(insp.png_bytes.is_some());
        assert!(insp.json["seam_error_albedo"].as_f64().unwrap() < 0.05);
    }

    #[test]
    fn test_foliage_audit_p0_p1_regressions() {
        let mut st = test_state("foliage_audit");
        // P0 #1: export_obj must unwrap periodic tube UVs while keeping manifold `v` indices
        engine::execute(&mut st, &json!({
            "cmd": "tube", "name": "branch",
            "points": [[0.0, 2.0, 0.0, 0.1], [-1.0, 2.0, 0.0, 0.08]], "sides": 8, "samples": 4
        })).unwrap();
        let obj_path = st.projects_dir.join("branch_uv.obj");
        engine::execute(&mut st, &json!({ "cmd": "export", "path": obj_path.to_string_lossy() })).unwrap();
        let obj_txt = std::fs::read_to_string(&obj_path).unwrap();
        assert!(obj_txt.contains("vt 1.00000 "), "OBJ export must emit unwrapped seam vt u=1.0 for periodic tube");

        // P1 #4: card(..., height=...) alias must pass validate_command_args
        engine::execute(&mut st, &json!({
            "cmd": "card", "name": "hang_vine", "width": 0.3, "height": 0.8, "axis": "-y"
        })).unwrap();

        // P0 #3 + up_axis='-y': scatter_on(merge=true) without prefix must NOT overwrite template, and '-y' hangs downward!
        let sc = engine::execute(&mut st, &json!({
            "cmd": "scatter_on", "part": "hang_vine", "target": "branch",
            "count": 8, "merge": true, "up_axis": "-y", "align_normal": false, "normal_min_y": -1.0, "normal_max_y": 1.0
        })).unwrap();
        assert_eq!(sc.json["parts"], json!(["hang_vine_scattered"]));
        assert!(st.scene.parts.contains_key("hang_vine"), "template must not be overwritten when prefix omitted on merge=true");
        let hbb = st.scene.parts["hang_vine_scattered"].mesh.bbox();
        assert!(hbb.min.y < 1.35 && hbb.max.y <= 2.15, "up_axis='-y' must hang downward below branch y=2.0 (got {:.2}..{:.2})", hbb.min.y, hbb.max.y);

        // P1 #7: pure black leaf must NEVER emit phantom green backlit light in pathtrace
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "blk_test" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "card", "name": "black_leaf", "width": 1.2, "length": 1.2,
            "bend_deg": 0.0, "arch": 0.0, "cup": 0.0, "pivot": "center", "axis": "y", "color": "#000000"
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "set_material", "part": "black_leaf", "double_sided": true, "subsurface": 0.8, "roughness": 0.9 })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "light_add", "name": "sun", "kind": "sun",
            "pos": [0.0, 0.0, -5.0], "target": [0.0, 0.0, 0.0], "color": "#ffffff", "intensity": 20.0
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "set_environment", "env_top": "#000000", "env_bot": "#000000", "env_strength": 0.0, "floor_enabled": false })).unwrap();
        let png = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "pathtrace", "sheet": false, "view": "front",
            "samples": 8, "bounces": 2, "denoise": false, "width": 64, "height": 64
        })).unwrap().png_bytes.unwrap();
        let dec = png::Decoder::new(std::io::Cursor::new(&png));
        let mut reader = dec.read_info().unwrap();
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        let stride = match info.color_type { png::ColorType::Rgba => 4, _ => 3 };
        let center_o = (32 * info.width as usize + 32) * stride;
        assert!(buf[center_o + 1] <= 3, "pure black foliage must not emit green light (got G={})", buf[center_o + 1]);
    }

    #[test]
    fn test_preserve_alpha_roughness_scale_and_region_render() {
        let mut st = test_state("ux_3fixes");

        // 1) tex_expr & tex_noise auto preserve_alpha on cutout canvas
        engine::execute(&mut st, &json!({
            "cmd": "tex_new", "name": "cut", "size": 64, "tile": false,
            "bg": "#000000", "alpha": 0.0, "rough": 0.52
        })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "tex_circle", "name": "cut", "cx": 32, "cy": 32, "r": 18,
            "color": "#225522", "height": 0.7, "rough": 0.48
        })).unwrap();

        let e_auto = engine::execute(&mut st, &json!({
            "cmd": "tex_expr", "name": "cut", "channel": "albedo",
            "expr": "mix(#113311, #99ee22, u)"
        })).unwrap();
        assert_eq!(e_auto.json["preserve_alpha"], json!(true));
        {
            let d = st.tex_canvases["cut"].base.albedo.data();
            let corner_a = d[(2 * 64 + 2) * 4 + 3];
            let center_o = (32 * 64 + 32) * 4;
            assert_eq!(corner_a, 0, "auto preserve_alpha must keep transparent cutout background untouched");
            assert_eq!(d[center_o + 3], 255, "opaque leaf interior must remain alpha=255");
            assert!(d[center_o + 1] > 120, "opaque interior must receive new tex_expr color (got G={})", d[center_o + 1]);
        }

        let n_auto = engine::execute(&mut st, &json!({
            "cmd": "tex_noise", "name": "cut", "kind": "fbm", "channel": "albedo",
            "freq": 6.0, "ramp": ["#1a4414", "#66aa22"], "alpha": 0.4
        })).unwrap();
        assert_eq!(n_auto.json["preserve_alpha"], json!(true));
        assert_eq!(st.tex_canvases["cut"].base.albedo.data()[(2 * 64 + 2) * 4 + 3], 0);

        // Expression using rgba(...) must auto-disable preserve_alpha so caller can write alpha freely!
        let e_rgba = engine::execute(&mut st, &json!({
            "cmd": "tex_expr", "name": "cut", "channel": "albedo",
            "expr": "rgba(0.9, 0.2, 0.1, sd_circle(u, v, 0.5, 0.5, 0.42) < 0 ? 1.0 : 0.0)"
        })).unwrap();
        assert_eq!(e_rgba.json["preserve_alpha"], json!(false));
        assert_eq!(st.tex_canvases["cut"].base.albedo.data()[(2 * 64 + 2) * 4 + 3], 0);
        assert_eq!(st.tex_canvases["cut"].base.albedo.data()[(32 * 64 + 54) * 4 + 3], 255);

        // Explicit preserve_alpha=false overrides auto-preservation and fills transparent pixels
        let e_force = engine::execute(&mut st, &json!({
            "cmd": "tex_expr", "name": "cut", "channel": "albedo",
            "expr": "rgb(1.0, 0.0, 0.0)", "preserve_alpha": false
        })).unwrap();
        assert_eq!(e_force.json["preserve_alpha"], json!(false));
        assert_eq!(st.tex_canvases["cut"].base.albedo.data()[(2 * 64 + 2) * 4 + 3], 255);

        // 2) tex_apply roughness multiplier warning + set_material preset preserving ORM multipliers
        engine::execute(&mut st, &json!({ "cmd": "card", "name": "leaf", "width": 0.8, "length": 0.8, "pivot": "center", "axis": "y" })).unwrap();
        let ap_ok = engine::execute(&mut st, &json!({ "cmd": "tex_apply", "name": "cut", "part": "leaf" })).unwrap();
        assert_eq!(ap_ok.json["roughness_scale"], json!(1.0));
        assert!(ap_ok.json.get("warnings").is_none());
        assert!((st.scene.parts["leaf"].material.roughness - 1.0).abs() < 1e-4);

        // Calling set_material(preset="foliage") AFTER tex_apply must NOT clobber roughness=1.0 or metallic=1.0!
        let sm_preset = engine::execute(&mut st, &json!({
            "cmd": "set_material", "part": "leaf", "preset": "foliage", "subsurface": 0.55
        })).unwrap();
        assert!((st.scene.parts["leaf"].material.roughness - 1.0).abs() < 1e-4, "preset must preserve ORM roughness=1.0 multiplier");
        assert!((st.scene.parts["leaf"].material.metallic - 1.0).abs() < 1e-4, "preset must preserve ORM metallic=1.0 multiplier");
        assert!((st.scene.parts["leaf"].material.subsurface - 0.55).abs() < 1e-4);
        assert!(sm_preset.json["warnings"].as_array().unwrap().is_empty());

        // Passing roughness=0.45 on tex_apply or set_material with ORM attached must emit a clear warning!
        let ap_warn = engine::execute(&mut st, &json!({ "cmd": "tex_apply", "name": "cut", "part": "leaf", "roughness": 0.45 })).unwrap();
        assert!(ap_warn.json["warnings"].as_array().unwrap()[0].as_str().unwrap().contains("multiplies"));
        let sm_warn = engine::execute(&mut st, &json!({ "cmd": "set_material", "part": "leaf", "roughness": 0.45 })).unwrap();
        assert!(sm_warn.json["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap().contains("multiplies")));
        // Explicit roughness_scale opts in cleanly without warning
        let ap_scale = engine::execute(&mut st, &json!({ "cmd": "tex_apply", "name": "cut", "part": "leaf", "roughness_scale": 0.85 })).unwrap();
        assert!(ap_scale.json.get("warnings").is_none());
        assert!((st.scene.parts["leaf"].material.roughness - 0.85).abs() < 1e-4);

        // 3) Fast surgical region / crop rendering in pathtrace, studio, and shaded
        let decode_png = |bytes: &[u8]| -> (u32, u32, Vec<u8>) {
            let dec = png::Decoder::new(std::io::Cursor::new(bytes));
            let mut reader = dec.read_info().unwrap();
            let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
            let info = reader.next_frame(&mut buf).unwrap();
            let stride = match info.color_type { png::ColorType::Rgba => 4, _ => 3 };
            buf.truncate((info.width * info.height) as usize * stride);
            (info.width, info.height, buf)
        };

        // PathTrace bit-exact pixel parity (denoise=false, labels=false; width>=200 avoids min-dim clamp)
        let pt_full = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "pathtrace", "sheet": false, "view": "front",
            "samples": 4, "bounces": 2, "denoise": false, "labels": false, "width": 256, "height": 256
        })).unwrap();
        let pt_reg = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "pathtrace", "sheet": false, "view": "front",
            "samples": 4, "bounces": 2, "denoise": false, "labels": false, "width": 256, "height": 256,
            "region": [0.25, 0.25, 0.75, 0.75]
        })).unwrap();
        assert_eq!(pt_reg.json["render_meta"]["width"], json!(128));
        assert_eq!(pt_reg.json["render_meta"]["height"], json!(128));
        assert_eq!(pt_reg.json["render_meta"]["full_width"], json!(256));
        assert_eq!(pt_reg.json["render_meta"]["region"], json!([0.25, 0.25, 0.75, 0.75]));
        let (fw, fh, fbuf) = decode_png(pt_full.png_bytes.as_ref().unwrap());
        let (rw, rh, rbuf) = decode_png(pt_reg.png_bytes.as_ref().unwrap());
        assert_eq!((fw, fh), (256, 256));
        assert_eq!((rw, rh), (128, 128));
        let stride = fbuf.len() / (fw * fh) as usize;
        for y in 0..128usize {
            let full_row = ((y + 64) * 256 + 64) * stride;
            let reg_row = y * 128 * stride;
            assert_eq!(&fbuf[full_row..full_row + 128 * stride], &rbuf[reg_row..reg_row + 128 * stride],
                "pathtrace region row {y} must match full-frame crop bit-for-bit");
        }

        // Studio bit-exact pixel parity using pixel coordinates!
        let st_full = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "studio", "sheet": false, "view": "front",
            "ao_rays": 4, "labels": false, "width": 256, "height": 256
        })).unwrap();
        let st_reg = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "studio", "sheet": false, "view": "front",
            "ao_rays": 4, "labels": false, "width": 256, "height": 256,
            "crop": [64, 64, 192, 192]
        })).unwrap();
        let (_, _, sfbuf) = decode_png(st_full.png_bytes.as_ref().unwrap());
        let (srw, srh, srbuf) = decode_png(st_reg.png_bytes.as_ref().unwrap());
        assert_eq!((srw, srh), (128, 128));
        let sstride = sfbuf.len() / (256 * 256);
        for y in 0..128usize {
            let full_row = ((y + 64) * 256 + 64) * sstride;
            let reg_row = y * 128 * sstride;
            assert_eq!(&sfbuf[full_row..full_row + 128 * sstride], &srbuf[reg_row..reg_row + 128 * sstride],
                "studio region row {y} must match full-frame crop bit-for-bit");
        }

        // Shaded rasterizer crop + edge-clamping + invalid empty region error
        let sh_reg = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "shaded", "view": "front", "width": 256, "height": 256,
            "region": [0.5, 0.25, 1.0, 0.75]
        })).unwrap();
        let (shw, shh, _) = decode_png(sh_reg.png_bytes.as_ref().unwrap());
        assert_eq!((shw, shh), (128, 128));

        let edge_reg = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "shaded", "view": "front", "width": 256, "height": 256,
            "region": [0.99, 0.99, 1.0, 1.0]
        })).unwrap();
        let (ew, eh, _) = decode_png(edge_reg.png_bytes.as_ref().unwrap());
        assert!(ew >= 16 && eh >= 16);

        assert!(engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "pathtrace", "region": [0.5, 0.5, 0.5, 0.8]
        })).is_err());
    }

    #[test]
    fn test_gamedev_transparent_icons_weight_transfer_mesh_bake_and_lods() {
        let mut st = test_state("gamedev_suite");

        let decode_rgba = |bytes: &[u8]| -> (u32, u32, Vec<u8>) {
            let dec = png::Decoder::new(std::io::Cursor::new(bytes));
            let mut reader = dec.read_info().unwrap();
            let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
            let info = reader.next_frame(&mut buf).unwrap();
            assert_eq!(info.color_type, png::ColorType::Rgba, "expected RGBA PNG");
            buf.truncate((info.width * info.height * 4) as usize);
            (info.width, info.height, buf)
        };

        // 1) Transparent-background PNG icons + optional silhouette outline across pathtrace, studio & shaded!
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "gem_icon", "shape": "sphere", "size": [0.8, 0.8, 0.8], "color": "#e8a832"
        })).unwrap();
        for mode in ["pathtrace", "studio", "shaded"] {
            let r = engine::execute(&mut st, &json!({
                "cmd": "inspect", "mode": mode, "view": "front",
                "transparent_bg": true, "width": 200, "height": 200, "samples": 4, "ao_rays": 4, "ssaa": true
            })).unwrap();
            let (w, h, rgba) = decode_rgba(r.png_bytes.as_ref().unwrap());
            assert_eq!((w, h), (200, 200));
            let corner_a = rgba[(2 * 200 + 2) * 4 + 3];
            let center_a = rgba[(100 * 200 + 100) * 4 + 3];
            assert_eq!(corner_a, 0, "{mode} transparent_bg corner must have alpha=0");
            assert_eq!(center_a, 255, "{mode} transparent_bg center must have alpha=255");
        }
        let r_out = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "shaded", "view": "front",
            "transparent_bg": true, "outline_px": 3, "outline_color": "#ff2020",
            "width": 200, "height": 200
        })).unwrap();
        let (_, _, out_rgba) = decode_rgba(r_out.png_bytes.as_ref().unwrap());
        assert_eq!(out_rgba[(2 * 200 + 2) * 4 + 3], 0, "far corner must stay transparent with outline_px");
        let red_outline_px = out_rgba.chunks_exact(4).filter(|px| px[3] > 180 && px[0] > 200 && px[1] < 80 && px[2] < 80).count();
        assert!(red_outline_px > 50, "outline_px=3 must paint crisp red outline pixels around silhouette (got {red_outline_px})");

        // 2) Modular equipment rig_transfer_weights (seam-safe smooth weights + rigid source support!)
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "modular_rig" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "torso", "shape": "cylinder",
            "r_bot": 0.20, "r_top": 0.22, "height": 0.70, "sides": 16, "rings": 8, "pos": [0.0, 1.15, 0.0], "group": "body"
        })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "legs", "shape": "cylinder",
            "r_bot": 0.16, "r_top": 0.18, "height": 0.80, "sides": 12, "rings": 6, "pos": [0.0, 0.40, 0.0], "group": "body"
        })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "head", "shape": "sphere",
            "size": [0.28, 0.30, 0.28], "pos": [0.0, 1.68, 0.0], "group": "body"
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_template", "preset": "humanoid", "auto_fit": true })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_skin_part", "part": "torso", "mode": "smooth" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_bind_part", "part": "head", "bone": "head" })).unwrap();

        // Create modular chestplate + modular helmet (unwrapped with UV seam!) and transfer weights from body!
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "armor_chest", "shape": "cylinder",
            "r_bot": 0.22, "r_top": 0.24, "height": 0.62, "sides": 18, "rings": 6, "pos": [0.0, 1.15, 0.0], "group": "armor"
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "armor_chest", "mode": "cylindrical" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "helm", "shape": "sphere",
            "size": [0.32, 0.32, 0.32], "pos": [0.0, 1.68, 0.0], "group": "armor"
        })).unwrap();

        let tr_c = engine::execute(&mut st, &json!({
            "cmd": "rig_transfer_weights", "part": "armor_chest", "source": "torso", "k": 6, "smooth_iters": 2
        })).unwrap();
        assert_eq!(tr_c.json["ok"], json!(true));
        assert!(tr_c.json["transferred_verts"].as_u64().unwrap() > 50);
        let ac = &st.scene.parts["armor_chest"].mesh;
        assert_eq!(ac.skin_weights.len(), ac.positions.len());
        for w in &ac.skin_weights {
            let s: f32 = w.iter().sum();
            assert!((s - 1.0).abs() < 1e-3, "transferred skin weights must sum to 1.0 (got {s})");
        }
        // Transferring from a rigidly-bound part ("head") must also work!
        let tr_h = engine::execute(&mut st, &json!({
            "cmd": "rig_transfer_weights", "part": "helm", "source": "head"
        })).unwrap();
        assert_eq!(tr_h.json["ok"], json!(true));
        assert_eq!(tr_h.json["bones_used"], json!(["head"]));

        // 3) 3D Mesh Baking (tex_bake_mesh: raytraced AO + welded Curvature + Vertical Gradient -> smart material!)
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "bake_3d" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "chest", "shape": "box", "size": [1.0, 0.8, 0.6], "segs": 4, "pos": [0.0, 0.4, 0.0]
        })).unwrap();
        // Add a lid/collar resting on top of the chest to cast real cross-part 3D AO into the seam!
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "collar", "shape": "box", "size": [1.08, 0.14, 0.68], "pos": [0.0, 0.87, 0.0]
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "chest", "mode": "atlas" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "chest_mat", "size": 128, "tile": false, "bg": "#5a4228" })).unwrap();
        let bm = engine::execute(&mut st, &json!({
            "cmd": "tex_bake_mesh", "name": "chest_mat", "part": "chest", "ao_rays": 16, "padding": 6
        })).unwrap();
        assert_eq!(bm.json["ok"], json!(true));
        assert!(bm.json["covered_pct"].as_f64().unwrap() > 40.0);
        assert!(bm.json["uv_overlap_pct"].as_f64().unwrap() < 5.0, "atlas UV mode must be non-overlapping (got {}%)", bm.json["uv_overlap_pct"]);
        assert!(bm.json["ao_min"].as_f64().unwrap() < 0.25, "raytraced 3D AO must detect deeply occluded top under collar (ao_min={})", bm.json["ao_min"]);
        assert!(bm.json["ao_max"].as_f64().unwrap() > 0.90, "exposed chest faces must have high AO");
        assert!(bm.json["curv_max"].as_f64().unwrap() > 0.55, "box edges must have convex curvature > 0.55 (curv_max={})", bm.json["curv_max"]);

        // Smart material formula using ao + curv + grad_y + edge_wear filter!
        engine::execute(&mut st, &json!({
            "cmd": "tex_expr", "name": "chest_mat", "channel": "albedo",
            "expr": "mix(#261c14, #8c6a44, 0.25 + 0.75 * grad_y) * (0.45 + 0.55 * ao) + max(0, curv - 0.52) * 0.45"
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_filter", "name": "chest_mat", "filter": "edge_wear", "strength": 0.3 })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_apply", "name": "chest_mat", "part": "chest" })).unwrap();

        // 4) UV + skin-preserving QEM decimate, game_budget & multi-level make_lods with GLB texture downscaling!
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "hero_orb", "shape": "sphere", "size": [1.0, 1.0, 1.0], "segs": 24 })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "hero_orb", "mode": "spherical" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "orb_tex", "size": 256, "bg": "#336699" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_noise", "name": "orb_tex", "kind": "fbm", "channel": "albedo", "freq": 6, "ramp": ["#224466", "#88ccff"] })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_apply", "name": "orb_tex", "part": "hero_orb" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_template", "preset": "biped", "auto_fit": true })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_skin_part", "part": "hero_orb", "mode": "smooth" })).unwrap();

        let bud = engine::execute(&mut st, &json!({ "cmd": "game_budget" })).unwrap();
        assert_eq!(bud.json["ok"], json!(true));
        assert!(bud.json["total_tris"].as_u64().unwrap() > 400);
        assert!(bud.json["texture_count"].as_u64().unwrap() >= 3);
        assert!(bud.json["est_vram_rgba_mb"].as_f64().unwrap() > 0.0);

        let lod_dir = st.projects_dir.join("lods_out");
        let lods = engine::execute(&mut st, &json!({
            "cmd": "make_lods", "part": "hero_orb",
            "ratios": [1.0, 0.5, 0.2],
            "out_dir": lod_dir.to_string_lossy(),
            "prefix": "orb",
            "tex_max_sizes": [256, 128, 64],
            "keep_in_scene": true
        })).unwrap();
        assert_eq!(lods.json["ok"], json!(true));
        let arr = lods.json["lods"].as_array().unwrap();
        assert_eq!(arr.len(), 3);
        let t0 = arr[0]["tris"].as_u64().unwrap();
        let t1 = arr[1]["tris"].as_u64().unwrap();
        let t2 = arr[2]["tris"].as_u64().unwrap();
        assert!(t0 > t1 && t1 > t2, "LOD tris must strictly decrease ({t0} > {t1} > {t2})");
        let b0 = arr[0]["glb_bytes"].as_u64().unwrap();
        let b2 = arr[2]["glb_bytes"].as_u64().unwrap();
        assert!(b2 < b0, "LOD2 GLB with downscaled textures must be smaller than LOD0 ({b2} < {b0})");
        // Verify LOD1 mesh kept BOTH UVs and skinning intact!
        let l1 = &st.scene.parts["hero_orb_lod1"];
        assert_eq!(l1.mesh.uvs.len(), l1.mesh.positions.len(), "LOD1 must preserve UVs");
        assert_eq!(l1.mesh.skin_weights.len(), l1.mesh.positions.len(), "LOD1 must preserve skin weights");
        assert!(l1.material.albedo_tex.is_some(), "LOD1 must keep PBR texture bindings");

        // Verify direct decimate ALSO preserves UVs & textures WITHOUT squaring vertex colors (P0 #1)!
        let dec = engine::execute(&mut st, &json!({ "cmd": "decimate", "part": "hero_orb", "target_tris": 300 })).unwrap();
        assert_eq!(dec.json["uvs_preserved"], json!(true));
        assert!(st.scene.parts["hero_orb"].material.albedo_tex.is_some());
        assert_eq!(st.scene.parts["hero_orb"].mesh.uvs.len(), st.scene.parts["hero_orb"].mesh.positions.len());
        assert!(st.scene.parts["hero_orb"].mesh.colors.iter().all(|c| c[0] > 0.99 && c[1] > 0.99 && c[2] > 0.99),
            "decimate must NOT bake albedo_tex into vertex colors while keeping albedo_tex (no double-darkening!)");
    }

    #[test]
    fn test_gamedev_audit_p0_p1_regressions() {
        let mut st = test_state("gamedev_audit");

        // P0 #3: make_lods on UNTEXTURED rigged mesh with duplicate seam verts must preserve skin weights!
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "raw_limb", "shape": "cylinder",
            "r_bot": 0.15, "r_top": 0.15, "height": 1.2, "sides": 16, "rings": 8, "pos": [0.0, 0.6, 0.0]
        })).unwrap();
        // Force an un-welded duplicate position seam while leaving UVs empty (triggers weld_positions_for_topology!)
        {
            let m = &mut st.scene.parts.get_mut("raw_limb").unwrap().mesh;
            m.uvs.clear();
            let dup_i = m.positions.len() as u32;
            m.positions.push(m.positions[0]);
            m.normals.push(m.normals[0]);
            m.colors.push(m.colors[0]);
            if let Some(t) = m.indices.first_mut() {
                if t[0] == 0 { t[0] = dup_i; }
            }
        }
        engine::execute(&mut st, &json!({ "cmd": "rig_template", "preset": "biped", "auto_fit": true })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_skin_part", "part": "raw_limb", "mode": "smooth" })).unwrap();
        // Also lock raw_limb to verify P1 #9 (make_lods + game_budget work on locked hero parts!)
        engine::execute(&mut st, &json!({ "cmd": "lock_part", "part": "raw_limb", "locked": true })).unwrap();
        let bud = engine::execute(&mut st, &json!({ "cmd": "game_budget", "part": "raw_limb" })).unwrap();
        assert_eq!(bud.json["ok"], json!(true));
        let lods = engine::execute(&mut st, &json!({
            "cmd": "make_lods", "part": "raw_limb", "ratios": [0.5], "keep_in_scene": true
        })).unwrap();
        assert_eq!(lods.json["ok"], json!(true));
        let lod0_part = &st.scene.parts["raw_limb_lod0"];
        assert_eq!(lod0_part.name, "raw_limb_lod0", "staged LOD part must update part.name");
        assert!(!lod0_part.locked, "LOD copy must not inherit lock");
        assert_eq!(lod0_part.mesh.skin_weights.len(), lod0_part.mesh.positions.len(), "untextured rigged LOD must preserve skin weights!");

        // P0 #4 + P1 #10 & #11: mm-scale (1800-unit) rig_transfer_weights must NOT underflow to bone 0, and bad source_group must fail atomically!
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "mm_rig" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "big_body", "shape": "cylinder",
            "r_bot": 200.0, "r_top": 200.0, "height": 1800.0, "sides": 12, "rings": 6, "pos": [0.0, 900.0, 0.0], "group": "body"
        })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "big_armor", "shape": "cylinder",
            "r_bot": 240.0, "r_top": 240.0, "height": 600.0, "sides": 12, "rings": 4, "pos": [0.0, 1400.0, 0.0], "group": "gear"
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_add_bone", "name": "root", "head": [0.0, 0.0, 0.0], "tail": [0.0, 800.0, 0.0] })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_add_bone", "name": "chest", "parent": "root", "head": [0.0, 800.0, 0.0], "tail": [0.0, 1800.0, 0.0] })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_bind_part", "part": "big_body", "bone": "chest" })).unwrap();

        let rev_before = st.scene.revision;
        let undo_before = st.undo_stack.len();
        assert!(engine::execute(&mut st, &json!({
            "cmd": "rig_transfer_weights", "part": "big_armor", "source_group": "nonexistent_group"
        })).is_err(), "empty explicit source_group must fail cleanly");
        assert_eq!(st.scene.revision, rev_before, "failed rig_transfer_weights must not bump revision");
        assert_eq!(st.undo_stack.len(), undo_before, "failed rig_transfer_weights must not mutate undo_stack");

        let mm_ok = engine::execute(&mut st, &json!({
            "cmd": "rig_transfer_weights", "part": "big_armor", "source": "big_body"
        })).unwrap();
        assert_eq!(mm_ok.json["bones_used"], json!(["chest"]), "mm-scale IDW must transfer bone 'chest' without underflowing to bone 0!");

        // P0 #5: Symmetric outline coverage across top/bottom/left/right on transparent sphere icon
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "sym_icon" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "orb", "shape": "sphere", "size": [1.0, 1.0, 1.0], "color": "#44cc88" })).unwrap();
        let r = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "shaded", "view": "front", "ssaa": true,
            "transparent_bg": true, "outline_px": 3.0, "outline_color": "#ff1010", "width": 200, "height": 200
        })).unwrap();
        let dec = png::Decoder::new(std::io::Cursor::new(r.png_bytes.as_ref().unwrap()));
        let mut reader = dec.read_info().unwrap();
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        let (w, h) = (info.width as usize, info.height as usize);
        let mut top_red = 0usize;
        let mut bot_red = 0usize;
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 4;
                if buf[o + 3] > 200 && buf[o] > 200 && buf[o + 1] < 80 {
                    if y < h / 2 { top_red += 1; } else { bot_red += 1; }
                }
            }
        }
        assert!(top_red > 30 && bot_red > 30, "outline must be strong on both top ({top_red}) and bottom ({bot_red})");
        let ratio = top_red as f32 / bot_red.max(1) as f32;
        assert!(ratio > 0.75 && ratio < 1.33, "outline must be symmetric top vs bottom (top={top_red}, bot={bot_red})");
    }

    #[test]
    fn test_solid_sss_anisotropy_sweep_array_curve_and_tex_project() {
        let mut st = test_state("upgrade_suite");

        // 1) Pre-Integrated Solid SSS LUT: warm red shadow terminator on skin & green scatter on jade!
        let skin_lut = raytrace::eval_solid_sss_irradiance(0.0, 0.5, [0.95, 0.30, 0.18]);
        assert!(skin_lut[0] > skin_lut[2] + 0.04, "solid SSS LUT at terminator must shift warm red for skin (got {skin_lut:?})");
        let jade_lut = raytrace::eval_solid_sss_irradiance(0.0, 0.65, [0.22, 0.88, 0.45]);
        assert!(jade_lut[1] > jade_lut[0] + 0.04, "solid SSS LUT at terminator must shift green for jade (got {jade_lut:?})");
        let back_lut = raytrace::eval_solid_sss_irradiance(-0.85, 0.5, [0.95, 0.30, 0.18]);
        assert!(back_lut[0] < 0.02, "solid SSS LUT deep in shadow must decay cleanly to ~0 (got {back_lut:?})");

        // Render skin vs matte grey neutral spheres side-by-side in pathtrace & studio
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "orb_skin", "shape": "sphere", "size": [0.8, 0.8, 0.8],
            "pos": [0.0, 0.45, 0.0], "color": "#d8d0cc", "flat": false
        })).unwrap();
        let mat_skin = engine::execute(&mut st, &json!({
            "cmd": "set_material", "part": "orb_skin", "preset": "realistic_skin",
            "subsurface": 0.55, "subsurface_color": "#f0482c"
        })).unwrap();
        assert_eq!(mat_skin.json["ok"], json!(true));
        let pt_skin = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "pathtrace", "view": "front", "lighting": "dramatic",
            "samples": 8, "bounces": 2, "denoise": false, "width": 120, "height": 120
        })).unwrap();
        assert!(pt_skin.png_bytes.is_some());
        let st_skin = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "studio", "view": "front", "lighting": "dramatic",
            "width": 120, "height": 120
        })).unwrap();
        assert!(st_skin.png_bytes.is_some());

        // 2) GGX Anisotropy (`hair`, `silk`, `brushed_metal`, `anisotropy`, `anisotropy_rotation`) + glTF KHR_materials_anisotropy export!
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "aniso_test" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "hair_cyl", "shape": "cylinder",
            "r_bot": 0.35, "r_top": 0.35, "height": 0.9, "sides": 24, "rings": 6, "pos": [0.0, 0.45, 0.0], "flat": false
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "hair_cyl", "mode": "cylindrical" })).unwrap();
        let mat_hair = engine::execute(&mut st, &json!({
            "cmd": "set_material", "part": "hair_cyl", "preset": "hair",
            "anisotropy": 0.8, "anisotropy_rotation": 15.0
        })).unwrap();
        assert_eq!(mat_hair.json["ok"], json!(true));
        assert!((st.scene.parts["hair_cyl"].material.anisotropy - 0.8).abs() < 1e-4);
        assert!((st.scene.parts["hair_cyl"].material.anisotropy_rotation - 15.0).abs() < 1e-4);
        let pt_aniso = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "pathtrace", "view": "front", "samples": 8, "bounces": 2, "denoise": false, "width": 120, "height": 120
        })).unwrap();
        assert!(pt_aniso.png_bytes.is_some());
        let glb_path = st.projects_dir.join("aniso_export.glb");
        engine::execute(&mut st, &json!({ "cmd": "export", "path": glb_path.to_string_lossy() })).unwrap();
        let glb_raw = std::fs::read(&glb_path).unwrap();
        let glb_str = String::from_utf8_lossy(&glb_raw);
        assert!(glb_str.contains("KHR_materials_anisotropy"), "GLB export must emit KHR_materials_anisotropy when anisotropy != 0");

        // 3) `sweep`: curved sword blade (closed diamond), open `hair_v` strand (double-sided), & holonomy-free closed torus loop!
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "sweep_test" })).unwrap();
        let sw_blade = engine::execute(&mut st, &json!({
            "cmd": "sweep", "name": "curved_blade", "profile_preset": "blade",
            "width": 0.12, "height": 0.03,
            "path": [[0.0, 0.0, 0.0, 1.0], [0.02, 0.4, 0.05, 1.1], [0.06, 0.8, 0.15, 0.7], [0.10, 1.1, 0.25, 0.05]],
            "samples": 20, "cap": true, "color": "#c8d0dc"
        })).unwrap();
        assert_eq!(sw_blade.json["ok"], json!(true));
        let diag_blade = engine::execute(&mut st, &json!({ "cmd": "mesh_diagnose", "part": "curved_blade" })).unwrap();
        assert!(diag_blade.json["signed_volume"].as_f64().unwrap() > 0.0, "swept closed blade must have positive outward winding (got {})", diag_blade.json["signed_volume"]);
        assert_eq!(diag_blade.json["boundary_edges"].as_u64().unwrap(), 0, "capped swept blade must be watertight (0 boundary edges)");

        let sw_hair = engine::execute(&mut st, &json!({
            "cmd": "sweep", "name": "hair_lock", "profile_preset": "hair_v",
            "width": 0.08, "height": 0.025,
            "path": [[0.0, 1.0, 0.0], [0.05, 0.7, 0.06], [0.08, 0.4, 0.04], [0.06, 0.1, 0.0]],
            "taper": 0.85, "samples": 16
        })).unwrap();
        assert_eq!(sw_hair.json["ok"], json!(true));
        assert!(st.scene.parts["hair_lock"].material.double_sided, "open hair_v sweep must default to double_sided=true");
        assert_eq!(st.scene.parts["hair_lock"].mesh.uvs.len(), st.scene.parts["hair_lock"].mesh.positions.len());

        let sw_ring = engine::execute(&mut st, &json!({
            "cmd": "sweep", "name": "crown_ring", "profile_preset": "bevel_rect",
            "width": 0.04, "height": 0.04, "closed_path": true, "samples": 24,
            "path": [[0.3, 0.0, 0.0], [0.0, 0.0, 0.3], [-0.3, 0.0, 0.0], [0.0, 0.0, -0.3]]
        })).unwrap();
        assert_eq!(sw_ring.json["ok"], json!(true));
        let diag_ring = engine::execute(&mut st, &json!({ "cmd": "mesh_diagnose", "part": "crown_ring" })).unwrap();
        assert_eq!(diag_ring.json["boundary_edges"].as_u64().unwrap(), 0, "closed-path sweep must have 0 boundary edges");
        assert!(diag_ring.json["signed_volume"].as_f64().unwrap() > 0.0, "closed-path sweep must have outward winding");

        // 4) `array_curve`: hanging catenary chain (`sag=0.25, roll_step_deg=90`) + colored bead necklace (`closed_path=true`)!
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "link", "shape": "torus", "major": 0.04, "minor": 0.012,
            "seg_u": 12, "seg_v": 6, "color": "#889098"
        })).unwrap();
        let ac_chain = engine::execute(&mut st, &json!({
            "cmd": "array_curve", "part": "link", "prefix": "iron_chain",
            "path": [[-0.5, 1.0, 0.0], [0.5, 1.0, 0.0]], "sag": 0.28,
            "count": 18, "roll_step_deg": 90.0, "merge": true
        })).unwrap();
        assert_eq!(ac_chain.json["ok"], json!(true));
        assert!(st.scene.parts.contains_key("link"), "array_curve must preserve source template part");
        let chain_bb = st.scene.parts["iron_chain"].mesh.bbox();
        assert!(chain_bb.min.y < 0.78, "hanging catenary sag=0.28 must droop below y=0.78 (got min.y={})", chain_bb.min.y);
        let chain_diag = engine::execute(&mut st, &json!({ "cmd": "mesh_diagnose", "part": "iron_chain" })).unwrap();
        assert!(chain_diag.json["signed_volume"].as_f64().unwrap() > 0.0, "array_curve right-handed basis must keep positive signed volume!");

        let ac_beads = engine::execute(&mut st, &json!({
            "cmd": "array_curve", "part": "link", "prefix": "beads",
            "path": [[0.2, 0.5, 0.0], [0.0, 0.5, 0.2], [-0.2, 0.5, 0.0], [0.0, 0.5, -0.2]],
            "closed_path": true, "count": 12, "tint_colors": ["#cc3333", "#33aa55", "#3366dd"], "merge": true
        })).unwrap();
        assert_eq!(ac_beads.json["ok"], json!(true));
        assert!(st.scene.parts["beads"].mesh.colors.iter().any(|c| c[0] > 0.7 && c[1] < 0.3));
        assert!(st.scene.parts["beads"].mesh.colors.iter().any(|c| c[1] > 0.6 && c[0] < 0.3));

        // 5) `tex_project`: stamp bright red decal onto front (+Z) of locked atlas-unwrapped shield; back (-Z) must stay blue!
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "proj_test" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "shield", "shape": "box", "size": [1.0, 1.0, 0.2], "pos": [0.0, 0.5, 0.0]
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "shield", "mode": "atlas" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "lock_part", "part": "shield", "locked": true })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "shield_tex", "size": 256, "tile": false, "bg": "#1e3a7a", "bg_height": 0.5 })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "crest", "size": 128, "tile": false, "bg": "#000000", "alpha": 0.0 })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "tex_circle", "name": "crest", "cx": 64.0, "cy": 64.0, "r": 42.0,
            "color": "#ee2222", "height": 0.85, "metallic": 0.9, "rough": 0.2
        })).unwrap();
        let proj = engine::execute(&mut st, &json!({
            "cmd": "tex_project", "name": "shield_tex", "decal": "crest", "part": "shield",
            "view": "front", "width": 0.6, "height": 0.6, "padding": 4
        })).unwrap();
        assert_eq!(proj.json["ok"], json!(true));
        assert!(proj.json["projected_px"].as_u64().unwrap() > 400, "decal must project onto front face UV island");
        // Verify atlas cell 0 (front +Z: u in 0..1/3, v in 0..1/2) got red pixels, while cell 1 (back -Z: u in 1/3..2/3, v in 0..1/2) stayed blue!
        let sc = std::sync::Arc::make_mut(st.tex_canvases.get_mut("shield_tex").unwrap());
        sc.ensure_baked();
        let alb = &sc.baked_albedo;
        let w = sc.width as usize;
        let front_o = (64 * w + 42) * 4; // center of front atlas cell (0..85, 0..128)
        let back_o = (64 * w + 128) * 4; // center of back atlas cell (85..170, 0..128)
        assert!(alb[front_o] > 180 && alb[front_o + 2] < 80, "front face center must be painted red (got {:?})", &alb[front_o..front_o+4]);
        assert!(alb[back_o + 2] > 90 && alb[back_o] < 60, "back face center must stay untouched blue (got {:?})", &alb[back_o..back_o+4]);
        assert!(sc.base.metallic[64 * w + 42] > 0.7, "painted metallic decal channel must auto-project onto front face");
        assert!(sc.base.metallic[64 * w + 128] < 0.1, "back face metallic must stay untouched");

        // Error guard: decal == name must fail without dropping either canvas!
        assert!(engine::execute(&mut st, &json!({
            "cmd": "tex_project", "name": "shield_tex", "decal": "shield_tex", "part": "shield"
        })).is_err());
        assert!(st.tex_canvases.contains_key("shield_tex"));
        assert!(st.tex_canvases.contains_key("crest"));
    }

    #[test]
    fn test_upgrade_audit_p0_p1_regressions() {
        let mut st = test_state("upgrade_audit");

        // P0 #1: Albedo-only decal via tex_new (default bg_height=0.05, rough=0.78) must NOT carve craters or chalk destination!
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "plate_f", "shape": "box", "size": [1.0, 1.0, 0.08], "pos": [0.0, 0.5, 0.20]
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "plate_f", "mode": "atlas" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "tex_new", "name": "gloss_dst", "size": 128, "tile": false,
            "bg": "#335588", "bg_height": 0.65, "rough": 0.25
        })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "tex_new", "name": "flat_tattoo", "size": 64, "tile": false, "bg": "#000000", "alpha": 0.0
        })).unwrap();
        // Paint inside an unclosed layer to also verify layer_stack flattening!
        engine::execute(&mut st, &json!({ "cmd": "tex_layer_begin", "name": "flat_tattoo" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "tex_circle", "name": "flat_tattoo", "cx": 32.0, "cy": 32.0, "r": 22.0, "color": "#ff3322"
        })).unwrap();
        let pr = engine::execute(&mut st, &json!({
            "cmd": "tex_project", "name": "gloss_dst", "decal": "flat_tattoo", "part": "plate_f",
            "view": "front", "width": 0.6, "height": 0.6
        })).unwrap();
        assert_eq!(pr.json["channels_projected"]["height"], json!(false), "albedo-only decal must NOT project default bg_height=0.05!");
        assert_eq!(pr.json["channels_projected"]["rough"], json!(false), "albedo-only decal must NOT project default rough=0.78!");
        assert!(pr.json["projected_px"].as_u64().unwrap() > 100, "unclosed decal layer must still project albedo");
        let dst_c = st.tex_canvases.get("gloss_dst").unwrap();
        assert!(dst_c.base.height.iter().all(|&h| (h - 0.65).abs() < 1e-3), "destination height must stay untouched at 0.65");
        assert!(dst_c.base.rough.iter().all(|&r| (r - 0.25).abs() < 1e-3), "destination roughness must stay untouched at 0.25");

        // P0 #3: 3D BVH occlusion prevents projecting through front plate onto occluded rear plate!
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "plate_b", "shape": "box", "size": [1.0, 1.0, 0.08], "pos": [0.0, 0.5, -0.20]
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "plate_b", "mode": "atlas" })).unwrap();
        // Shift plate_b UVs into bottom half so plate_f (+Z cell top-left) and plate_b (+Z cell shifted) don't collide in UV space
        engine::execute(&mut st, &json!({ "cmd": "uv_transform", "part": "plate_b", "uv_offset": [0.0, 0.5] })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "occ_dst", "size": 128, "tile": false, "bg": "#112244" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "tex_project", "name": "occ_dst", "decal": "flat_tattoo", "parts": ["plate_f", "plate_b"],
            "view": "front", "width": 0.5, "height": 0.5, "padding": 0
        })).unwrap();
        let occ_c = std::sync::Arc::make_mut(st.tex_canvases.get_mut("occ_dst").unwrap());
        occ_c.ensure_baked();
        let ow = occ_c.width as usize;
        // Front plate +Z cell center ~(21, 32) -> painted red; Rear occluded plate shifted by +0.5V ~(21, 96) -> untouched dark blue!
        let f_o = (32 * ow + 21) * 4;
        let b_o = (96 * ow + 21) * 4;
        assert!(occ_c.baked_albedo[f_o] > 180, "visible front plate must receive projected decal");
        assert!(occ_c.baked_albedo[b_o] < 50 && occ_c.baked_albedo[b_o + 2] > 40, "occluded back plate behind front plate must NOT receive decal!");

        // P1 #7 + P1 #8: JSON null must NOT wipe preset anisotropy/subsurface_color; foliage must NOT use solid SSS; wool must be neutral!
        engine::execute(&mut st, &json!({ "cmd": "set_material", "part": "plate_f", "preset": "hair", "anisotropy": null, "subsurface_color": null })).unwrap();
        assert!((st.scene.parts["plate_f"].material.anisotropy - 0.68).abs() < 1e-4, "null anisotropy must not wipe hair preset");
        let fol = scene::Material::from_preset("foliage");
        assert!(!fol.uses_solid_sss(), "foliage preset must stay thin-walled backlit, NOT solid SSS");
        let wool = scene::Material::from_preset("wool");
        assert!((wool.subsurface_color[0] - wool.subsurface_color[2]).abs() < 1e-4, "wool subsurface_color must be neutral, not red flesh");

        // P1 #6 + P1 #9: array_curve exact open spacing (1.0m / 0.25 = 5 instances), closed count=2 horizontal tangent, strict up_axis, closed sweep samples>=3!
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "rivet", "shape": "box", "size": [0.05, 0.05, 0.05] })).unwrap();
        let sp = engine::execute(&mut st, &json!({
            "cmd": "array_curve", "part": "rivet", "prefix": "rivets",
            "path": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], "spacing": 0.25, "merge": true
        })).unwrap();
        assert_eq!(sp.json["count"], json!(5), "1.0m open path with spacing=0.25 must place 5 instances (4 gaps of 0.25m)");
        assert!(engine::execute(&mut st, &json!({
            "cmd": "array_curve", "part": "rivet", "path": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], "up_axis": "diagonal"
        })).is_err(), "invalid up_axis must be rejected");
        assert!(engine::execute(&mut st, &json!({
            "cmd": "sweep", "name": "bad_loop", "profile_preset": "square", "closed_path": true, "samples": 2,
            "path": [[0.3, 0.0, 0.0], [0.0, 0.0, 0.3], [-0.3, 0.0, 0.0]]
        })).is_err(), "closed_path sweep with samples=2 must be rejected");
        let frames2 = modeling::sample_curve_frames(
            &[(math::Vec3::new(1.0, 0.0, 0.0), 1.0), (math::Vec3::new(0.0, 0.0, 1.0), 1.0), (math::Vec3::new(-1.0, 0.0, 0.0), 1.0), (math::Vec3::new(0.0, 0.0, -1.0), 1.0)],
            2, true, 0.0, true
        ).unwrap();
        assert!(frames2[0].tangent.y.abs() < 0.05 && frames2[1].tangent.y.abs() < 0.05, "closed_path count=2 must use dense spline horizontal tangents, not Vec3::Y fallback!");

        // P1 #11: UV-less anisotropic mesh auto-generates UVs on GLB export and round-trips KHR_materials_anisotropy on import!
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "aniso_rt" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "silk_orb", "shape": "sphere", "size": [0.8, 0.8, 0.8] })).unwrap();
        st.scene.parts.get_mut("silk_orb").unwrap().mesh.uvs.clear();
        engine::execute(&mut st, &json!({
            "cmd": "set_material", "part": "silk_orb", "preset": "silk", "anisotropy": 0.72, "anisotropy_rotation": 35.0
        })).unwrap();
        let glb_p = st.projects_dir.join("aniso_rt.glb");
        engine::execute(&mut st, &json!({ "cmd": "export", "path": glb_p.to_string_lossy() })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "import_mesh", "path": glb_p.to_string_lossy(), "replace": true })).unwrap();
        let imp_part = st.scene.parts.values().next().unwrap();
        assert!(!imp_part.mesh.uvs.is_empty(), "UV-less anisotropic mesh must auto-generate UVs on GLB export");
        assert!((imp_part.material.anisotropy - 0.72).abs() < 0.02, "KHR_materials_anisotropy strength must round-trip (got {})", imp_part.material.anisotropy);
        assert!((imp_part.material.anisotropy_rotation - 35.0).abs() < 1.0, "KHR_materials_anisotropy rotation must round-trip (got {})", imp_part.material.anisotropy_rotation);
    }

    #[test]
    fn test_sockets_anim_ik_body_hull_and_align_part() {
        let mut st = test_state("clay_inspired_suite");

        // 0) Quat <-> Euler exact inverse check (including arbitrary angles & gimbal lock +-90 deg Y)
        for deg in [
            [35.0f32, -22.0, 64.0],
            [-110.0, 48.0, -75.0],
            [0.0, 90.0, 35.0],
            [20.0, -90.0, -40.0],
        ] {
            let q0 = rig::Quat::from_euler_xyz_deg(deg);
            let e = q0.to_euler_xyz_deg();
            let q1 = rig::Quat::from_euler_xyz_deg(e);
            for tv in [math::Vec3::X, math::Vec3::Y, math::Vec3::Z] {
                assert!(q0.rot_vec(tv).dist(q1.rot_vec(tv)) < 1e-4, "Euler round-trip mismatch for {deg:?} -> {e:?}");
            }
        }

        // 1) `body`: 3-silhouette watertight superellipse hulls along Z, X, and Y axes!
        for (bname, ax) in [("boat_z", "z"), ("hull_x", "x"), ("torso_y", "y")] {
            let r = engine::execute(&mut st, &json!({
                "cmd": "body", "name": bname, "axis": ax,
                "plan": [[-1.0, 0.0], [-0.5, 0.72], [0.2, 0.86], [0.8, 0.44], [1.0, 0.0]],
                "top": [[-1.0, 0.42], [0.0, 0.34], [1.0, 0.50]],
                "bottom": [[-1.0, 0.16], [0.0, 0.0], [1.0, 0.22]],
                "power": 3.4, "samples": 20, "sides": 16, "color": "#8b5e3c"
            })).unwrap();
            assert_eq!(r.json["ok"], json!(true));
            let diag = engine::execute(&mut st, &json!({ "cmd": "mesh_diagnose", "part": bname })).unwrap();
            assert_eq!(diag.json["boundary_edges"].as_u64().unwrap(), 0, "body '{bname}' must be watertight (0 boundary edges)");
            assert!(diag.json["signed_volume"].as_f64().unwrap() > 0.05, "body '{bname}' must have positive outward volume (got {})", diag.json["signed_volume"]);
            assert_eq!(st.scene.parts[bname].mesh.uvs.len(), st.scene.parts[bname].mesh.positions.len());
        }

        // 2) `align_part`: exact face snapping, match_center, offset, grounding & lock guard!
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "align_test" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "table", "shape": "box", "size": [1.6, 0.82, 0.9], "pos": [0.5, 0.41, -0.3]
        })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "barrel", "shape": "cylinder", "r_bot": 0.2, "r_top": 0.2, "height": 0.6, "pos": [0.2, 2.5, 0.1]
        })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "align_part", "part": "barrel", "target": "table", "my": "bottom", "to": "top"
        })).unwrap();
        let bb_b = st.scene.parts["barrel"].mesh.bbox();
        assert!((bb_b.min.y - 0.82).abs() < 1e-4, "barrel bottom must sit flush on table top 0.82 (got {})", bb_b.min.y);
        assert!((bb_b.center().x - 0.2).abs() < 1e-4, "without match_center, barrel X must stay at 0.2");

        engine::execute(&mut st, &json!({
            "cmd": "align_part", "part": "barrel", "target": "table", "my": "bottom", "match_center": true, "offset": 0.02
        })).unwrap();
        let bb_b2 = st.scene.parts["barrel"].mesh.bbox();
        assert!((bb_b2.min.y - 0.84).abs() < 1e-4, "offset=0.02 must lift barrel to 0.84 (got {})", bb_b2.min.y);
        assert!((bb_b2.center().x - 0.5).abs() < 1e-4 && (bb_b2.center().z + 0.3).abs() < 1e-4, "match_center must center X/Z onto table");

        engine::execute(&mut st, &json!({ "cmd": "align_part", "part": "barrel", "target": "ground" })).unwrap();
        assert!(st.scene.parts["barrel"].mesh.bbox().min.y.abs() < 1e-4, "ground alignment must put min.y == 0.0");
        engine::execute(&mut st, &json!({ "cmd": "lock_part", "part": "barrel", "locked": true })).unwrap();
        assert!(engine::execute(&mut st, &json!({ "cmd": "align_part", "part": "barrel", "target": "table" })).is_err());

        // 3) `rig_add_socket` + GLB export/import round-trip + skeleton overlay + `anim_ik` (foot lock + socket reach)!
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "ik_socket_test" })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "add_part", "name": "body", "shape": "cylinder", "r_bot": 0.2, "r_top": 0.2, "height": 1.75, "pos": [0.0, 0.875, 0.0]
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_template", "preset": "humanoid", "auto_fit": false })).unwrap();
        let sock_res = engine::execute(&mut st, &json!({
            "cmd": "rig_add_socket", "name": "socket_hand_R", "bone": "hand_R",
            "offset": [0.0, -0.06, 0.03], "rot_deg": [0.0, 0.0, -90.0]
        })).unwrap();
        assert_eq!(sock_res.json["ok"], json!(true));
        let rl = engine::execute(&mut st, &json!({ "cmd": "rig_list" })).unwrap();
        assert_eq!(rl.json["sockets"].as_array().unwrap().len(), 1);
        // Verify skeleton overlay renders with sockets without panicking
        let sk_img = engine::execute(&mut st, &json!({
            "cmd": "inspect", "mode": "shaded", "skeleton": true, "labels": true, "width": 320, "height": 320
        })).unwrap();
        assert!(sk_img.png_bytes.is_some());

        // Build a squat clip dropping hips -0.22m at t=0.5, then pin BOTH feet to their rest world coords with `anim_ik`!
        engine::execute(&mut st, &json!({ "cmd": "anim_create", "name": "squat", "duration": 1.0, "fps": 24.0 })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "anim_keyframe", "clip": "squat", "keyframes": [
                { "time": 0.0, "bone": "hips", "rot_deg": [0.0, 0.0, 0.0], "pos": [0.0, 0.0, 0.0] },
                { "time": 0.5, "bone": "hips", "rot_deg": [8.0, 0.0, 0.0], "pos": [0.0, -0.22, -0.04] },
                { "time": 1.0, "bone": "hips", "rot_deg": [0.0, 0.0, 0.0], "pos": [0.0, 0.0, 0.0] }
            ]
        })).unwrap();
        let foot_l_rest = st.scene.rig.as_ref().unwrap().bones.iter().find(|b| b.name == "foot_L").unwrap().head;
        let ik_foot = engine::execute(&mut st, &json!({
            "cmd": "anim_ik", "clip": "squat", "target": "foot_L",
            "keys": [
                [0.0, foot_l_rest[0], foot_l_rest[1], foot_l_rest[2]],
                [0.5, foot_l_rest[0], foot_l_rest[1], foot_l_rest[2]],
                [1.0, foot_l_rest[0], foot_l_rest[1], foot_l_rest[2]]
            ],
            "keep_end_orient": true
        })).unwrap();
        assert_eq!(ik_foot.json["ok"], json!(true));
        assert!(ik_foot.json["max_reach_error_m"].as_f64().unwrap() < 0.005);

        // Evaluate squat at t=0.5 (deepest crouch!) and verify foot_L stayed pinned within 2mm & knee bent forward (+Z)!
        let rig_ref = st.scene.rig.as_ref().unwrap();
        let clip_ref = st.scene.animations.get("squat").unwrap();
        let pose_mid = rig::sample_clip_pose(clip_ref, 0.5);
        let xfs_mid = rig::compute_bone_transforms(rig_ref, &pose_mid);
        let foot_idx = rig_ref.bones.iter().position(|b| b.name == "foot_L").unwrap();
        let shin_idx = rig_ref.bones.iter().position(|b| b.name == "lower_leg_L").unwrap();
        let thigh_idx = rig_ref.bones.iter().position(|b| b.name == "upper_leg_L").unwrap();
        let foot_err = xfs_mid[foot_idx].world_head.dist(math::Vec3::from_arr(foot_l_rest));
        assert!(foot_err < 0.002, "IK-locked foot_L must stay within 2mm at deepest squat (err={foot_err:.4}m)");
        let knee_z = xfs_mid[shin_idx].world_head.z;
        let hip_z = xfs_mid[thigh_idx].world_head.z;
        assert!(knee_z > hip_z + 0.05, "knee must bend forward (+Z) during squat (knee_z={knee_z:.3}, hip_z={hip_z:.3})");

        // Live pose IK targeting socket_hand_R directly!
        let hand_r_head = rig_ref.bones.iter().find(|b| b.name == "hand_R").unwrap().head;
        let reach_target = [hand_r_head[0] * 0.5, hand_r_head[1] + 0.12, hand_r_head[2] + 0.25];
        let ik_sock = engine::execute(&mut st, &json!({
            "cmd": "anim_ik", "target": "socket_hand_R", "pos": reach_target,
            "keep_end_orient": true, "apply_pose": true
        })).unwrap();
        assert_eq!(ik_sock.json["ok"], json!(true));
        let xfs_live = rig::compute_bone_transforms(st.scene.rig.as_ref().unwrap(), &st.scene.active_pose);
        let hand_idx = st.scene.rig.as_ref().unwrap().bones.iter().position(|b| b.name == "hand_R").unwrap();
        let sock_def = &st.scene.rig.as_ref().unwrap().sockets[0];
        let sock_world = xfs_live[hand_idx].transform_point(xfs_live[hand_idx].rest_head + math::Vec3::from_arr(sock_def.offset));
        let sock_err = sock_world.dist(math::Vec3::from_arr(reach_target));
        assert!(sock_err < 0.003, "live socket_hand_R IK must reach target within 3mm (err={sock_err:.4}m)");

        // Export to GLB & re-import -> verify socket_hand_R round-trips cleanly!
        engine::execute(&mut st, &json!({ "cmd": "pose_reset" })).unwrap();
        let glb_p = st.projects_dir.join("socket_rt.glb");
        engine::execute(&mut st, &json!({ "cmd": "export", "path": glb_p.to_string_lossy() })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "import_mesh", "path": glb_p.to_string_lossy(), "replace": true })).unwrap();
        let imp_rig = st.scene.rig.as_ref().expect("imported rig must exist");
        let imp_sock = imp_rig.sockets.iter().find(|s| s.name == "socket_hand_R").expect("socket_hand_R must round-trip via GLB!");
        assert_eq!(imp_sock.bone, "hand_R");
        assert!((imp_sock.offset[1] - (-0.06)).abs() < 1e-3 && (imp_sock.offset[2] - 0.03).abs() < 1e-3);
        assert!((imp_sock.rot_deg[2] - (-90.0)).abs() < 1.0);
    }

    #[test]
    fn test_clay4_audit_p1_p2_regressions() {
        let mut st = test_state("clay4_audit");
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "audit_p1_p2" })).unwrap();

        // P2 #13: body(axis='z', mirror_x=true) must reject duplicate X-mirroring
        let dup_body = engine::execute(&mut st, &json!({
            "cmd": "body", "name": "bad_hull",
            "plan": [[0.0, 0.2], [1.0, 0.2]], "top": [[0.0, 0.2], [1.0, 0.2]],
            "axis": "z", "mirror_x": true
        }));
        assert!(dup_body.is_err(), "body(axis='z', mirror_x=true) must error");

        // P1 #6 (min_y / max_y), P1 #7 (lattice & handles move with align_part), P2 #12 (reject self-align)
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "table", "shape": "box", "size": [1.0, 0.5, 1.0], "pos": [0.0, 0.25, 0.0] })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "mug", "shape": "box", "size": [0.2, 0.2, 0.2], "pos": [0.0, 2.0, 0.0] })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "lattice_init", "part": "mug", "nx": 2, "ny": 2, "nz": 2 })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "handles_init", "part": "mug", "count": 4 })).unwrap();
        let h0_y_before = st.scene.parts["mug"].handles[0].pos.y;

        assert!(engine::execute(&mut st, &json!({ "cmd": "align_part", "part": "mug", "target": "mug" })).is_err(), "self-align must error");
        let al = engine::execute(&mut st, &json!({
            "cmd": "align_part", "part": "mug", "target": "table", "my": "min_y", "to": "max_y"
        })).unwrap();
        assert_eq!(al.json["ok"], json!(true));
        let mug_bb = st.scene.parts["mug"].mesh.bbox();
        assert!((mug_bb.min.y - 0.5).abs() < 1e-4, "min_y->max_y align failed (got {})", mug_bb.min.y);
        let h0_y_after = st.scene.parts["mug"].handles[0].pos.y;
        assert!(((h0_y_after - h0_y_before) - (-1.4)).abs() < 1e-3, "handles must translate with align_part");
        // Verify subsequent lattice_move does NOT teleport mug back to y=2.0!
        engine::execute(&mut st, &json!({ "cmd": "lattice_move", "part": "mug", "ijk": [0, 1, 0], "delta": [0.0, 0.05, 0.0] })).unwrap();
        assert!(st.scene.parts["mug"].mesh.bbox().min.y < 0.65, "lattice must stay synced after align_part");

        // Setup humanoid rig for socket & IK regressions
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "audit_ik" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_template", "preset": "humanoid", "auto_fit": false })).unwrap();

        // P2 #11: bone/socket name collision rejected both ways; P2 #15: null primary alias falls through to secondary
        assert!(engine::execute(&mut st, &json!({ "cmd": "rig_add_socket", "name": "hand_R", "bone": "hand_R" })).is_err());
        let s_ok = engine::execute(&mut st, &json!({
            "cmd": "rig_add_socket", "name": "grip_R", "bone": "hand_R",
            "offset": [0.0, -0.08, 0.04], "rot_deg": null, "rot": [0.0, 0.0, -90.0]
        })).unwrap();
        assert!((s_ok.json["socket"]["rot_deg"][2].as_f64().unwrap() - (-90.0)).abs() < 1e-3);
        assert!(engine::execute(&mut st, &json!({ "cmd": "rig_add_bone", "name": "grip_R", "parent": "hand_R", "head": [0.0, 0.0, 0.0], "tail": [0.0, 0.1, 0.0] })).is_err());

        // P1 #1: evaluate_posed_scene transforms sockets into posed world space
        let mut pose_rot = std::collections::BTreeMap::new();
        pose_rot.insert("hand_R".to_string(), scene::BonePose { rot_deg: [0.0, 90.0, 0.0], rot_quat: None, pos: [0.0; 3], scale: [2.0, 2.0, 2.0] });
        let posed_sc = rig::evaluate_posed_scene(&st.scene, &pose_rot);
        let posed_sock = &posed_sc.rig.as_ref().unwrap().sockets[0];
        // offset [0, -0.08, 0.04] scaled by 2 -> [0, -0.16, 0.08], rotated +90 deg around Y -> [0.08, -0.16, 0.0]
        assert!((posed_sock.offset[0] - 0.08).abs() < 1e-3 && (posed_sock.offset[1] - (-0.16)).abs() < 1e-3 && posed_sock.offset[2].abs() < 1e-3,
            "evaluate_posed_scene must transform socket offset (got {:?})", posed_sock.offset);

        // P1 #3: socket IK with !keep_end_orient and pre-rotated hand_R still hits target < 2mm!
        st.scene.active_pose.insert("hand_R".to_string(), scene::BonePose { rot_deg: [25.0, 45.0, -30.0], rot_quat: None, pos: [0.0; 3], scale: [1.0; 3] });
        let h_head = st.scene.rig.as_ref().unwrap().bones.iter().find(|b| b.name == "hand_R").unwrap().head;
        let sock_tgt = [h_head[0] * 0.6, h_head[1] + 0.10, h_head[2] + 0.22];
        engine::execute(&mut st, &json!({
            "cmd": "anim_ik", "target": "grip_R", "pos": sock_tgt, "keep_end_orient": false, "apply_pose": true
        })).unwrap();
        let xfs_fk_end = rig::compute_bone_transforms(st.scene.rig.as_ref().unwrap(), &st.scene.active_pose);
        let hi = st.scene.rig.as_ref().unwrap().bones.iter().position(|b| b.name == "hand_R").unwrap();
        let sdef = &st.scene.rig.as_ref().unwrap().sockets[0];
        let s_world = xfs_fk_end[hi].transform_point(xfs_fk_end[hi].rest_head + math::Vec3::from_arr(sdef.offset));
        let s_err = s_world.dist(math::Vec3::from_arr(sock_tgt));
        assert!(s_err < 0.002, "socket IK with rotated end_bone (!lock_end) must hit < 2mm (err={s_err:.4}m)");

        // P1 #5: IK with scaled upper_leg_L and translated lower_leg_L still lands foot_L < 2mm!
        engine::execute(&mut st, &json!({ "cmd": "pose_reset" })).unwrap();
        st.scene.active_pose.insert("upper_leg_L".to_string(), scene::BonePose { rot_deg: [0.0; 3], rot_quat: None, pos: [0.0; 3], scale: [1.15, 1.15, 1.15] });
        st.scene.active_pose.insert("lower_leg_L".to_string(), scene::BonePose { rot_deg: [0.0; 3], rot_quat: None, pos: [0.0, -0.04, 0.0], scale: [1.0; 3] });
        let f_head = st.scene.rig.as_ref().unwrap().bones.iter().find(|b| b.name == "foot_L").unwrap().head;
        let scaled_tgt = [f_head[0], f_head[1] + 0.12, f_head[2] + 0.10];
        engine::execute(&mut st, &json!({
            "cmd": "anim_ik", "target": "foot_L", "pos": scaled_tgt, "keep_end_orient": true, "apply_pose": true
        })).unwrap();
        let xfs_sc = rig::compute_bone_transforms(st.scene.rig.as_ref().unwrap(), &st.scene.active_pose);
        let fi = st.scene.rig.as_ref().unwrap().bones.iter().position(|b| b.name == "foot_L").unwrap();
        let sc_err = xfs_sc[fi].world_head.dist(math::Vec3::from_arr(scaled_tgt));
        assert!(sc_err < 0.002, "IK with bone local scale/pos must hit < 2mm (err={sc_err:.4}m)");

        // P1 #8: missing pos in apply_pose=true or object key must error (not silently target [0,0,0])
        assert!(engine::execute(&mut st, &json!({ "cmd": "anim_ik", "target": "foot_L", "apply_pose": true })).is_err());

        // P1 #4: l2 > l1 chain crossing cos_a == 0 has smooth continuous upper-bone quaternion (no 180 deg twist flip!)
        let mut asym_rig = scene::RigData::default();
        asym_rig.bones.push(scene::Bone { name: "root".into(), parent: None, head: [0.0, 1.0, 0.0], tail: [0.0, 0.7, 0.0], roll_deg: 0.0 });
        asym_rig.bones.push(scene::Bone { name: "lower".into(), parent: Some("root".into()), head: [0.0, 0.7, 0.0], tail: [0.0, 0.1, 0.0], roll_deg: 0.0 });
        // l1 = 0.3, l2 = 0.6 -> cos_a == 0 at d = sqrt(0.36 - 0.09) = 0.5196m
        let empty_p = std::collections::BTreeMap::new();
        let (u_before, _) = rig::solve_two_bone_ik_single(&asym_rig, &empty_p, "lower", math::Vec3::new(0.0, 1.0 - 0.54, 0.0), Some(math::Vec3::new(0.0, 0.7, 1.0)), false, None, 1.0, true).unwrap();
        let (u_after, _) = rig::solve_two_bone_ik_single(&asym_rig, &empty_p, "lower", math::Vec3::new(0.0, 1.0 - 0.50, 0.0), Some(math::Vec3::new(0.0, 0.7, 1.0)), false, None, 1.0, true).unwrap();
        let q1 = rig::Quat::from_euler_xyz_deg(u_before[0].1);
        let q2 = rig::Quat::from_euler_xyz_deg(u_after[0].1);
        let qdot = (q1.0[0] * q2.0[0] + q1.0[1] * q2.0[1] + q1.0[2] * q2.0[2] + q1.0[3] * q2.0[3]).abs();
        assert!(qdot > 0.98, "crossing cos_a==0 must not flip upper-bone twist by 180 deg (qdot={qdot:.4})");

        // P1 #9 (looping clip t == duration left-hand limit) & P1 #10 (preserve end_bone FK on None spans)
        engine::execute(&mut st, &json!({ "cmd": "anim_create", "name": "loop_asym", "duration": 1.0, "fps": 24.0, "looping": true })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "anim_keyframe", "clip": "loop_asym", "keyframes": [
                { "time": 0.0, "bone": "hips", "rot_deg": [0.0, 0.0, 0.0], "pos": [0.0, 0.0, 0.0] },
                { "time": 1.0, "bone": "hips", "rot_deg": [0.0, 0.0, 0.0], "pos": [0.0, -0.20, 0.0] },
                { "time": 0.0, "bone": "foot_L", "rot_deg": [25.0, 0.0, 0.0] },
                { "time": 1.0, "bone": "foot_L", "rot_deg": [25.0, 0.0, 0.0] }
            ]
        })).unwrap();
        assert!(engine::execute(&mut st, &json!({ "cmd": "anim_ik", "clip": "loop_asym", "target": "foot_L", "keys": [{ "time": 0.0 }] })).is_err());
        engine::execute(&mut st, &json!({
            "cmd": "anim_ik", "clip": "loop_asym", "target": "foot_L",
            "keys": [
                { "time": 0.0, "pos": f_head, "end_rot_deg": [0.0, 0.0, 0.0] },
                { "time": 0.5, "pos": f_head },
                { "time": 1.0, "pos": f_head }
            ]
        })).unwrap();
        let lclip = st.scene.animations.get("loop_asym").unwrap();
        let lrig = st.scene.rig.as_ref().unwrap();
        let pose_near_end = rig::sample_clip_pose(lclip, 0.98);
        let xfs_near_end = rig::compute_bone_transforms(lrig, &pose_near_end);
        let near_end_err = xfs_near_end[fi].world_head.dist(math::Vec3::from_arr(f_head));
        assert!(near_end_err < 0.008, "looping clip near t=duration must stay locked without wrap pop (err={near_end_err:.4}m)");
        let foot_rot_end = pose_near_end.get("foot_L").map(|p| p.rot_deg[0]).unwrap_or(0.0);
        assert!((foot_rot_end - 25.0).abs() < 2.0, "unlocked span must preserve pre-existing end_bone FK rotation (got {foot_rot_end:.1})");
    }

    #[test]
    fn test_script_first_multi_script_and_wiki_docs() {
        let mut st = test_state("script_first_wiki");
        let work = st.projects_dir.join("multi_mod");
        std::fs::create_dir_all(&work).unwrap();

        // 1) Write helper module + 2 pipeline scripts testing local import, karv.include, stage caching, module_begin/end pruning, set_var/get_var, karv.params
        std::fs::write(work.join("common_util.py"), r#"
def make_offset(s):
    return [0.0, float(s) * 0.5, 0.0]
"#).unwrap();
        std::fs::write(work.join("00_setup.py"), r#"
import karv
import common_util
karv.new("multi_proj")
h = float(karv.params.get("h", 1.0))
karv.set_var("h", h)
karv.define_material("hero_gold", preset="gold", roughness=0.22)
if karv.stage("base_stage", key=[h]):
    karv.add_part("base_box", kind="box", size=[0.4, h, 0.4], pos=common_util.make_offset(h), material="hero_gold", group="body")
    karv.stage_end()
"#).unwrap();
        std::fs::write(work.join("01_addons.py"), r#"
import karv
mode = str(karv.params.get("mode", "v1"))
karv.module_begin("hat_mod")
if mode == "v1":
    karv.add_part("old_hat", kind="cone", pos=[0, 1.2, 0], radius=0.15, height=0.25, group="hat")
else:
    karv.add_part("new_crown", kind="torus", pos=[0, 1.15, 0], major=0.15, minor=0.03, group="hat")
karv.module_end()
print("addon_h=", karv.get_var("h"))
"#).unwrap();

        let p0 = work.join("00_setup.py").to_string_lossy().to_string();
        let p1 = work.join("01_addons.py").to_string_lossy().to_string();
        let r1 = engine::execute(&mut st, &json!({
            "cmd": "script", "paths": [&p0, &p1], "params": { "h": 1.2, "mode": "v1" }
        })).unwrap();
        assert_eq!(r1.json["ok"], json!(true));
        assert!(st.scene.parts.contains_key("base_box"));
        assert!(st.scene.parts.contains_key("old_hat"));
        let stdout_joined: String = r1.json["stdout"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect::<Vec<_>>().join("\n");
        assert!(stdout_joined.contains("addon_h= 1.2"), "stdout must capture multi-script print (got: {stdout_joined})");

        // Re-run with mode='v2' and same h=1.2 -> base_stage hits cache & hat_mod auto-prunes old_hat!
        let r2 = engine::execute(&mut st, &json!({
            "cmd": "script", "paths": [&p0, &p1], "params": { "h": 1.2, "mode": "v2" }
        })).unwrap();
        assert_eq!(r2.json["ok"], json!(true));
        assert!(st.scene.parts.contains_key("base_box"));
        assert!(st.scene.parts.contains_key("new_crown"));
        assert!(!st.scene.parts.contains_key("old_hat"), "module_end must prune stale part 'old_hat'");

        // Test karv.include() + rollback=false + stdout tail on error
        let r_err = engine::execute(&mut st, &json!({
            "cmd": "script", "rollback": false,
            "code": "import karv\nprint('before_boom')\nkarv.add_part('kept_part', kind='box', size=[0.1,0.1,0.1])\nkarv.add_part('a','b','c','d','e','f','g')\n"
        }));
        assert!(r_err.is_err(), "excess positional args must fail strictly");
        let err_msg = r_err.err().unwrap();
        assert!(err_msg.contains("before_boom"), "script error must include stdout tail (got: {err_msg})");
        assert!(st.scene.parts.contains_key("kept_part"), "rollback=false must keep partial state");

        // Test Wiki-style karv_docs: batch cmds + topics + globs + regex + OR/synonyms + related suggestions!
        let d_batch = engine::execute(&mut st, &json!({
            "cmd": "docs",
            "cmds": ["uv_unwrap", "rig_inspect", "sculpt_curve"],
            "topics": ["sculpt"],
            "include_related_schemas": true
        })).unwrap();
        assert_eq!(d_batch.json["batch"], json!(true));
        assert!(d_batch.json["commands"]["uv_unwrap"].is_string());
        assert!(d_batch.json["commands"]["rig_inspect"].is_string());
        assert!(d_batch.json["topics"]["sculpt"].is_string());
        assert!(d_batch.json["related_commands"].as_array().unwrap().iter().any(|v| v == "tex_uv_guide"));
        assert!(d_batch.json["related_schemas"]["tex_uv_guide"].is_string());

        let d_rx = engine::execute(&mut st, &json!({
            "cmd": "docs", "query": "/^tex_(bake|project|zone)/"
        })).unwrap();
        assert_eq!(d_rx.json["mode"], json!("regex"));
        assert!(d_rx.json["matching_commands"]["tex_bake_mesh"].is_string());
        assert!(d_rx.json["matching_commands"]["tex_project_multiview"].is_string());
        assert!(d_rx.json["matching_commands"]["tex_zone_mask"].is_string());

        let d_or = engine::execute(&mut st, &json!({
            "cmd": "docs", "query": "lowpoly | cloth | hair"
        })).unwrap();
        let mc = d_or.json["matching_commands"].as_object().unwrap();
        assert!(mc.contains_key("decimate") && mc.contains_key("cloth_fit") && mc.contains_key("hair_groom"));

        let d_glob = engine::execute(&mut st, &json!({
            "cmd": "docs", "command": "rig_*"
        })).unwrap();
        assert!(d_glob.json["matching_commands"]["rig_template"].is_string());
        assert!(d_glob.json["matching_commands"]["rig_inspect"].is_string());
    }

    #[test]
    fn test_state_preservation_queries_and_live_decimate() {
        let mut st = test_state("state_preserve_decimate");
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "preserve_test" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "define_material", "name": "polished_gold", "preset": "gold", "roughness": 0.18 })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "orb", "kind": "icosphere", "radius": 0.3, "subdiv": 3, "material": "polished_gold", "group": "hero" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "orb", "mode": "spherical" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "shade", "part": "orb", "flat": false, "normal_target": "sphere" })).unwrap();

        // Re-create 'orb' without reset_meta -> must preserve material, uv_recipe & normal_target!
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "orb", "kind": "icosphere", "radius": 0.35, "subdiv": 3 })).unwrap();
        let orb = &st.scene.parts["orb"];
        assert!((orb.material.metallic - 1.0).abs() < 0.05 && (orb.material.roughness - 0.18).abs() < 0.02, "rebuilt part must preserve material");
        assert!(orb.uv_recipe.is_some(), "rebuilt part must preserve uv_recipe");
        assert_eq!(orb.mesh.normal_target, "sphere", "rebuilt part must preserve normal_target");

        // Parametric queries: bbox, part_info, surface_point, set_group
        let bb = engine::execute(&mut st, &json!({ "cmd": "bbox", "part": "orb" })).unwrap();
        assert!((bb.json["size"][1].as_f64().unwrap() - 0.70).abs() < 0.04);
        let pi = engine::execute(&mut st, &json!({ "cmd": "part_info", "part": "orb" })).unwrap();
        assert_eq!(pi.json["group"], json!("hero"));
        let sp = engine::execute(&mut st, &json!({ "cmd": "surface_point", "part": "orb", "point": [0.0, 1.0, 0.0] })).unwrap();
        assert!((sp.json["pos"][1].as_f64().unwrap() - 0.35).abs() < 0.02);
        engine::execute(&mut st, &json!({ "cmd": "set_group", "part": "orb", "group": "props" })).unwrap();
        assert_eq!(st.scene.parts["orb"].group, "props");

        // Live proportional decimate(ratio=0.35) preserving UVs & zones!
        let tris_before = st.scene.parts["orb"].mesh.indices.len();
        engine::execute(&mut st, &json!({ "cmd": "zone_set", "part": "orb", "zone": "top_cap", "y_range": [0.1, 0.5] })).unwrap();
        let dec = engine::execute(&mut st, &json!({ "cmd": "decimate", "part": "orb", "ratio": 0.35 })).unwrap();
        assert_eq!(dec.json["ok"], json!(true));
        let tris_after = st.scene.parts["orb"].mesh.indices.len();
        assert!(tris_after < tris_before / 2 && tris_after >= 60, "ratio decimate expected ~35% tris (before={tris_before}, after={tris_after})");
        assert_eq!(st.scene.parts["orb"].mesh.uvs.len(), st.scene.parts["orb"].mesh.positions.len(), "decimate must preserve UVs");

        // tex_rect guard: height > 1.0 must error cleanly instead of silently interpreting pixel height as PBR elevation!
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "t1", "size": 64 })).unwrap();
        assert!(engine::execute(&mut st, &json!({ "cmd": "tex_rect", "name": "t1", "x": 4, "y": 4, "w": 20, "height": 30, "color": "#ff0000" })).is_err());

        // Rig mirror_part _L <-> _R + bone_pos + socket_pos + attach_to_socket + anim_get/anim_delete_keyframe
        engine::execute(&mut st, &json!({ "cmd": "rig_template", "preset": "humanoid", "auto_fit": false })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "bracer_L", "kind": "cylinder", "pos": [0.5, 1.35, 0.0], "radius": 0.06, "height": 0.16 })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_bind_part", "part": "bracer_L", "bone": "lower_arm_L" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "mirror_part", "part": "bracer_L", "axis": "x" })).unwrap();
        assert!(st.scene.parts.contains_key("bracer_R"));
        assert_eq!(st.scene.rig.as_ref().unwrap().part_bindings.get("bracer_R").map(|s| s.as_str()), Some("lower_arm_R"));

        let bp = engine::execute(&mut st, &json!({ "cmd": "bone_pos", "bone": "hand_R" })).unwrap();
        assert_eq!(bp.json["ok"], json!(true));
        engine::execute(&mut st, &json!({ "cmd": "rig_add_socket", "name": "sword_mount", "bone": "hand_R" })).unwrap();
        let skp = engine::execute(&mut st, &json!({ "cmd": "socket_pos", "socket": "sword_mount" })).unwrap();
        assert_eq!(skp.json["ok"], json!(true));
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "dagger", "kind": "box", "size": [0.03, 0.25, 0.02], "pos": [0, 0, 0] })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "attach_to_socket", "part": "dagger", "socket": "sword_mount" })).unwrap();
        assert_eq!(st.scene.rig.as_ref().unwrap().part_bindings.get("dagger").map(|s| s.as_str()), Some("hand_R"));

        engine::execute(&mut st, &json!({ "cmd": "anim_preset", "preset": "walk", "name": "w1" })).unwrap();
        let ag = engine::execute(&mut st, &json!({ "cmd": "anim_get", "clip": "w1", "bone": "hips" })).unwrap();
        let kf_n = ag.json["keyframes"].as_array().unwrap().len();
        assert!(kf_n > 0);
        engine::execute(&mut st, &json!({ "cmd": "anim_delete_keyframe", "clip": "w1", "bone": "hips", "time_min": 0.0, "time_max": 2.0 })).unwrap();
        let ag2 = engine::execute(&mut st, &json!({ "cmd": "anim_get", "clip": "w1", "bone": "hips" })).unwrap();
        assert_eq!(ag2.json["keyframes"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn test_aaa_sculpt_zones_arap_subdiv_fit2d_displace_inflate_hair_cloth() {
        let mut st = test_state("aaa_modeling_suite");
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "aaa_suite" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "head", "kind": "icosphere", "radius": 0.15, "pos": [0.0, 1.60, 0.0], "subdiv": 3, "flat": false })).unwrap();

        // 1) Semantic zones + feathered mask_zone sculpt
        let zs = engine::execute(&mut st, &json!({ "cmd": "zone_set", "part": "head", "zone": "face_front", "box_min": [-0.12, 1.50, 0.02], "box_max": [0.12, 1.72, 0.20] })).unwrap();
        assert!(zs.json["zone_verts"].as_u64().unwrap() > 20);
        let zl = engine::execute(&mut st, &json!({ "cmd": "zone_list", "part": "head" })).unwrap();
        assert!(zl.json["zones"]["face_front"]["verts"].as_u64().unwrap() > 20);
        let back_z_before = st.scene.parts["head"].mesh.positions.iter().map(|p| p.z).fold(f32::INFINITY, f32::min);
        engine::execute(&mut st, &json!({
            "cmd": "sculpt", "part": "head", "brush": "inflate", "pos": [0.0, 1.60, 0.0], "radius": 0.4, "amount": 0.02,
            "mask_zone": "face_front", "mask_feather": 1
        })).unwrap();
        let back_z_after = st.scene.parts["head"].mesh.positions.iter().map(|p| p.z).fold(f32::INFINITY, f32::min);
        assert!((back_z_after - back_z_before).abs() < 1e-4, "mask_zone must protect back of head");

        // 2) Curve-driven sculpt_curve across all 4 modes
        for mode in ["crease_clean", "tuck_inward", "muscle_ridge", "flatten_plane"] {
            let sc = engine::execute(&mut st, &json!({
                "cmd": "sculpt_curve", "part": "head", "mode": mode,
                "points": [[-0.04, 1.57, 0.145], [0.0, 1.565, 0.155], [0.04, 1.57, 0.145]],
                "width_m": 0.025, "depth_m": 0.006
            })).unwrap();
            assert_eq!(sc.json["ok"], json!(true));
            assert!(sc.json["changed_verts"].as_u64().unwrap() > 0);
        }

        // 3) Crack-free Red-Green local subdivide_zone -> verify 0 boundary/T-junction edges!
        let tris0 = st.scene.parts["head"].mesh.indices.len();
        let sz = engine::execute(&mut st, &json!({ "cmd": "subdivide_zone", "part": "head", "zone": "face_front", "levels": 1 })).unwrap();
        assert_eq!(sz.json["ok"], json!(true));
        let tris1 = st.scene.parts["head"].mesh.indices.len();
        assert!(tris1 > tris0, "subdivide_zone must increase triangle count");
        let diag = engine::execute(&mut st, &json!({ "cmd": "mesh_diagnose", "part": "head" })).unwrap();
        assert_eq!(diag.json["boundary_edges"].as_u64().unwrap(), 0, "Red-Green subdivide_zone must leave 0 T-junction/boundary edges on closed mesh!");

        // 4) Volume-preserving ARAP deformation
        let top_before = st.scene.parts["head"].mesh.bbox().max.y;
        let bot_before = st.scene.parts["head"].mesh.bbox().min.y;
        let arap = engine::execute(&mut st, &json!({
            "cmd": "deform_arap", "part": "head", "iterations": 8,
            "handles": [
                { "pos": [0.0, top_before, 0.0], "delta": [0.0, 0.05, 0.0], "radius": 0.05 },
                { "pos": [0.0, bot_before, 0.0], "fixed": true, "radius": 0.06 }
            ]
        })).unwrap();
        assert_eq!(arap.json["ok"], json!(true));
        let top_after = st.scene.parts["head"].mesh.bbox().max.y;
        let bot_after = st.scene.parts["head"].mesh.bbox().min.y;
        assert!(top_after > top_before + 0.025, "ARAP handle must pull crown up (before={top_before:.4}, after={top_after:.4})");
        assert!((bot_after - bot_before).abs() < 0.015, "ARAP anchor must keep base pinned (before={bot_before:.4}, after={bot_after:.4})");

        // 5) 2D Ortho Silhouette & Landmark Fit (fit_2d)
        let f2 = engine::execute(&mut st, &json!({
            "cmd": "fit_2d", "part": "head", "sym": "x",
            "landmarks": {
                "cheek_L": { "src": [0.14, 1.60, 0.02], "front": [0.17, 1.60], "side": [0.04, 1.60] },
                "chin":    { "src": [0.0, 1.46, 0.05], "front": [0.0, 1.44], "side": [0.06, 1.44] }
            }
        })).unwrap();
        assert_eq!(f2.json["ok"], json!(true));

        // 6) Real 2D-to-3D Texture Displacement (tex_displace with adaptive_subdiv)
        engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "head", "mode": "head_cyl" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "disp_map", "size": 128, "bg_height": 0.5 })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_circle", "name": "disp_map", "cx": 64, "cy": 64, "r": 24, "color": "#ffffff", "height": 0.95 })).unwrap();
        let td = engine::execute(&mut st, &json!({
            "cmd": "tex_displace", "part": "head", "canvas": "disp_map", "strength_m": 0.015, "adaptive_subdiv": true
        })).unwrap();
        assert_eq!(td.json["ok"], json!(true));
        assert!(td.json["max_disp_m"].as_f64().unwrap() > 0.002);

        // 7) 2D-to-3D Volume Inflation (inflate_2d_shape: polygon + bend_curve)
        let inf1 = engine::execute(&mut st, &json!({
            "cmd": "inflate_2d_shape", "name": "shield_crest", "profile": "pillow",
            "points": [[0.5, 0.08], [0.88, 0.25], [0.80, 0.72], [0.5, 0.95], [0.20, 0.72], [0.12, 0.25]],
            "size": [0.28, 0.30], "thickness_m": 0.04, "res": 36,
            "bend_curve": [[-0.14, 0.0, 0.0], [0.0, 0.0, 0.05], [0.14, 0.0, 0.0]]
        })).unwrap();
        assert_eq!(inf1.json["ok"], json!(true));
        assert!(st.scene.parts["shield_crest"].mesh.indices.len() > 200);
        assert_eq!(st.scene.parts["shield_crest"].mesh.uvs.len(), st.scene.parts["shield_crest"].mesh.positions.len());

        // 8) Hair/Fur Grooming rooted onto scalp_part
        let hg = engine::execute(&mut st, &json!({
            "cmd": "hair_groom", "name": "hair_locks", "scalp_part": "head",
            "card_count": 20, "style": "cards",
            "guides": [
                { "points": [[0.0, 1.75, 0.0], [0.0, 1.72, -0.14], [0.0, 1.48, -0.17]], "width": 0.03 },
                { "points": [[0.09, 1.72, 0.02], [0.15, 1.64, -0.05], [0.16, 1.45, -0.08]], "width": 0.03 },
                { "points": [[-0.09, 1.72, 0.02], [-0.15, 1.64, -0.05], [-0.16, 1.45, -0.08]], "width": 0.03 }
            ]
        })).unwrap();
        assert_eq!(hg.json["ok"], json!(true));
        assert!(st.scene.parts["hair_locks"].mesh.indices.len() > 100);

        // 9) Zero-clipping cloth_fit / cloth_drape
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "body_col", "kind": "icosphere", "radius": 0.20, "pos": [0.0, 0.80, 0.0], "subdiv": 3 })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "tunic", "kind": "cylinder", "radius": 0.17, "height": 0.36, "pos": [0.0, 0.80, 0.0], "sides": 24, "cap_top": false, "cap_bottom": false })).unwrap();
        let cf = engine::execute(&mut st, &json!({
            "cmd": "cloth_fit", "part": "tunic", "target": "body_col", "offset_mm": 4.0, "drape_steps": 12, "gravity": 0.008
        })).unwrap();
        assert_eq!(cf.json["ok"], json!(true));
        let min_clear_mm = cf.json["min_clearance_mm"].as_f64().unwrap();
        assert!(min_clear_mm >= 3.0, "cloth_fit must resolve intersections to >=3mm clearance (got {min_clear_mm:.2}mm)");
    }

    #[test]
    fn test_aaa_uv_guides_baking_rig_topology_pose_to_rest_and_xray() {
        let mut st = test_state("aaa_uv_rig_xray");
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "uv_rig_test" })).unwrap();

        // Build simple humanoid silhouette (torso + head + arms + legs)
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "body", "kind": "cylinder", "radius": 0.16, "height": 0.55, "pos": [0.0, 1.15, 0.0], "sides": 20, "group": "torso" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "head", "kind": "icosphere", "radius": 0.12, "pos": [0.0, 1.62, 0.0], "subdiv": 2, "group": "head" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "arm_L", "kind": "cylinder", "radius": 0.045, "height": 0.55, "pos": [0.36, 1.32, 0.0], "rot": [0, 0, 70], "group": "arms" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "arm_R", "kind": "cylinder", "radius": 0.045, "height": 0.55, "pos": [-0.36, 1.32, 0.0], "rot": [0, 0, -70], "group": "arms" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "leg_L", "kind": "cylinder", "radius": 0.06, "height": 0.85, "pos": [0.10, 0.43, 0.0], "group": "legs" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "leg_R", "kind": "cylinder", "radius": 0.06, "height": 0.85, "pos": [-0.10, 0.43, 0.0], "group": "legs" })).unwrap();

        // 1) Anatomical/Conformal/Zone-Atlas UV unwrap modes
        engine::execute(&mut st, &json!({ "cmd": "zone_set", "part": "head", "zone": "face", "box_min": [-0.12, 1.50, 0.0], "box_max": [0.12, 1.74, 0.15] })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "zone_set", "part": "head", "zone": "back_scalp", "box_min": [-0.12, 1.50, -0.15], "box_max": [0.12, 1.74, 0.0] })).unwrap();
        for mode in ["head_cyl", "lscm", "zone_atlas"] {
            let uv = engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "head", "mode": mode })).unwrap();
            assert_eq!(uv.json["ok"], json!(true));
            let uvs = &st.scene.parts["head"].mesh.uvs;
            assert_eq!(uvs.len(), st.scene.parts["head"].mesh.positions.len());
            assert!(uvs.iter().all(|u| u[0].is_finite() && u[1].is_finite()), "mode={mode} produced non-finite UVs");
        }

        // 2) Photographic UV guides (ao, curv, thickness, albedo, zones)
        engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "head", "mode": "head_cyl" })).unwrap();
        for bg in ["none", "ao", "curv", "thickness", "albedo", "zones"] {
            let g = engine::execute(&mut st, &json!({ "cmd": "tex_uv_guide", "part": "head", "background": bg, "size": 256 })).unwrap();
            assert_eq!(g.json["ok"], json!(true));
            assert!(g.png_bytes.as_ref().map(|b| b.len() > 200).unwrap_or(false), "tex_uv_guide(bg={bg}) must produce PNG");
        }

        // 3) Smart baking (bake_thickness=true) + tex_zone_mask + tex_expr(thick & zone()) + mirror_x tex_project + tex_project_multiview
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "skin_tex", "size": 128, "tile": false, "bg": "#f0c8a8" })).unwrap();
        let bm = engine::execute(&mut st, &json!({
            "cmd": "tex_bake_mesh", "name": "skin_tex", "part": "head", "ao_rays": 8, "bake_thickness": true, "padding": 4
        })).unwrap();
        assert_eq!(bm.json["ok"], json!(true));
        let zm = engine::execute(&mut st, &json!({
            "cmd": "tex_zone_mask", "name": "skin_tex", "part": "head", "zone": "face", "blur_px": 1
        })).unwrap();
        assert_eq!(zm.json["ok"], json!(true));
        let ex = engine::execute(&mut st, &json!({
            "cmd": "tex_expr", "name": "skin_tex", "channel": "albedo",
            "expr": "mix(#d89070, #f5ceb2, clamp(thick * 0.6 + zone('face') * 0.4, 0, 1))"
        })).unwrap();
        assert_eq!(ex.json["ok"], json!(true));

        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "eye_decal", "size": 64, "tile": false, "bg": "#000000", "alpha": 0.0 })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_circle", "name": "eye_decal", "cx": 42, "cy": 32, "r": 10, "color": "#2266dd", "alpha": 1.0 })).unwrap();
        let pj = engine::execute(&mut st, &json!({
            "cmd": "tex_project", "name": "skin_tex", "decal": "eye_decal", "part": "head", "view": "front", "mirror_x": true
        })).unwrap();
        assert_eq!(pj.json["ok"], json!(true));
        let mv = engine::execute(&mut st, &json!({
            "cmd": "tex_project_multiview", "name": "skin_tex", "part": "head",
            "views": [{ "decal": "eye_decal", "view": "front" }, { "decal": "eye_decal", "view": "right" }]
        })).unwrap();
        assert_eq!(mv.json["ok"], json!(true));

        // 4) Topology-mode rig_template + pose_to_rest + 2D Ortho X-Ray rig_inspect & inspect(mode='rig_xray')
        let rt = engine::execute(&mut st, &json!({ "cmd": "rig_template", "preset": "humanoid", "auto_fit": true, "fit_mode": "topology" })).unwrap();
        assert_eq!(rt.json["ok"], json!(true));
        engine::execute(&mut st, &json!({ "cmd": "rig_auto_bind", "mode": "rigid" })).unwrap();

        let ri = engine::execute(&mut st, &json!({ "cmd": "rig_inspect", "width": 720, "height": 420, "zoom_bone": "head" })).unwrap();
        assert_eq!(ri.json["ok"], json!(true));
        assert!(ri.png_bytes.as_ref().map(|b| b.len() > 1000).unwrap_or(false));
        assert!(ri.json["joints"]["head"]["surface_dist_mm"].is_number());
        let ri_mode = engine::execute(&mut st, &json!({ "cmd": "inspect", "mode": "rig_xray", "width": 640, "height": 360, "zoom_bone": "hips" })).unwrap();
        assert_eq!(ri_mode.json["ok"], json!(true));
        assert!(ri_mode.png_bytes.is_some());

        // Bake pose as rest pose!
        let arm_y_before = st.scene.parts["arm_L"].mesh.bbox().center().y;
        engine::execute(&mut st, &json!({ "cmd": "pose_set", "bone": "upper_arm_L", "rot_deg": [0.0, 0.0, -35.0] })).unwrap();
        let ptr = engine::execute(&mut st, &json!({ "cmd": "rig_apply_pose_as_rest" })).unwrap();
        assert_eq!(ptr.json["ok"], json!(true));
        assert!(st.scene.active_pose.is_empty(), "pose_to_rest must clear active_pose");
        let arm_y_after = st.scene.parts["arm_L"].mesh.bbox().center().y;
        assert!((arm_y_after - arm_y_before).abs() > 0.02, "pose_to_rest must bake arm mesh transform into rest pose");

        // 5) Lookdev Strip & Unlit inspect modes
        let ul = engine::execute(&mut st, &json!({ "cmd": "inspect", "mode": "unlit", "sheet": false, "width": 240, "height": 240 })).unwrap();
        assert!(ul.png_bytes.as_ref().map(|b| b.len() > 500).unwrap_or(false));
        let ld = engine::execute(&mut st, &json!({ "cmd": "inspect", "mode": "lookdev_strip", "width": 480, "height": 240 })).unwrap();
        assert!(ld.png_bytes.as_ref().map(|b| b.len() > 1000).unwrap_or(false));
    }

    #[test]
    fn test_aaa_and_script_audit_p0_p1_regressions() {
        let mut st = test_state("aaa_script_audit_reg");
        engine::execute(&mut st, &json!({ "cmd": "new", "name": "audit_reg" })).unwrap();

        // P0-1: UTF-8 multi-byte chars in tex_expr must return Err cleanly (never panic on char boundary!)
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "utf_t", "size": 32 })).unwrap();
        assert!(engine::execute(&mut st, &json!({ "cmd": "tex_expr", "name": "utf_t", "channel": "albedo", "expr": "1 − 0.5" })).is_err());

        // P0-2: Deeply nested & ReDoS regex patterns in docs.rs must fail fast / bound steps without stack overflow!
        let deep_rx = format!("{}{}", "(".repeat(100), ")".repeat(100));
        let d_deep = engine::execute(&mut st, &json!({ "cmd": "docs", "query": deep_rx, "regex": true })).unwrap();
        assert_eq!(d_deep.json["ok"], json!(false));
        let t_rx = std::time::Instant::now();
        let _ = engine::execute(&mut st, &json!({ "cmd": "docs", "query": "/.*.*.*ZZZZ_NO_MATCH/", "regex": true })).unwrap();
        assert!(t_rx.elapsed().as_secs_f32() < 1.0, "ReDoS regex must finish well under 1s");

        // P0-3 & P0-4 & A1 P0-1/P0-2: zones survive uv_unwrap(zone_atlas & head_cyl), decimate, subdivide, and periodic-UV subdivide_zone!
        engine::execute(&mut st, &json!({
            "cmd": "loft", "name": "periodic_tube",
            "rings": [[0.0, 0.2, 0.2], [0.4, 0.2, 0.2], [0.8, 0.15, 0.15]], "sides": 16
        })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "zone_set", "part": "periodic_tube", "zone": "upper", "y_range": [0.35, 0.85] })).unwrap();
        // subdivide_zone on a periodic-UV loft (previously panicked OOB on vert_zones!)
        let sz_p = engine::execute(&mut st, &json!({ "cmd": "subdivide_zone", "part": "periodic_tube", "zone": "upper", "levels": 1 })).unwrap();
        assert_eq!(sz_p.json["ok"], json!(true));
        // uv_unwrap(zone_atlas) must preserve valid non-OOB zones pointing strictly to upper half!
        engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "periodic_tube", "mode": "zone_atlas" })).unwrap();
        {
            let m = &st.scene.parts["periodic_tube"].mesh;
            let uz = m.zones.get("upper").expect("upper zone must survive zone_atlas unwrap");
            assert!(!uz.is_empty());
            assert!(uz.iter().all(|&vi| (vi as usize) < m.positions.len() && m.positions[vi as usize].y >= 0.30));
        }
        // Global subdivide must propagate zones to new midpoint verts (no checkerboard drop!)
        let uz_before_sub = st.scene.parts["periodic_tube"].mesh.zones["upper"].len();
        engine::execute(&mut st, &json!({ "cmd": "subdivide", "part": "periodic_tube", "levels": 1 })).unwrap();
        let uz_after_sub = st.scene.parts["periodic_tube"].mesh.zones["upper"].len();
        assert!(uz_after_sub > uz_before_sub * 2, "global subdivide must propagate zones to midpoints");
        // Decimate must remap zones with 0 OOB indices!
        engine::execute(&mut st, &json!({ "cmd": "decimate", "part": "periodic_tube", "ratio": 0.4 })).unwrap();
        {
            let m = &st.scene.parts["periodic_tube"].mesh;
            let uz = m.zones.get("upper").expect("upper zone must survive decimate");
            assert!(uz.iter().all(|&vi| (vi as usize) < m.positions.len()), "decimate must not leave OOB zone indices");
        }

        // P0-5 & P1-6: karv.include supports params={...}, intra-project ../common.py, and blocks host escape under strict_sandbox!
        let sub_dir = st.projects_dir.join("inc_sub");
        std::fs::create_dir_all(&sub_dir).unwrap();
        std::fs::write(st.projects_dir.join("shared_helper.py"), "import karv\nkarv.set_var('inc_v', karv.params.get('k', 0))\n").unwrap();
        std::fs::write(sub_dir.join("main_s.py"), "import karv\nkarv.include('../shared_helper.py', params={'k': 42})\n").unwrap();
        st.strict_sandbox = true;
        st.prefer_projects_dir = true;
        let r_inc = engine::execute(&mut st, &json!({ "cmd": "script", "path": "inc_sub/main_s.py" })).unwrap();
        assert_eq!(r_inc.json["ok"], json!(true));
        assert_eq!(st.scene.vars.get("inc_v"), Some(&json!(42)));
        // Escape attempt must fail cleanly under strict_sandbox
        assert!(engine::execute(&mut st, &json!({
            "cmd": "script", "code": "import karv\nkarv.include('../../../Windows/win.ini')\n"
        })).is_err());
        st.strict_sandbox = false;

        // P1-2: rig_bind_part(socket=..., snap=true) must succeed cleanly!
        engine::execute(&mut st, &json!({ "cmd": "rig_template", "preset": "humanoid", "auto_fit": false })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "rig_add_socket", "name": "s_hand", "bone": "hand_L" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "orb_prop", "kind": "icosphere", "radius": 0.05 })).unwrap();
        let rbp = engine::execute(&mut st, &json!({ "cmd": "rig_bind_part", "part": "orb_prop", "socket": "s_hand", "snap": true })).unwrap();
        assert_eq!(rbp.json["ok"], json!(true));

        // P1-3: stage() without karv.new() must hit cache on 2nd run!
        let st_code = "import karv\nif karv.stage('s1', key=[1]):\n    print('MISS')\n    karv.add_part('st_box', kind='box', size=[0.2,0.2,0.2])\n    karv.stage_end()\nelse:\n    print('HIT')\n";
        let sr1 = engine::execute(&mut st, &json!({ "cmd": "script", "code": st_code })).unwrap();
        let sr2 = engine::execute(&mut st, &json!({ "cmd": "script", "code": st_code })).unwrap();
        assert_eq!(sr1.json["stdout"], json!(["MISS"]));
        assert_eq!(sr2.json["stdout"], json!(["HIT"]));

        // P1-1: save() must auto-sync dirty applied textures!
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "sync_t", "size": 32, "bg": "#ff0000" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_apply", "name": "sync_t", "part": "st_box" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_fill", "name": "sync_t", "color": "#00ff00" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "save", "path": "sync_save.karv.json" })).unwrap();
        let alb_tex = st.scene.textures.get("tex:sync_t:albedo").expect("albedo must exist");
        assert!(alb_tex.rgba[1] > 200 && alb_tex.rgba[0] < 50, "save() must auto-sync dirty green canvas into scene.textures");

        // P1-8: tex_project(mirror_x=true) must stamp symmetrically on BOTH +X and -X of front face!
        engine::execute(&mut st, &json!({ "cmd": "add_part", "name": "sym_panel", "kind": "box", "size": [1.0, 1.0, 0.2], "pos": [0.0, 0.0, 0.0] })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "uv_unwrap", "part": "sym_panel", "mode": "planar_z" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "sym_dst", "size": 64, "tile": false, "bg": "#000000" })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_new", "name": "one_dot", "size": 64, "tile": false, "bg": "#000000", "alpha": 0.0 })).unwrap();
        engine::execute(&mut st, &json!({ "cmd": "tex_circle", "name": "one_dot", "cx": 48, "cy": 32, "r": 6, "color": "#00ff00", "alpha": 1.0 })).unwrap();
        engine::execute(&mut st, &json!({
            "cmd": "tex_project", "name": "sym_dst", "decal": "one_dot", "part": "sym_panel", "view": "front", "mirror_x": true
        })).unwrap();
        let dst_c = st.tex_canvases.get("sym_dst").unwrap();
        let alb = dst_c.base.albedo.data();
        let left_green = (0..32).any(|x| alb[(32 * 64 + x) * 4 + 1] > 100);
        let right_green = (32..64).any(|x| alb[(32 * 64 + x) * 4 + 1] > 100);
        assert!(left_green && right_green, "tex_project(mirror_x=true) must stamp BOTH left and right halves symmetrically");
    }
}
