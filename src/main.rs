#![recursion_limit = "512"]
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
            let topic_flag = get_flag(&args, "--topic");
            let arg = topic_flag.or_else(|| args.get(2).map(|s| s.as_str()).filter(|s| !s.starts_with('-')));
            let q = get_flag(&args, "--query");
            let c = get_flag(&args, "--cmd");
            let v = if q.is_some() || c.is_some() {
                docs::query_docs(None, q, c)
            } else {
                docs::query_docs(arg, None, None)
            };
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
            let path = args.get(2).cloned().unwrap_or_default();
            if path.is_empty() {
                Err("usage: karv run <script.py|script.json|script.karv> [--local]".into())
            } else {
                run_script_file(port, &path, is_local, projects_dir, local_enforce_dir, strict_sandbox)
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

fn run_script_file(port: u16, path: &str, local: bool, projects_dir: PathBuf, enforce_dir: bool, strict_sandbox: bool) -> Result<(), String> {
    let (text, from_stdin) = if path == "-" {
        use std::io::Read;
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf).map_err(|e| format!("failed to read stdin: {e}"))?;
        (buf, true)
    } else {
        (std::fs::read_to_string(path).map_err(|e| format!("failed to read {path}: {e}"))?, false)
    };
    let trimmed = text.trim();
    // Skip leading blank / `#` / `//` comment lines when sniffing stdin JSONL vs Python!
    let first_code_line = text
        .lines()
        .map(|l| l.trim())
        .find(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("//"))
        .unwrap_or("");
    let is_py = path.to_ascii_lowercase().ends_with(".py")
        || (from_stdin && !first_code_line.starts_with('[') && !first_code_line.starts_with('{'));
    if is_py {
        let payload = json!({ "cmd": "script", "code": text });
        return if local {
            let mut state = scene::ProjectState::new("script", projects_dir);
            state.prefer_projects_dir = enforce_dir;
            state.strict_sandbox = strict_sandbox;
            let res = engine::execute(&mut state, &payload)?;
            println!("{}", serde_json::to_string_pretty(&res.json).unwrap_or_default());
            Ok(())
        } else {
            call_daemon(port, &payload)
        };
    }
    let batch_payload = if trimmed.starts_with('[') {
        let cmds: Value = serde_json::from_str(trimmed).map_err(|e| format!("invalid JSON array: {e}"))?;
        json!({ "cmd": "batch", "commands": cmds, "atomic": true })
    } else if trimmed.starts_with('{') && serde_json::from_str::<Value>(trimmed).is_ok() {
        serde_json::from_str(trimmed).map_err(|e| format!("invalid JSON object: {e}"))?
    } else {
        // JSONL / .karv line-by-line JSON commands (lines starting with # or // are ignored)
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
        json!({ "cmd": "batch", "commands": cmds, "atomic": true })
    };

    if local {
        let mut state = scene::ProjectState::new("script", projects_dir);
        state.prefer_projects_dir = enforce_dir;
        state.strict_sandbox = strict_sandbox;
        let res = engine::execute(&mut state, &batch_payload)?;
        println!("{}", serde_json::to_string_pretty(&res.json).unwrap_or_default());
        Ok(())
    } else {
        call_daemon(port, &batch_payload)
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
