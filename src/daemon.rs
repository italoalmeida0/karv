use crate::engine::execute;
use crate::scene::ProjectState;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const DEFAULT_PORT: u16 = 4729;
const MAX_HEADER_BYTES: usize = 32 * 1024;
const MAX_HEADERS: usize = 64;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

fn is_localhost_authority(raw: &str) -> bool {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s.bytes().any(|b| b.is_ascii_whitespace() || matches!(b, b'/' | b'\\' | b'@' | b'?' | b'#')) {
        return false;
    }
    let (host, port_opt) = if s.starts_with('[') {
        let Some(end) = s.find(']') else { return false; };
        let h = &s[..=end];
        let rest = &s[end + 1..];
        if rest.is_empty() {
            (h, None)
        } else if let Some(p) = rest.strip_prefix(':') {
            (h, Some(p))
        } else {
            return false;
        }
    } else if let Some((h, p)) = s.split_once(':') {
        (h, Some(p))
    } else {
        (s.as_str(), None)
    };
    if !matches!(host, "localhost" | "127.0.0.1" | "[::1]") {
        return false;
    }
    if let Some(p) = port_opt {
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) || p.parse::<u16>().is_err() {
            return false;
        }
    }
    true
}

fn is_allowed_localhost_host(raw: &str) -> bool {
    let h = raw.trim();
    !h.is_empty() && is_localhost_authority(h)
}

fn is_allowed_localhost_origin(raw: &str) -> bool {
    let o = raw.trim().to_ascii_lowercase();
    // Explicitly reject empty `Origin:` and `Origin: null` (emitted by sandboxed cross-site iframes!)
    if o.is_empty() || o == "null" { return false; }
    let Some(rest) = o.strip_prefix("http://").or_else(|| o.strip_prefix("https://")) else {
        return false;
    };
    is_localhost_authority(rest)
}

/// Read raw HTTP/1.1 header block up to `\r\n\r\n` with a hard 32 KB byte cap and single 10s wall-clock deadline!
/// Never stops early on non-UTF-8 bytes or premature EOF (closes header-skipping bypasses & slowloris DoS).
fn read_http_header_block(reader: &mut BufReader<TcpStream>) -> Result<Vec<u8>, (u16, &'static str)> {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut head = Vec::with_capacity(512);
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err((408, r#"{"ok":false,"error":"request header timeout"}"#));
        }
        let rem = deadline.saturating_duration_since(now).max(Duration::from_millis(50));
        let _ = reader.get_ref().set_read_timeout(Some(rem));
        let buf = match reader.fill_buf() {
            Ok(b) if b.is_empty() => return Err((400, r#"{"ok":false,"error":"incomplete HTTP request headers"}"#)),
            Ok(b) => b,
            Err(_) => return Err((400, r#"{"ok":false,"error":"failed reading HTTP request headers"}"#)),
        };
        let search_start = head.len().saturating_sub(3);
        let avail = buf.len();
        if head.len() + avail > MAX_HEADER_BYTES {
            let take = MAX_HEADER_BYTES - head.len();
            head.extend_from_slice(&buf[..take]);
            reader.consume(take);
            if let Some(pos) = find_crlfcrlf(&head[search_start..]) {
                let end = search_start + pos + 4;
                head.truncate(end);
                return Ok(head);
            }
            return Err((431, r#"{"ok":false,"error":"request headers too large (max 32 KB)"}"#));
        }
        head.extend_from_slice(buf);
        if let Some(pos) = find_crlfcrlf(&head[search_start..]) {
            let end = search_start + pos + 4;
            let consumed_from_buf = avail - (head.len() - end);
            reader.consume(consumed_from_buf);
            head.truncate(end);
            return Ok(head);
        }
        reader.consume(avail);
    }
}

fn find_crlfcrlf(b: &[u8]) -> Option<usize> {
    b.windows(4).position(|w| w == b"\r\n\r\n")
}

fn is_cors_simple_content_type(raw: &str) -> bool {
    let ct = raw.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    matches!(ct.as_str(), "text/plain" | "application/x-www-form-urlencoded" | "multipart/form-data")
}

/// Drain up to 64 KB of already-buffered/in-flight request body (with a 25ms cap so header-only
/// probes NEVER stall!) so Windows TCP clients cleanly read HTTP 403/415 JSON bodies without WinError 10054.
fn drain_request_body(reader: &mut BufReader<TcpStream>, content_len: usize) {
    if content_len == 0 {
        return;
    }
    let _ = reader.get_ref().set_read_timeout(Some(Duration::from_millis(25)));
    let mut rem = content_len.min(64 * 1024);
    let mut sink = [0u8; 4096];
    while rem > 0 {
        let take = rem.min(sink.len());
        match reader.read(&mut sink[..take]) {
            Ok(0) | Err(_) => break,
            Ok(n) => rem = rem.saturating_sub(n),
        }
    }
    let _ = reader.get_ref().set_read_timeout(Some(Duration::from_secs(10)));
}

/// Lightweight persistent single-threaded HTTP/1.1 localhost server.
/// Keeps scene, undo stack, snapshots, and reference image warm in RAM with <5 MB overhead!
pub fn run_daemon(port: u16, projects_dir: PathBuf, default_project: &str, strict_sandbox: bool) -> Result<(), String> {
    let host = std::env::var("KARV_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
    let mut state = ProjectState::new(default_project, projects_dir);
    state.prefer_projects_dir = true;
    state.strict_sandbox = strict_sandbox;
    eprintln!("karv daemon listening on http://{addr} (project: {})", state.scene.name);

    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

        let mut reader = BufReader::new(match stream.try_clone() {
            Ok(s) => s,
            Err(_) => continue,
        });
        let head_bytes = match read_http_header_block(&mut reader) {
            Ok(b) => b,
            Err((code, msg)) => {
                write_http(&mut stream, code, "application/json", msg.as_bytes());
                continue;
            }
        };
        let Ok(head_str) = std::str::from_utf8(&head_bytes) else {
            write_http(&mut stream, 400, "application/json", br#"{"ok":false,"error":"invalid non-UTF-8 HTTP headers"}"#);
            continue;
        };
        let mut lines = head_str.split("\r\n");
        let req_line = lines.next().unwrap_or("");
        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap_or("");
        let path = parts.next().unwrap_or("/");
        let http_ver = parts.next().unwrap_or("");
        if method.is_empty() || !path.starts_with('/') || !http_ver.starts_with("HTTP/") {
            write_http(&mut stream, 400, "application/json", br#"{"ok":false,"error":"malformed HTTP request line"}"#);
            continue;
        }

        let mut content_len_opt: Option<usize> = None;
        let mut host_hdr: Option<String> = None;
        let mut origin_hdr: Option<String> = None;
        let mut content_type_hdr: Option<String> = None;
        let mut sec_fetch_site_hdr: Option<String> = None;
        let mut header_err: Option<(u16, &'static str)> = None;
        let mut hdr_count = 0usize;
        for hline in lines {
            if hline.is_empty() {
                break;
            }
            hdr_count += 1;
            if hdr_count > MAX_HEADERS {
                header_err = Some((431, r#"{"ok":false,"error":"too many HTTP headers"}"#));
                break;
            }
            let Some((k_raw, v_raw)) = hline.split_once(':') else {
                header_err = Some((400, r#"{"ok":false,"error":"malformed HTTP header line"}"#));
                break;
            };
            let k = k_raw.trim().to_ascii_lowercase();
            let v = v_raw.trim();
            match k.as_str() {
                "transfer-encoding" => {
                    header_err = Some((501, r#"{"ok":false,"error":"Transfer-Encoding is not supported; send Content-Length"}"#));
                    break;
                }
                "content-length" => {
                    if content_len_opt.is_some() {
                        header_err = Some((400, r#"{"ok":false,"error":"duplicate Content-Length header"}"#));
                        break;
                    }
                    if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                        header_err = Some((400, r#"{"ok":false,"error":"invalid Content-Length header"}"#));
                        break;
                    }
                    match v.parse::<usize>() {
                        Ok(n) if n <= MAX_BODY_BYTES => content_len_opt = Some(n),
                        _ => {
                            header_err = Some((413, r#"{"ok":false,"error":"payload too large (max 16 MB)"}"#));
                            break;
                        }
                    }
                }
                "host" => {
                    if host_hdr.is_some() {
                        header_err = Some((400, r#"{"ok":false,"error":"duplicate Host header"}"#));
                        break;
                    }
                    host_hdr = Some(v.to_string());
                }
                "origin" => {
                    if origin_hdr.is_some() {
                        header_err = Some((400, r#"{"ok":false,"error":"duplicate Origin header"}"#));
                        break;
                    }
                    origin_hdr = Some(v.to_string());
                }
                "content-type" => {
                    if content_type_hdr.is_some() {
                        header_err = Some((400, r#"{"ok":false,"error":"duplicate Content-Type header"}"#));
                        break;
                    }
                    content_type_hdr = Some(v.to_string());
                }
                "sec-fetch-site" => {
                    if sec_fetch_site_hdr.is_some() {
                        header_err = Some((400, r#"{"ok":false,"error":"duplicate Sec-Fetch-Site header"}"#));
                        break;
                    }
                    sec_fetch_site_hdr = Some(v.to_ascii_lowercase());
                }
                _ => {}
            }
        }
        if let Some((code, msg)) = header_err {
            write_http(&mut stream, code, "application/json", msg.as_bytes());
            continue;
        }
        let content_len = content_len_opt.unwrap_or(0);

        let Some(ref h) = host_hdr else {
            drain_request_body(&mut reader, content_len);
            write_http(&mut stream, 400, "application/json", br#"{"ok":false,"error":"missing required Host header"}"#);
            continue;
        };
        if !is_allowed_localhost_host(h) {
            drain_request_body(&mut reader, content_len);
            write_http(&mut stream, 403, "application/json", br#"{"ok":false,"error":"forbidden Host header (localhost only)"}"#);
            continue;
        }
        if let Some(ref o) = origin_hdr {
            if !is_allowed_localhost_origin(o) {
                drain_request_body(&mut reader, content_len);
                write_http(&mut stream, 403, "application/json", br#"{"ok":false,"error":"forbidden Origin header (localhost only)"}"#);
                continue;
            }
        }
        if let Some(ref sfs) = sec_fetch_site_hdr {
            if sfs == "cross-site" && (method == "POST" || path == "/stop" || path == "/shutdown") {
                drain_request_body(&mut reader, content_len);
                write_http(&mut stream, 403, "application/json", br#"{"ok":false,"error":"forbidden cross-site request (Sec-Fetch-Site: cross-site)"}"#);
                continue;
            }
        }
        // Reject browser CORS-simple preflightless Content-Types on mutating endpoints (blocks no-cors CSRF!)
        if method == "POST" {
            if let Some(ref ct) = content_type_hdr {
                if is_cors_simple_content_type(ct) {
                    drain_request_body(&mut reader, content_len);
                    write_http(&mut stream, 415, "application/json", br#"{"ok":false,"error":"unsupported Content-Type; use application/json"}"#);
                    continue;
                }
            }
        }

        let _ = reader.get_ref().set_read_timeout(Some(Duration::from_secs(15)));
        let mut body = vec![0u8; content_len];
        if content_len > 0 {
            if reader.read_exact(&mut body).is_err() {
                write_http(&mut stream, 400, "application/json", br#"{"ok":false,"error":"incomplete body"}"#);
                continue;
            }
        }

        if path == "/health" || (method == "GET" && path == "/status") {
            let resp = json!({
                "ok": true,
                "daemon": "karv",
                "project": state.scene.name,
                "projects_dir": state.projects_dir.display().to_string(),
                "strict_sandbox": state.strict_sandbox,
                "revision": state.scene.revision,
                "verts": state.scene.total_verts(),
                "tris": state.scene.total_tris(),
                "undo_depth": state.undo_stack.len(),
            });
            write_http(&mut stream, 200, "application/json", resp.to_string().as_bytes());
            continue;
        }

        if path == "/shutdown" || path == "/stop" {
            if method != "POST" {
                let resp = json!({ "ok": false, "error": format!("method '{method}' not allowed on {path}; use POST") });
                write_http(&mut stream, 405, "application/json", resp.to_string().as_bytes());
                continue;
            }
            let resp = json!({ "ok": true, "stopping": true });
            write_http(&mut stream, 200, "application/json", resp.to_string().as_bytes());
            break;
        }

        if method == "GET" && path == "/" {
            let resp = json!({
                "ok": true,
                "daemon": "karv",
                "version": env!("CARGO_PKG_VERSION"),
                "endpoints": ["GET /health", "GET /status", "POST /exec", "POST /stop"],
            });
            write_http(&mut stream, 200, "application/json", resp.to_string().as_bytes());
            continue;
        }

        if path == "/exec" || path == "/" {
            if method != "POST" {
                let resp = json!({ "ok": false, "error": format!("method '{method}' not allowed on {path}; use POST with JSON body") });
                write_http(&mut stream, 405, "application/json", resp.to_string().as_bytes());
                continue;
            }
            let cmd: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    let resp = json!({ "ok": false, "error": format!("invalid json: {e}") });
                    write_http(&mut stream, 400, "application/json", resp.to_string().as_bytes());
                    continue;
                }
            };
            let has_cmd = cmd.as_object().and_then(|o| o.get("cmd").or_else(|| o.get("action"))).and_then(|v| v.as_str()).map(|s| !s.trim().is_empty()).unwrap_or(false);
            if !has_cmd {
                let resp = json!({ "ok": false, "error": "request body must be a JSON object with a non-empty 'cmd' string" });
                write_http(&mut stream, 400, "application/json", resp.to_string().as_bytes());
                continue;
            }
            let want_raw_png = cmd.get("raw_png").and_then(|v| v.as_bool()).unwrap_or(false);
            match execute(&mut state, &cmd) {
                Ok(res) => {
                    if want_raw_png {
                        if let Some(png) = res.png_bytes {
                            write_http(&mut stream, 200, "image/png", &png);
                            continue;
                        }
                    }
                    let txt = res.json.to_string();
                    write_http(&mut stream, 200, "application/json", txt.as_bytes());
                }
                Err(e) => {
                    let resp = json!({ "ok": false, "error": e });
                    write_http(&mut stream, 400, "application/json", resp.to_string().as_bytes());
                }
            }
            continue;
        }

        write_http(&mut stream, 404, "application/json", br#"{"ok":false,"error":"not found"}"#);
    }
    Ok(())
}

fn write_http(stream: &mut TcpStream, status: u16, ctype: &str, body: &[u8]) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        _ => "Error",
    };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

pub fn send_request(port: u16, path: &str, json_body: Option<&Value>) -> Result<(u16, String), String> {
    let addr = format!("127.0.0.1:{port}");
    let mut stream = TcpStream::connect_timeout(&addr.parse().unwrap(), Duration::from_millis(800))
        .map_err(|e| format!("cannot connect to karv daemon on {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(1800)));
    let payload = json_body.map(|v| v.to_string()).unwrap_or_default();
    let method = if json_body.is_some() { "POST" } else { "GET" };
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).map_err(|e| e.to_string())?;
    let split = buf.windows(4).position(|w| w == b"\r\n\r\n").unwrap_or(buf.len());
    let head = String::from_utf8_lossy(&buf[..split]);
    let body_bytes = if split + 4 <= buf.len() { &buf[split + 4..] } else { &[] };
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(500);
    let body = String::from_utf8(body_bytes.to_vec())
        .unwrap_or_else(|_| format!("{{\"ok\":true,\"binary_bytes\":{}}}", body_bytes.len()));
    Ok((status, body))
}

pub fn ensure_daemon_running(port: u16, projects_dir: Option<&Path>, strict_sandbox: bool) -> Result<(), String> {
    if let Ok((status, body)) = send_request(port, "/health", None) {
        if status != 200 {
            return Err(format!(
                "port {port} is occupied by another HTTP service (GET /health returned HTTP {status}); use --port or KARV_PORT"
            ));
        }
        if let Ok(v) = serde_json::from_str::<Value>(&body) {
            let daemon_name = v.get("daemon").and_then(|x| x.as_str()).unwrap_or("");
            if daemon_name != "karv" {
                return Err(format!(
                    "port {port} is occupied by another service ('{}') instead of karv daemon; use --port or KARV_PORT",
                    if daemon_name.is_empty() { "unknown" } else { daemon_name }
                ));
            }
            let run_sb = v.get("strict_sandbox").and_then(|x| x.as_bool()).unwrap_or(false);
            if strict_sandbox && !run_sb {
                return Err(format!("running daemon on port {port} does not have --sandbox enabled; stop it or use another --port"));
            }
            if let Some(req_dir) = projects_dir {
                let run_dir = v.get("projects_dir").and_then(|x| x.as_str()).unwrap_or("");
                let req_norm = req_dir.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
                let run_norm = run_dir.replace('\\', "/").to_ascii_lowercase();
                if !run_norm.is_empty() && req_norm.trim_end_matches('/') != run_norm.trim_end_matches('/') {
                    return Err(format!("running daemon on port {port} uses projects_dir '{run_dir}' instead of '{}'; stop it or use another --port", req_dir.display()));
                }
            }
            return Ok(());
        }
        return Err(format!("port {port} responded to /health with non-karv payload; use --port or KARV_PORT"));
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut cmd = std::process::Command::new(exe);
    cmd.args(["serve", "--port", &port.to_string()]);
    if let Some(dir) = projects_dir {
        cmd.arg("--projects-dir").arg(dir);
    }
    if strict_sandbox {
        cmd.arg("--sandbox");
    }
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        const HANDLE_FLAG_INHERIT: u32 = 0x00000001;
        const STD_HANDLES: [u32; 3] = [(-10i32) as u32, (-11i32) as u32, (-12i32) as u32];
        unsafe extern "system" {
            fn GetStdHandle(n_std_handle: u32) -> *mut core::ffi::c_void;
            fn GetHandleInformation(h_object: *mut core::ffi::c_void, lpdw_flags: *mut u32) -> i32;
            fn SetHandleInformation(h_object: *mut core::ffi::c_void, dw_mask: u32, dw_flags: u32) -> i32;
        }
        cmd.creation_flags(CREATE_NO_WINDOW);
        // Temporarily clear HANDLE_FLAG_INHERIT on parent's std pipe handles so the background daemon
        // NEVER keeps a caller's captured stdout/stderr pipe open waiting for EOF!
        let mut saved: [(*mut core::ffi::c_void, u32); 3] = [(core::ptr::null_mut(), 0); 3];
        unsafe {
            for (i, &sh) in STD_HANDLES.iter().enumerate() {
                let h = GetStdHandle(sh);
                let mut flags = 0u32;
                if !h.is_null() && GetHandleInformation(h, &mut flags) != 0 && (flags & HANDLE_FLAG_INHERIT) != 0 {
                    SetHandleInformation(h, HANDLE_FLAG_INHERIT, 0);
                    saved[i] = (h, flags);
                }
            }
        }
        let spawn_res = cmd.spawn();
        unsafe {
            for &(h, flags) in &saved {
                if !h.is_null() {
                    SetHandleInformation(h, HANDLE_FLAG_INHERIT, flags & HANDLE_FLAG_INHERIT);
                }
            }
        }
        spawn_res.map_err(|e| format!("failed to spawn karv daemon: {e}"))?;
    }
    #[cfg(not(windows))]
    {
        cmd.spawn().map_err(|e| format!("failed to spawn karv daemon: {e}"))?;
    }
    for _ in 0..40 {
        std::thread::sleep(Duration::from_millis(40));
        if let Ok((200, body)) = send_request(port, "/health", None) {
            if let Ok(v) = serde_json::from_str::<Value>(&body) {
                if v.get("daemon").and_then(|x| x.as_str()) == Some("karv") {
                    return Ok(());
                }
            }
        }
    }
    Err("timed out waiting for karv daemon to start".into())
}
