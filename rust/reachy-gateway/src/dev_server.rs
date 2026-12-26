use crate::config::DevInterfaceConfig;
use crate::dev_tools::{
    dev_diagnostics, dev_edit_file, dev_git_status, dev_list_files, dev_profiles_list,
    dev_read_file, dev_run_tests, dev_search_code, dispatch_dev_command, ToolErr,
};
use axum::extract::{ConnectInfo, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use subtle::ConstantTimeEq;

const WEB_UI_HTML: &str = include_str!("web_ui.html");

#[derive(Clone)]
pub struct DevState {
    pub config: DevInterfaceConfig,
    pub token: String,
    pub root: PathBuf,
    pub http: reqwest::Client,
}

fn is_authorized(
    addr: &SocketAddr,
    headers: &HeaderMap,
    query: &HashMap<String, String>,
    expected_token: &str,
) -> bool {
    if addr.ip().is_loopback() {
        return true;
    }
    let provided = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
        .map(str::trim)
        .or_else(|| {
            headers
                .get("X-Reachy-Token")
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
        })
        .or_else(|| query.get("token").map(|s| s.trim()))
        .unwrap_or("");
    if provided.is_empty() || expected_token.is_empty() {
        return false;
    }
    provided.as_bytes().ct_eq(expected_token.as_bytes()).into()
}

fn err_response(err: ToolErr) -> Response {
    match err {
        ToolErr::Forbidden(msg) => (StatusCode::FORBIDDEN, Json(json!({"error": msg}))).into_response(),
        ToolErr::BadRequest(msg) => (StatusCode::BAD_REQUEST, Json(json!({"error": msg}))).into_response(),
        ToolErr::Internal(msg) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": msg}))).into_response(),
    }
}

fn mcp_tools_catalog(config: &DevInterfaceConfig) -> Value {
    let mut tools = vec![
        json!({
            "name": "reachy_diagnostics",
            "description": "Inspect live Reachy daemon, router, CPU/RAM, processes, camera freshness, and runtime state.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false}
        }),
        json!({
            "name": "reachy_list_files",
            "description": "List allowed source, test, script, doc, or log files inside the Reachy workspace.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "default": "app"},
                    "pattern": {"type": "string", "default": "*"}
                }
            }
        }),
        json!({
            "name": "reachy_read_file",
            "description": "Read a line range from an allowed Reachy source or log file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 160}
                },
                "required": ["path"]
            }
        }),
        json!({
            "name": "reachy_search_code",
            "description": "Search code in the Reachy workspace by regex or keyword.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "subdir": {"type": "string", "default": "app"}
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "reachy_git_status",
            "description": "Inspect git branch status and recent commits in D:\\ReachyAI.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false}
        }),
        json!({
            "name": "reachy_run_tests",
            "description": "Run the unittest suite in D:\\ReachyAI\\tests.",
            "inputSchema": {
                "type": "object",
                "properties": {"pattern": {"type": "string", "default": ""}}
            }
        }),
        json!({
            "name": "reachy_profiles_list",
            "description": "List enrolled household profiles with face/voice template counts (no raw biometrics).",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false}
        }),
    ];
    if config.allow_code_edit {
        tools.push(json!({
            "name": "reachy_edit_file",
            "description": "Replace an exact text block inside an allowed source/script/test/doc file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"}
                },
                "required": ["path", "target", "replacement"]
            }
        }));
    }
    if config.allow_remote_control {
        tools.push(json!({
            "name": "reachy_send_command",
            "description": "Send a remote command to the live Reachy agent: say, ask, stop_speech, wake, or sleep.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["say", "ask", "stop_speech", "wake", "sleep"]},
                    "text": {"type": "string", "default": ""}
                },
                "required": ["action"]
            }
        }));
    }
    Value::Array(tools)
}

async fn execute_mcp_tool(name: &str, args: &Value, state: &DevState) -> Result<Value, ToolErr> {
    let root = state.root.clone();
    match name {
        "reachy_diagnostics" => Ok(dev_diagnostics(&state.root, &state.http).await),
        "reachy_list_files" => {
            let subdir = args.get("subdir").and_then(Value::as_str).unwrap_or("app").to_string();
            let pattern = args.get("pattern").and_then(Value::as_str).unwrap_or("*").to_string();
            tokio::task::spawn_blocking(move || dev_list_files(&subdir, &pattern, 120, &root))
                .await
                .map_err(|e| ToolErr::Internal(e.to_string()))?
        }
        "reachy_read_file" => {
            let path = args.get("path").and_then(Value::as_str).unwrap_or("").to_string();
            let start = args.get("start_line").and_then(Value::as_u64).unwrap_or(1) as usize;
            let end = args.get("end_line").and_then(Value::as_u64).unwrap_or(160) as usize;
            tokio::task::spawn_blocking(move || dev_read_file(&path, start, end, &root))
                .await
                .map_err(|e| ToolErr::Internal(e.to_string()))?
        }
        "reachy_search_code" => {
            let query = args.get("query").and_then(Value::as_str).unwrap_or("").to_string();
            let subdir = args.get("subdir").and_then(Value::as_str).unwrap_or("app").to_string();
            tokio::task::spawn_blocking(move || dev_search_code(&query, &subdir, 40, &root))
                .await
                .map_err(|e| ToolErr::Internal(e.to_string()))?
        }
        "reachy_git_status" => tokio::task::spawn_blocking(move || dev_git_status(&root))
            .await
            .map_err(|e| ToolErr::Internal(e.to_string()))?,
        "reachy_run_tests" => {
            let pattern = args.get("pattern").and_then(Value::as_str).unwrap_or("").to_string();
            tokio::task::spawn_blocking(move || dev_run_tests(&pattern, &root))
                .await
                .map_err(|e| ToolErr::Internal(e.to_string()))?
        }
        "reachy_profiles_list" => tokio::task::spawn_blocking(move || dev_profiles_list(&root))
            .await
            .map_err(|e| ToolErr::Internal(e.to_string()))?,
        "reachy_edit_file" => {
            let path = args.get("path").and_then(Value::as_str).unwrap_or("").to_string();
            let target = args.get("target").and_then(Value::as_str).unwrap_or("").to_string();
            let replacement = args
                .get("replacement")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let allow = state.config.allow_code_edit;
            tokio::task::spawn_blocking(move || {
                dev_edit_file(&path, &target, &replacement, allow, &root)
            })
            .await
            .map_err(|e| ToolErr::Internal(e.to_string()))?
        }
        "reachy_send_command" => {
            if !state.config.allow_remote_control {
                return Err(ToolErr::Forbidden(
                    "远程控制已被 dev_interface.allow_remote_control 禁用".into(),
                ));
            }
            let action = args.get("action").and_then(Value::as_str).unwrap_or("");
            let text = args.get("text").and_then(Value::as_str).unwrap_or("");
            dispatch_dev_command(action, text, &state.root, 12.0).await
        }
        _ => Err(ToolErr::BadRequest(format!("未知 MCP 工具：{name}"))),
    }
}

pub fn build_dev_router(state: DevState) -> Router {
    Router::new()
        .route("/", get(|| async { Html(WEB_UI_HTML) }))
        .route("/index.html", get(|| async { Html(WEB_UI_HTML) }))
        .route("/dev/diagnostics", get(get_diagnostics))
        .route("/dev/state", get(get_state))
        .route("/dev/camera.jpg", get(get_camera))
        .route("/dev/files", get(get_files))
        .route("/dev/file", get(get_file))
        .route("/dev/search", get(get_search))
        .route("/dev/git", get(get_git))
        .route("/dev/tests", post(post_tests))
        .route("/dev/edit", post(post_edit))
        .route("/dev/command", post(post_command))
        .route("/mcp", post(post_mcp))
        .with_state(state)
}

fn check_auth(
    addr: &SocketAddr,
    headers: &HeaderMap,
    query: &HashMap<String, String>,
    state: &DevState,
) -> Result<(), Response> {
    if is_authorized(addr, headers, query, &state.token) {
        Ok(())
    } else {
        Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "unauthorized; Bearer token required"})),
        )
            .into_response())
    }
}

async fn get_diagnostics(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    State(state): State<DevState>,
) -> Response {
    if let Err(r) = check_auth(&addr, &headers, &q, &state) {
        return r;
    }
    Json(dev_diagnostics(&state.root, &state.http).await).into_response()
}

async fn get_state(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    State(state): State<DevState>,
) -> Response {
    if let Err(r) = check_auth(&addr, &headers, &q, &state) {
        return r;
    }
    let state_path = state.root.join("data").join("runtime-state.json");
    let data = fs::read_to_string(&state_path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .unwrap_or_else(|| json!({"status": "offline", "messages": []}));
    Json(data).into_response()
}

async fn get_camera(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    State(state): State<DevState>,
) -> Response {
    if let Err(r) = check_auth(&addr, &headers, &q, &state) {
        return r;
    }
    let cam_path = state.root.join("data").join("live-camera.jpg");
    match fs::read(&cam_path) {
        Ok(raw) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "image/jpeg"),
                (header::CACHE_CONTROL, "no-store"),
            ],
            raw,
        )
            .into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "camera frame unavailable").into_response(),
    }
}

async fn get_files(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    State(state): State<DevState>,
) -> Response {
    if let Err(r) = check_auth(&addr, &headers, &q, &state) {
        return r;
    }
    let subdir = q.get("subdir").cloned().unwrap_or_else(|| ".".into());
    let pattern = q.get("pattern").cloned().unwrap_or_else(|| "*".into());
    let root = state.root.clone();
    match tokio::task::spawn_blocking(move || dev_list_files(&subdir, &pattern, 120, &root)).await {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => err_response(e),
        Err(e) => err_response(ToolErr::Internal(e.to_string())),
    }
}

async fn get_file(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    State(state): State<DevState>,
) -> Response {
    if let Err(r) = check_auth(&addr, &headers, &q, &state) {
        return r;
    }
    let path = q.get("path").cloned().unwrap_or_default();
    let start = q.get("start_line").and_then(|s| s.parse().ok()).unwrap_or(1);
    let end = q.get("end_line").and_then(|s| s.parse().ok()).unwrap_or(160);
    let root = state.root.clone();
    match tokio::task::spawn_blocking(move || dev_read_file(&path, start, end, &root)).await {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => err_response(e),
        Err(e) => err_response(ToolErr::Internal(e.to_string())),
    }
}

async fn get_search(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    State(state): State<DevState>,
) -> Response {
    if let Err(r) = check_auth(&addr, &headers, &q, &state) {
        return r;
    }
    let query = q.get("q").cloned().unwrap_or_default();
    let subdir = q.get("subdir").cloned().unwrap_or_else(|| "app".into());
    let root = state.root.clone();
    match tokio::task::spawn_blocking(move || dev_search_code(&query, &subdir, 40, &root)).await {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => err_response(e),
        Err(e) => err_response(ToolErr::Internal(e.to_string())),
    }
}

async fn get_git(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    State(state): State<DevState>,
) -> Response {
    if let Err(r) = check_auth(&addr, &headers, &q, &state) {
        return r;
    }
    let root = state.root.clone();
    match tokio::task::spawn_blocking(move || dev_git_status(&root)).await {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => err_response(e),
        Err(e) => err_response(ToolErr::Internal(e.to_string())),
    }
}

async fn post_tests(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    State(state): State<DevState>,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(r) = check_auth(&addr, &headers, &q, &state) {
        return r;
    }
    let pattern = payload
        .get("pattern")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let root = state.root.clone();
    match tokio::task::spawn_blocking(move || dev_run_tests(&pattern, &root)).await {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => err_response(e),
        Err(e) => err_response(ToolErr::Internal(e.to_string())),
    }
}

async fn post_edit(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    State(state): State<DevState>,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(r) = check_auth(&addr, &headers, &q, &state) {
        return r;
    }
    let path = payload.get("path").and_then(Value::as_str).unwrap_or("").to_string();
    let target = payload.get("target").and_then(Value::as_str).unwrap_or("").to_string();
    let replacement = payload
        .get("replacement")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let allow = state.config.allow_code_edit;
    let root = state.root.clone();
    match tokio::task::spawn_blocking(move || {
        dev_edit_file(&path, &target, &replacement, allow, &root)
    })
    .await
    {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => err_response(e),
        Err(e) => err_response(ToolErr::Internal(e.to_string())),
    }
}

async fn post_command(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    State(state): State<DevState>,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(r) = check_auth(&addr, &headers, &q, &state) {
        return r;
    }
    if !state.config.allow_remote_control {
        return err_response(ToolErr::Forbidden("远程控制已被禁用".into()));
    }
    let action = payload.get("action").and_then(Value::as_str).unwrap_or("");
    let text = payload.get("text").and_then(Value::as_str).unwrap_or("");
    match dispatch_dev_command(action, text, &state.root, 12.0).await {
        Ok(val) => Json(val).into_response(),
        Err(e) => err_response(e),
    }
}

async fn post_mcp(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    State(state): State<DevState>,
    Json(rpc): Json<Value>,
) -> Response {
    if let Err(r) = check_auth(&addr, &headers, &q, &state) {
        return r;
    }
    let rpc_id = rpc.get("id").cloned().unwrap_or(Value::Null);
    let method = rpc.get("method").and_then(Value::as_str).unwrap_or("");
    let params = rpc.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "initialize" => Json(json!({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "reachy-ai-dev-rust", "version": "1.0.0"}
            }
        }))
        .into_response(),
        "notifications/initialized" => StatusCode::ACCEPTED.into_response(),
        "ping" => Json(json!({"jsonrpc": "2.0", "id": rpc_id, "result": {}})).into_response(),
        "tools/list" => Json(json!({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {"tools": mcp_tools_catalog(&state.config)}
        }))
        .into_response(),
        "tools/call" => {
            let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let tool_args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match execute_mcp_tool(tool_name, &tool_args, &state).await {
                Ok(result) => Json(json!({
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "content": [{
                            "type": "text",
                            "text": serde_json::to_string_pretty(&result).unwrap_or_default()
                        }],
                        "isError": false
                    }
                }))
                .into_response(),
                Err(exc) => Json(json!({
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "content": [{"type": "text", "text": exc.to_string()}],
                        "isError": true
                    }
                }))
                .into_response(),
            }
        }
        _ => Json(json!({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32601, "message": format!("Method not found: {method}")}
        }))
        .into_response(),
    }
}
