use glob_match::glob_match;
use regex::RegexBuilder;
use serde_json::{json, Value};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use sysinfo::System;
use walkdir::WalkDir;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const READ_ALLOWED_ROOTS: &[&str] = &["app", "scripts", "tests", "docs", "logs", "rust"];
const WRITE_ALLOWED_ROOTS: &[&str] = &["app", "scripts", "tests", "docs", "rust"];
const READ_ALLOWED_ROOT_FILES: &[&str] = &["README.md", "requirements-speech.txt", ".gitignore"];
const BLOCKED_PARTS: &[&str] = &[
    ".git",
    ".venv",
    "__pycache__",
    "models",
    "runtime",
    "cache",
    "dist",
    "dist-staging",
    "build",
    "target",
    "data",
    "official",
    "vendor",
];

#[derive(Debug)]
pub enum ToolErr {
    Forbidden(String),
    BadRequest(String),
    Internal(String),
}

impl std::fmt::Display for ToolErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ToolErr::Forbidden(s) | ToolErr::BadRequest(s) | ToolErr::Internal(s) => write!(f, "{s}"),
        }
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn canonical_or_lexical(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| normalize_lexical(path))
}

fn strip_verbatims(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        path.to_path_buf()
    }
}

pub fn resolve_workspace_path(
    rel_path: &str,
    root: &Path,
    allow_write: bool,
) -> Result<PathBuf, ToolErr> {
    let raw = rel_path.trim().replace('\\', "/");
    let root_resolved = strip_verbatims(&canonical_or_lexical(root));
    if raw.is_empty() || raw == "." || raw == "./" {
        if allow_write {
            return Err(ToolErr::Forbidden("写入操作必须指定具体文件路径".into()));
        }
        return Ok(root_resolved);
    }

    let candidate = PathBuf::from(&raw);
    let joined = if candidate.is_absolute() {
        candidate
    } else {
        root_resolved.join(&candidate)
    };
    let resolved = strip_verbatims(&canonical_or_lexical(&joined));

    let rel = resolved
        .strip_prefix(&root_resolved)
        .map_err(|_| ToolErr::Forbidden(format!("路径超出工作区范围：{rel_path}")))?;

    let parts: Vec<String> = rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().to_string()),
            _ => None,
        })
        .collect();

    if parts.is_empty() {
        return Ok(root_resolved);
    }

    if parts
        .iter()
        .any(|p| BLOCKED_PARTS.contains(&p.as_str()) || p.starts_with(".env"))
    {
        return Err(ToolErr::Forbidden(format!(
            "禁止访问受保护目录或敏感文件：{rel_path}"
        )));
    }

    let top = parts[0].as_str();
    if parts.len() == 1 && !allow_write && READ_ALLOWED_ROOT_FILES.contains(&top) {
        return Ok(resolved);
    }
    if top == "config" && !allow_write {
        if parts.len() == 2 && parts[1].ends_with(".example.json") {
            return Ok(resolved);
        }
        return Err(ToolErr::Forbidden(
            "仅允许读取 config/*.example.json 公开模板".into(),
        ));
    }

    let allowed = if allow_write {
        WRITE_ALLOWED_ROOTS
    } else {
        READ_ALLOWED_ROOTS
    };
    if !allowed.contains(&top) {
        return Err(ToolErr::Forbidden(format!(
            "路径不在允许访问的目录内：{rel_path}"
        )));
    }
    Ok(resolved)
}

fn to_posix_rel(path: &Path, root_resolved: &Path) -> String {
    let clean = strip_verbatims(path);
    clean
        .strip_prefix(root_resolved)
        .unwrap_or(&clean)
        .to_string_lossy()
        .replace('\\', "/")
}

pub fn dev_list_files(
    subdir: &str,
    pattern: &str,
    limit: usize,
    root: &Path,
) -> Result<Value, ToolErr> {
    let target = resolve_workspace_path(subdir, root, false)?;
    if !target.exists() {
        return Err(ToolErr::BadRequest(format!("目录不存在：{subdir}")));
    }
    let root_resolved = strip_verbatims(&canonical_or_lexical(root));
    let max_items = limit.clamp(1, 500);
    let pat = if pattern.trim().is_empty() {
        "*"
    } else {
        pattern.trim()
    };

    let mut results = Vec::new();
    let search_roots: Vec<PathBuf> = if target == root_resolved {
        for &fn_name in READ_ALLOWED_ROOT_FILES {
            let fpath = root_resolved.join(fn_name);
            if fpath.is_file() && glob_match(pat, fn_name) {
                let bytes = fs::metadata(&fpath).map(|m| m.len()).unwrap_or(0);
                results.push(json!({"path": fn_name, "bytes": bytes}));
            }
        }
        READ_ALLOWED_ROOTS
            .iter()
            .map(|r| root_resolved.join(r))
            .filter(|p| p.exists())
            .collect()
    } else {
        vec![target]
    };

    'outer: for base in search_roots {
        let mut entries: Vec<PathBuf> = WalkDir::new(&base)
            .into_iter()
            .filter_entry(|e| {
                let name = e.file_name().to_string_lossy();
                !BLOCKED_PARTS.contains(&name.as_ref()) && !name.starts_with(".env")
            })
            .filter_map(Result::ok)
            .filter(|e| e.file_type().is_file())
            .map(|e| e.into_path())
            .collect();
        entries.sort();

        for entry in entries {
            let file_name = entry
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            let rel_posix = to_posix_rel(&entry, &root_resolved);
            if !(glob_match(pat, &file_name) || glob_match(pat, &rel_posix)) {
                continue;
            }
            let bytes = fs::metadata(&entry).map(|m| m.len()).unwrap_or(0);
            results.push(json!({"path": rel_posix, "bytes": bytes}));
            if results.len() >= max_items {
                break 'outer;
            }
        }
    }

    Ok(json!({
        "ok": true,
        "count": results.len(),
        "files": results,
    }))
}

pub fn dev_read_file(
    path: &str,
    start_line: usize,
    end_line: usize,
    root: &Path,
) -> Result<Value, ToolErr> {
    let target = resolve_workspace_path(path, root, false)?;
    if !target.is_file() {
        return Err(ToolErr::BadRequest(format!("文件不存在：{path}")));
    }
    let bytes = fs::read(&target).map_err(|e| ToolErr::Internal(e.to_string()))?;
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let start = start_line.max(1);
    let mut end = end_line.max(start).min(total);
    if end > start + 300 {
        end = start + 300;
    }
    let mut numbered = Vec::new();
    if start <= total {
        for idx in start..=end {
            numbered.push(format!("{idx}: {}", lines[idx - 1]));
        }
    }
    let root_resolved = strip_verbatims(&canonical_or_lexical(root));
    Ok(json!({
        "ok": true,
        "path": to_posix_rel(&target, &root_resolved),
        "total_lines": total,
        "start_line": start,
        "end_line": end,
        "content": numbered.join("\n"),
    }))
}

pub fn dev_search_code(
    query: &str,
    subdir: &str,
    limit: usize,
    root: &Path,
) -> Result<Value, ToolErr> {
    let needle = query.trim();
    if needle.is_empty() {
        return Err(ToolErr::BadRequest("query 不能为空".into()));
    }
    let target = resolve_workspace_path(subdir, root, false)?;
    let root_resolved = strip_verbatims(&canonical_or_lexical(root));
    let regex = RegexBuilder::new(needle)
        .case_insensitive(true)
        .build()
        .or_else(|_| {
            RegexBuilder::new(&regex::escape(needle))
                .case_insensitive(true)
                .build()
        })
        .map_err(|e| ToolErr::BadRequest(e.to_string()))?;

    let max_hits = limit.clamp(1, 100);
    let mut files: Vec<PathBuf> = if target.is_file() {
        vec![target]
    } else {
        WalkDir::new(&target)
            .into_iter()
            .filter_entry(|e| {
                let name = e.file_name().to_string_lossy();
                !BLOCKED_PARTS.contains(&name.as_ref()) && !name.starts_with(".env")
            })
            .filter_map(Result::ok)
            .filter(|e| e.file_type().is_file())
            .map(|e| e.into_path())
            .filter(|p| {
                matches!(
                    p.extension().and_then(|s| s.to_str()),
                    Some("py" | "rs" | "js" | "ts" | "html" | "css" | "ps1" | "md" | "toml" | "json")
                )
            })
            .collect()
    };
    files.sort();

    let mut matches = Vec::new();
    for fpath in files {
        let Ok(bytes) = fs::read(&fpath) else {
            continue;
        };
        let text = String::from_utf8_lossy(&bytes);
        let rel_posix = to_posix_rel(&fpath, &root_resolved);
        for (idx, line) in text.lines().enumerate() {
            if regex.is_match(line) {
                let snippet: String = line.chars().take(200).collect();
                matches.push(json!({
                    "path": rel_posix,
                    "line": idx + 1,
                    "text": snippet,
                }));
                if matches.len() >= max_hits {
                    return Ok(json!({
                        "ok": true,
                        "query": needle,
                        "matches": matches,
                        "truncated": true,
                    }));
                }
            }
        }
    }

    Ok(json!({
        "ok": true,
        "query": needle,
        "matches": matches,
        "truncated": false,
    }))
}

pub fn dev_edit_file(
    path: &str,
    target: &str,
    replacement: &str,
    allow_code_edit: bool,
    root: &Path,
) -> Result<Value, ToolErr> {
    if !allow_code_edit {
        return Err(ToolErr::Forbidden(
            "当前 dev_interface.allow_code_edit 为 false，禁止直接修改源码".into(),
        ));
    }
    let file_path = resolve_workspace_path(path, root, true)?;
    if !file_path.is_file() {
        return Err(ToolErr::BadRequest(format!("文件不存在：{path}")));
    }
    if target.is_empty() {
        return Err(ToolErr::BadRequest("target 不能为空".into()));
    }
    let original = fs::read_to_string(&file_path).map_err(|e| ToolErr::Internal(e.to_string()))?;
    let count = original.matches(target).count();
    if count == 0 {
        return Err(ToolErr::BadRequest(
            "未在文件中找到完全匹配的 target 文本".into(),
        ));
    }
    let updated = original.replace(target, replacement);
    fs::write(&file_path, updated).map_err(|e| ToolErr::Internal(e.to_string()))?;
    let root_resolved = strip_verbatims(&canonical_or_lexical(root));
    Ok(json!({
        "ok": true,
        "path": to_posix_rel(&file_path, &root_resolved),
        "replacements": count,
    }))
}

fn hidden_command(program: &str) -> Command {
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

pub fn dev_git_status(root: &Path) -> Result<Value, ToolErr> {
    let status = hidden_command("git")
        .args(["-C", &root.to_string_lossy(), "status", "-sb"])
        .output()
        .map_err(|e| ToolErr::Internal(e.to_string()))?;
    let log = hidden_command("git")
        .args(["-C", &root.to_string_lossy(), "log", "-n", "5", "--oneline"])
        .output()
        .map_err(|e| ToolErr::Internal(e.to_string()))?;
    let status_out = String::from_utf8_lossy(&status.stdout).trim().to_string();
    let commits: Vec<String> = String::from_utf8_lossy(&log.stdout)
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let err_str = String::from_utf8_lossy(&status.stderr).trim().to_string();
    Ok(json!({
        "ok": status.status.success(),
        "status": status_out,
        "recent_commits": commits,
        "error": if err_str.is_empty() { Value::Null } else { Value::String(err_str) },
    }))
}

pub fn dev_run_tests(pattern: &str, root: &Path) -> Result<Value, ToolErr> {
    let venv_python = root.join(".venv").join("Scripts").join("python.exe");
    let python_exe = if venv_python.exists() {
        venv_python.to_string_lossy().to_string()
    } else {
        "python".to_string()
    };
    let mut cmd = hidden_command(&python_exe);
    cmd.current_dir(root)
        .args([
            "-m",
            "unittest",
            "discover",
            "-s",
            &root.join("tests").to_string_lossy(),
            "-q",
        ]);
    if !pattern.trim().is_empty() {
        cmd.args(["-p", pattern.trim()]);
    }
    let output = cmd.output().map_err(|e| ToolErr::Internal(e.to_string()))?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
    .trim()
    .to_string();
    let tail: String = combined
        .chars()
        .rev()
        .take(4000)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    Ok(json!({
        "ok": output.status.success(),
        "exit_code": output.status.code().unwrap_or(-1),
        "output": tail,
    }))
}

pub fn dev_profiles_list(root: &Path) -> Result<Value, ToolErr> {
    let venv_python = root.join(".venv").join("Scripts").join("python.exe");
    let python_exe = if venv_python.exists() {
        venv_python.to_string_lossy().to_string()
    } else {
        "python".to_string()
    };
    let script = root.join("scripts").join("memory-admin.py");
    let out = hidden_command(&python_exe)
        .current_dir(root)
        .args([script.to_string_lossy().as_ref(), "list"])
        .output()
        .map_err(|e| ToolErr::Internal(e.to_string()))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(ToolErr::Internal(if err.is_empty() {
            "读取成员资料库失败".into()
        } else {
            err
        }));
    }
    let profiles: Value =
        serde_json::from_slice(&out.stdout).unwrap_or_else(|_| Value::Array(vec![]));
    Ok(json!({"ok": true, "profiles": profiles}))
}

async fn probe_json(http: &reqwest::Client, url: &str) -> Value {
    match http
        .get(url)
        .timeout(Duration::from_secs(1))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => {
            resp.json::<Value>().await.unwrap_or(Value::Null)
        }
        _ => Value::Null,
    }
}

pub async fn dev_diagnostics(root: &Path, http: &reqwest::Client) -> Value {
    let mut sys = System::new_all();
    sys.refresh_all();

    let total_gb = (sys.total_memory() as f64) / (1024.0 * 1024.0 * 1024.0);
    let used_gb = (sys.used_memory() as f64) / (1024.0 * 1024.0 * 1024.0);
    let cpu_pct = sys.global_cpu_usage();

    let mut processes = Vec::new();
    for (pid, proc_info) in sys.processes() {
        let name = proc_info.name().to_string_lossy().to_string();
        let cmdline = proc_info
            .cmd()
            .iter()
            .map(|s| s.to_string_lossy())
            .collect::<Vec<_>>()
            .join(" ");
        let lower_name = name.to_ascii_lowercase();
        let lower_cmd = cmdline.to_ascii_lowercase();
        if ["reachy", "llama-server", "robot-agent", "desktop-console"]
            .iter()
            .any(|m| lower_name.contains(m) || lower_cmd.contains(m))
        {
            let rss_mb = ((proc_info.memory() as f64) / (1024.0 * 1024.0) * 10.0).round() / 10.0;
            let cmd_trim: String = cmdline.chars().take(160).collect();
            processes.push(json!({
                "pid": pid.as_u32(),
                "name": name,
                "rss_mb": rss_mb,
                "cmd": cmd_trim,
            }));
        }
    }

    let state_summary = fs::read_to_string(root.join("data").join("runtime-state.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .map(|raw| {
            let msgs = raw
                .get("messages")
                .and_then(Value::as_array)
                .map(|arr| {
                    let start = arr.len().saturating_sub(4);
                    arr[start..].to_vec()
                })
                .unwrap_or_default();
            json!({
                "status": raw.get("status").cloned().unwrap_or(Value::Null),
                "detail": raw.get("detail").cloned().unwrap_or(Value::Null),
                "updated_at": raw.get("updated_at").cloned().unwrap_or(Value::Null),
                "last_messages": msgs,
            })
        })
        .unwrap_or_else(|| json!({}));

    let camera_age: Value = fs::metadata(root.join("data").join("live-camera.jpg"))
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| SystemTime::now().duration_since(t).ok())
        .map(|d| json!((d.as_secs_f64() * 100.0).round() / 100.0))
        .unwrap_or(Value::Null);

    let (daemon, router) = tokio::join!(
        probe_json(http, "http://127.0.0.1:8000/api/daemon/status"),
        probe_json(http, "http://127.0.0.1:8077/health")
    );

    json!({
        "ok": true,
        "engine": "reachy-gateway-rust",
        "cpu_percent": (cpu_pct * 10.0).round() / 10.0,
        "ram_used_gb": (used_gb * 100.0).round() / 100.0,
        "ram_total_gb": (total_gb * 100.0).round() / 100.0,
        "camera_frame_age_seconds": camera_age,
        "daemon": daemon,
        "router": router,
        "runtime_state": state_summary,
        "processes": processes,
    })
}

pub async fn dispatch_dev_command(
    action: &str,
    text: &str,
    root: &Path,
    wait_seconds: f64,
) -> Result<Value, ToolErr> {
    let clean_action = action.trim().to_ascii_lowercase();
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64();

    if clean_action == "stop_speech" {
        let path = root.join("data").join("speech-control.json");
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json!({"interrupt": now_secs.to_string()}).to_string())
            .map_err(|e| ToolErr::Internal(e.to_string()))?;
        fs::rename(&tmp, &path).map_err(|e| ToolErr::Internal(e.to_string()))?;
        return Ok(json!({"ok": true, "action": "stop_speech"}));
    }

    if !matches!(clean_action.as_str(), "say" | "ask" | "wake" | "sleep") {
        return Err(ToolErr::BadRequest(format!("不支持的远程动作：{action}")));
    }
    if matches!(clean_action.as_str(), "say" | "ask") && text.trim().is_empty() {
        return Err(ToolErr::BadRequest("say / ask 动作需要提供 text".into()));
    }

    let cmd_path = root.join("data").join("dev-command.json");
    if let Some(parent) = cmd_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let cmd_id = format!("{}", (now_secs * 1000.0) as u64);
    let payload = json!({
        "id": cmd_id,
        "action": clean_action,
        "text": text.trim(),
        "status": "pending",
        "created_at": now_secs,
    });
    let tmp = cmd_path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_string_pretty(&payload).unwrap())
        .map_err(|e| ToolErr::Internal(e.to_string()))?;
    fs::rename(&tmp, &cmd_path).map_err(|e| ToolErr::Internal(e.to_string()))?;

    let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(wait_seconds.max(1.0));
    while tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(150)).await;
        if let Ok(raw) = fs::read_to_string(&cmd_path) {
            if let Ok(state) = serde_json::from_str::<Value>(&raw) {
                if state.get("id").and_then(Value::as_str) == Some(cmd_id.as_str()) {
                    let st = state.get("status").and_then(Value::as_str).unwrap_or("");
                    if st == "done" || st == "error" {
                        return Ok(state);
                    }
                }
            }
        }
    }

    Ok(json!({
        "ok": false,
        "id": cmd_id,
        "status": "timeout",
        "action": clean_action,
    }))
}
