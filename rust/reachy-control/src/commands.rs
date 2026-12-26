use base64::Engine;
use chrono::Local;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::State;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub const DEFAULT_ROOT: &str = r"D:\ReachyAI";

pub fn root_dir() -> PathBuf {
    std::env::var("REACHY_AI_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_ROOT))
}

pub struct AppState {
    pub http: reqwest::Client,
    pub last_camera_mtime: Mutex<u128>,
    pub last_state_sig: Mutex<(u128, u64)>,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(3))
                .build()
                .expect("reqwest client"),
            last_camera_mtime: Mutex::new(0),
            last_state_sig: Mutex::new((0, 0)),
        }
    }
}

fn hidden_cmd(program: &str) -> Command {
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

fn atomic_write_json(path: &Path, val: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("json.tmp");
    let text = serde_json::to_string_pretty(val).map_err(|e| e.to_string())?;
    fs::write(&tmp, text).map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| e.to_string())
}

#[cfg(windows)]
fn read_registry_env(name: &str) -> String {
    if name.trim().is_empty() {
        return String::new();
    }
    use winreg::enums::HKEY_CURRENT_USER;
    use winreg::RegKey;
    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    if let Ok(key) = hkcu.open_subkey("Environment") {
        if let Ok(val) = key.get_value::<String, _>(name) {
            return val;
        }
    }
    std::env::var(name).unwrap_or_default()
}

#[cfg(not(windows))]
fn read_registry_env(name: &str) -> String {
    std::env::var(name).unwrap_or_default()
}

#[cfg(windows)]
fn set_registry_env(name: &str, value: &str) -> Result<(), String> {
    if name.trim().is_empty() {
        return Ok(());
    }
    use winreg::enums::{HKEY_CURRENT_USER, KEY_SET_VALUE};
    use winreg::RegKey;
    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let (key, _) = hkcu
        .create_subkey_with_flags("Environment", KEY_SET_VALUE)
        .map_err(|e| format!("无法打开用户环境变量注册表: {e}"))?;
    let trimmed = value.trim();
    if trimmed.is_empty() {
        let _ = key.delete_value(name);
    } else {
        key.set_value(name, &trimmed)
            .map_err(|e| format!("写入环境变量 {name} 失败: {e}"))?;
    }
    Ok(())
}

#[cfg(not(windows))]
fn set_registry_env(_name: &str, _value: &str) -> Result<(), String> {
    Ok(())
}

#[cfg(windows)]
fn broadcast_env_change() {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        SendMessageTimeoutW, HWND_BROADCAST, SMTO_ABORTIFHUNG, WM_SETTINGCHANGE,
    };
    let wide: Vec<u16> = "Environment\0".encode_utf16().collect();
    let mut _res: usize = 0;
    unsafe {
        SendMessageTimeoutW(
            HWND_BROADCAST,
            WM_SETTINGCHANGE,
            0,
            wide.as_ptr() as isize,
            SMTO_ABORTIFHUNG,
            3000,
            &mut _res,
        );
    }
}

#[cfg(not(windows))]
fn broadcast_env_change() {}

fn venv_python(root: &Path) -> String {
    let candidate = root.join(".venv").join("Scripts").join("python.exe");
    if candidate.exists() {
        candidate.to_string_lossy().to_string()
    } else {
        "python".to_string()
    }
}

fn run_memory_admin(args: &[&str]) -> Result<String, String> {
    let root = root_dir();
    let python = venv_python(&root);
    let script = root.join("scripts").join("memory-admin.py");
    let output = hidden_cmd(&python)
        .current_dir(&root)
        .arg(script)
        .args(args)
        .output()
        .map_err(|e| format!("无法调用 memory-admin.py: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        return Err(if !stderr.is_empty() {
            stderr
        } else if !stdout.is_empty() {
            stdout
        } else {
            "资料库命令执行失败".into()
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

fn file_mtime_nanos(path: &Path) -> Option<(u128, u64)> {
    let meta = fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?;
    let nanos = modified.duration_since(UNIX_EPOCH).ok()?.as_nanos();
    Some((nanos, meta.len()))
}

#[tauri::command]
pub fn get_live_snapshot(state: State<'_, AppState>) -> Value {
    let root = root_dir();
    let cam_path = root.join("data").join("live-camera.jpg");
    let state_path = root.join("data").join("runtime-state.json");

    let mut camera_data_url = Value::Null;
    let mut camera_live = false;
    if let Some((mtime_ns, _)) = file_mtime_nanos(&cam_path) {
        let now_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        if now_ns.saturating_sub(mtime_ns) < 3_000_000_000 {
            camera_live = true;
        }
        let mut guard = state.last_camera_mtime.lock().unwrap();
        if *guard != mtime_ns {
            if let Ok(bytes) = fs::read(&cam_path) {
                if !bytes.is_empty() {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                    camera_data_url = Value::String(format!("data:image/jpeg;base64,{b64}"));
                    *guard = mtime_ns;
                }
            }
        }
    }

    let mut runtime_state = Value::Null;
    if let Some(sig) = file_mtime_nanos(&state_path) {
        let mut guard = state.last_state_sig.lock().unwrap();
        if *guard != sig {
            if let Ok(text) = fs::read_to_string(&state_path) {
                if let Ok(parsed) = serde_json::from_str::<Value>(&text) {
                    runtime_state = parsed;
                    *guard = sig;
                }
            }
        }
    }

    json!({
        "camera_live": camera_live,
        "camera_data_url": camera_data_url,
        "runtime_state": runtime_state,
    })
}

#[tauri::command]
pub async fn get_service_status(state: State<'_, AppState>) -> Result<Value, String> {
    let root = root_dir();
    let cam_path = root.join("data").join("live-camera.jpg");
    let camera_live = file_mtime_nanos(&cam_path)
        .map(|(m, _)| {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            now.saturating_sub(m) < 2_500_000_000
        })
        .unwrap_or(false);

    let daemon_fut = async {
        match state
            .http
            .get("http://127.0.0.1:8000/api/daemon/status")
            .timeout(Duration::from_millis(1200))
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => r.json::<Value>().await.ok(),
            _ => None,
        }
    };
    let router_fut = async {
        match state
            .http
            .get("http://127.0.0.1:8077/health")
            .timeout(Duration::from_millis(1200))
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => r.json::<Value>().await.ok(),
            _ => None,
        }
    };
    let (daemon, router) = tokio::join!(daemon_fut, router_fut);
    let daemon_state = daemon
        .as_ref()
        .and_then(|d| d.get("state"))
        .and_then(Value::as_str)
        .unwrap_or("offline");
    let router_ok = router
        .as_ref()
        .and_then(|r| r.get("local"))
        .and_then(|l| l.get("ok"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let active_model = router
        .as_ref()
        .and_then(|r| r.get("local"))
        .and_then(|l| l.get("model_id"))
        .and_then(Value::as_str)
        .unwrap_or("");

    Ok(json!({
        "daemon_state": daemon_state,
        "camera_live": camera_live,
        "router_ok": router_ok,
        "active_model": active_model,
    }))
}

#[tauri::command]
pub async fn run_script(filename: String) -> Result<Value, String> {
    let allowed = [
        "start-autonomous-agent.ps1",
        "soft-shutdown-reachy.ps1",
        "start-stack-hidden.ps1",
        "stop-ai-stack.ps1",
        "restart-robot-agent.ps1",
        "apply-config-and-restart.ps1",
    ];
    if !allowed.contains(&filename.as_str()) {
        return Err(format!("不允许执行的脚本：{filename}"));
    }
    let root = root_dir();
    let script_path = root.join("scripts").join(&filename);
    let output = tokio::task::spawn_blocking(move || {
        hidden_cmd("powershell.exe")
            .current_dir(&root)
            .args([
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                &script_path.to_string_lossy(),
            ])
            .output()
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| format!("启动脚本失败: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    let combined = [stdout, stderr]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n");

    Ok(json!({
        "ok": output.status.success(),
        "exit_code": output.status.code().unwrap_or(-1),
        "output": combined,
    }))
}

#[tauri::command]
pub fn interrupt_speech() -> Result<Value, String> {
    let path = root_dir().join("data").join("speech-control.json");
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    atomic_write_json(&path, &json!({"interrupt": ns.to_string(), "source": "reachy-control-rust"}))?;
    Ok(json!({"ok": true}))
}

#[tauri::command]
pub async fn send_remote_command(
    action: String,
    text: String,
    state: State<'_, AppState>,
) -> Result<Value, String> {
    let resp = state
        .http
        .post("http://127.0.0.1:8078/dev/command")
        .timeout(Duration::from_secs(20))
        .json(&json!({"action": action, "text": text}))
        .send()
        .await
        .map_err(|e| format!("无法连接本地调试服务 (8078): {e}"))?;
    let body = resp.json::<Value>().await.map_err(|e| e.to_string())?;
    Ok(body)
}

#[tauri::command]
pub fn load_all_config() -> Result<Value, String> {
    let root = root_dir();
    let settings_path = root.join("config").join("settings.json");
    let local_model_path = root.join("config").join("local-model.json");

    let settings: Value = serde_json::from_str(
        &fs::read_to_string(&settings_path)
            .map_err(|e| format!("读取 settings.json 失败: {e}"))?,
    )
    .map_err(|e| format!("解析 settings.json 失败: {e}"))?;

    let local_model: Value = fs::read_to_string(&local_model_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));

    let mut env_keys = Map::new();
    if let Some(models) = settings.get("models").and_then(Value::as_array) {
        for m in models {
            if let Some(env_name) = m.get("api_key_env").and_then(Value::as_str) {
                let trimmed = env_name.trim();
                if !trimmed.is_empty() && !env_keys.contains_key(trimmed) {
                    env_keys.insert(trimmed.to_string(), Value::String(read_registry_env(trimmed)));
                }
            }
        }
    }

    let dev_token_env = settings
        .get("dev_interface")
        .and_then(|d| d.get("token_env"))
        .and_then(Value::as_str)
        .unwrap_or("REACHY_DEV_TOKEN");
    let mut dev_token = read_registry_env(dev_token_env);
    if dev_token.trim().is_empty() {
        dev_token = fs::read_to_string(root.join("data").join("dev-token.txt"))
            .unwrap_or_default()
            .trim()
            .to_string();
    }

    Ok(json!({
        "settings": settings,
        "local_model": local_model,
        "env_keys": env_keys,
        "dev_token": dev_token,
    }))
}

#[tauri::command]
pub async fn save_all_config(
    settings: Value,
    local_model: Value,
    env_keys: HashMap<String, String>,
    restart: bool,
) -> Result<Value, String> {
    let root = root_dir();
    let settings_path = root.join("config").join("settings.json");
    let local_model_path = root.join("config").join("local-model.json");

    let models = settings
        .get("models")
        .and_then(Value::as_array)
        .ok_or("模型列表不能为空")?;
    if models.is_empty() {
        return Err("模型列表不能为空".into());
    }
    let model_ids: Vec<&str> = models
        .iter()
        .filter_map(|m| m.get("id").and_then(Value::as_str))
        .collect();
    let router = settings
        .get("router")
        .and_then(Value::as_object)
        .ok_or("缺少 router 配置")?;
    for (field, label) in [
        ("default_model_id", "默认模型"),
        ("cloud_model_id", "复杂 / 云端模型"),
        ("vision_model_id", "视觉 / 看图模型"),
    ] {
        let selected = router.get(field).and_then(Value::as_str).unwrap_or("");
        if !model_ids.contains(&selected) {
            return Err(format!("请选择有效的{label}"));
        }
    }

    // Backup old settings.json
    if let Ok(old_raw) = fs::read_to_string(&settings_path) {
        let stamp = Local::now().format("%Y%m%d-%H%M%S");
        let bak_path = settings_path
            .parent()
            .unwrap()
            .join(format!("settings.{stamp}.bak.json"));
        let _ = fs::write(bak_path, old_raw);
    }

    atomic_write_json(&settings_path, &settings)?;
    if local_model.is_object() && !local_model.as_object().unwrap().is_empty() {
        atomic_write_json(&local_model_path, &local_model)?;
    }

    let mut env_changed = false;
    for (k, v) in env_keys {
        let key_name = k.trim();
        if !key_name.is_empty() {
            set_registry_env(key_name, &v)?;
            env_changed = true;
        }
    }
    if env_changed {
        broadcast_env_change();
    }

    if restart {
        let res = run_script("apply-config-and-restart.ps1".into()).await?;
        Ok(json!({"ok": true, "restarted": true, "restart_result": res}))
    } else {
        Ok(json!({"ok": true, "restarted": false}))
    }
}

#[tauri::command]
pub fn open_external(target: String) -> Result<(), String> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err("目标地址为空".into());
    }
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        let p = Path::new(trimmed);
        if !p.exists() {
            let _ = fs::create_dir_all(p);
        }
    }
    hidden_cmd("cmd")
        .args(["/C", "start", "", trimmed])
        .spawn()
        .map_err(|e| format!("打开失败: {e}"))?;
    Ok(())
}

#[tauri::command]
pub async fn profiles_list() -> Result<Value, String> {
    tokio::task::spawn_blocking(|| {
        let raw = run_memory_admin(&["list"])?;
        serde_json::from_str::<Value>(&raw).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn profile_show(user_id: String) -> Result<Value, String> {
    tokio::task::spawn_blocking(move || {
        let raw = run_memory_admin(&["show", "--user", &user_id])?;
        serde_json::from_str::<Value>(&raw).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn profile_create(name: String) -> Result<Value, String> {
    let clean = name.trim().to_string();
    if clean.is_empty() {
        return Err("成员姓名不能为空".into());
    }
    tokio::task::spawn_blocking(move || {
        let slug: String = clean
            .to_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let trimmed_slug = slug.trim_matches('_');
        let user_id = if trimmed_slug.is_empty() {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            format!("person_{ts}")
        } else {
            trimmed_slug.to_string()
        };
        run_memory_admin(&["create-user", "--user", &user_id, "--name", &clean])?;
        run_memory_admin(&[
            "set-fact",
            "--user",
            &user_id,
            "--key",
            "preferred_name",
            "--value",
            &clean,
            "--public",
        ])?;
        Ok(json!({"ok": true, "user_id": user_id, "name": clean}))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn profile_rename(user_id: String, name: String) -> Result<Value, String> {
    let clean = name.trim().to_string();
    if clean.is_empty() {
        return Err("姓名不能为空".into());
    }
    tokio::task::spawn_blocking(move || {
        run_memory_admin(&["rename-user", "--user", &user_id, "--name", &clean])?;
        Ok(json!({"ok": true}))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn profile_delete(user_id: String) -> Result<Value, String> {
    tokio::task::spawn_blocking(move || {
        run_memory_admin(&["delete-user", "--user", &user_id])?;
        Ok(json!({"ok": true}))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn profile_clear_biometrics(user_id: String, modality: String) -> Result<Value, String> {
    tokio::task::spawn_blocking(move || {
        let out = run_memory_admin(&[
            "clear-biometrics",
            "--user",
            &user_id,
            "--modality",
            &modality,
        ])?;
        Ok(json!({"ok": true, "output": out.trim()}))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn profile_set_fact(
    user_id: String,
    key: String,
    value: String,
    visibility: String,
) -> Result<Value, String> {
    tokio::task::spawn_blocking(move || {
        let mut args = vec!["set-fact", "--user", &user_id, "--key", &key, "--value", &value];
        if visibility == "public" {
            args.push("--public");
        }
        run_memory_admin(&args)?;
        Ok(json!({"ok": true}))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn profile_delete_fact(user_id: String, key: String) -> Result<Value, String> {
    tokio::task::spawn_blocking(move || {
        run_memory_admin(&["delete-fact", "--user", &user_id, "--key", &key])?;
        Ok(json!({"ok": true}))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn profile_capture_biometric(
    user_id: String,
    name: String,
    modality: String,
    replace: bool,
) -> Result<Value, String> {
    let root = root_dir();
    let cam_path = root.join("data").join("live-camera.jpg");
    let agent_live = file_mtime_nanos(&cam_path)
        .map(|(m, _)| {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            now.saturating_sub(m) < 3_000_000_000
        })
        .unwrap_or(false);

    if agent_live {
        let ctrl_path = root.join("data").join("identity-control.json");
        let cmd_id = format!(
            "{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis()
        );
        atomic_write_json(
            &ctrl_path,
            &json!({
                "id": cmd_id,
                "action": format!("enroll_{modality}"),
                "user_id": user_id,
                "replace": replace,
                "status": "pending",
            }),
        )?;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        while tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(350)).await;
            if let Ok(raw) = fs::read_to_string(&ctrl_path) {
                if let Ok(state) = serde_json::from_str::<Value>(&raw) {
                    if state.get("id").and_then(Value::as_str) == Some(cmd_id.as_str()) {
                        match state.get("status").and_then(Value::as_str) {
                            Some("done") => {
                                return Ok(json!({
                                    "ok": true,
                                    "message": state.get("message").and_then(Value::as_str).unwrap_or("特征更新完成")
                                }));
                            }
                            Some("error") => {
                                return Err(state
                                    .get("message")
                                    .and_then(Value::as_str)
                                    .unwrap_or("特征采集失败")
                                    .to_string());
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        return Err("等待机器人响应超时，请查看运行日志。".into());
    }

    tokio::task::spawn_blocking(move || {
        let python = venv_python(&root);
        let script = root.join("scripts").join("enroll-identity.py");
        let mut cmd = hidden_cmd(&python);
        cmd.current_dir(&root).args([
            script.to_string_lossy().as_ref(),
            "--user",
            &user_id,
            "--name",
            &name,
            &format!("--{modality}"),
        ]);
        if replace {
            cmd.arg("--replace");
        }
        let out = cmd.output().map_err(|e| format!("启动采集脚本失败: {e}"))?;
        if out.status.success() {
            Ok(json!({
                "ok": true,
                "message": String::from_utf8_lossy(&out.stdout).trim().to_string()
            }))
        } else {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
            Err(if !err.is_empty() { err } else { stdout })
        }
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn read_log_tail(log_name: String, max_lines: usize) -> Result<String, String> {
    let allowed = [
        "robot-agent.stdout.log",
        "robot-agent.stderr.log",
        "router.stdout.log",
        "router.stderr.log",
        "reachy-daemon.stderr.log",
        "llama-server.stderr.log",
    ];
    if !allowed.contains(&log_name.as_str()) {
        return Err("不允许读取该日志".into());
    }
    let path = root_dir().join("logs").join(&log_name);
    let bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(_) => return Ok(format!("（暂无日志文件：{log_name}）")),
    };
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let keep = max_lines.clamp(10, 500);
    let start = lines.len().saturating_sub(keep);
    Ok(lines[start..].join("\n"))
}
