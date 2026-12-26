use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_ROOT: &str = r"D:\ReachyAI";

pub fn default_root() -> PathBuf {
    std::env::var("REACHY_AI_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_ROOT))
}

pub fn default_config_path() -> PathBuf {
    default_root().join("config").join("settings.json")
}

#[cfg(windows)]
pub fn read_user_env_var(name: &str) -> Option<String> {
    if name.trim().is_empty() {
        return None;
    }
    if let Ok(v) = std::env::var(name) {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    use winreg::enums::HKEY_CURRENT_USER;
    use winreg::RegKey;
    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    if let Ok(env_key) = hkcu.open_subkey("Environment") {
        if let Ok(val) = env_key.get_value::<String, _>(name) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

#[cfg(not(windows))]
pub fn read_user_env_var(name: &str) -> Option<String> {
    if name.trim().is_empty() {
        return None;
    }
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[derive(Debug, Clone)]
pub struct ModelEndpoint {
    pub endpoint_id: String,
    pub display_name: String,
    pub base_url: String,
    pub model: String,
    pub api_key_env: String,
    pub timeout_seconds: f64,
    pub max_tokens: u32,
    pub temperature: f64,
    pub extra_body: Map<String, Value>,
}

impl ModelEndpoint {
    pub fn api_key(&self) -> String {
        read_user_env_var(&self.api_key_env).unwrap_or_default()
    }
}

#[derive(Debug, Clone)]
pub struct RouterConfig {
    pub confidence_threshold: f64,
    pub classify_timeout_seconds: f64,
    pub long_input_chars: usize,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.68,
            classify_timeout_seconds: 30.0,
            long_input_chars: 1600,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DevInterfaceConfig {
    pub enabled: bool,
    pub listen_host: String,
    pub listen_port: u16,
    pub token_env: String,
    pub allow_code_edit: bool,
    pub allow_remote_control: bool,
}

impl Default for DevInterfaceConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            listen_host: "127.0.0.1".to_string(),
            listen_port: 8078,
            token_env: "REACHY_DEV_TOKEN".to_string(),
            allow_code_edit: false,
            allow_remote_control: true,
        }
    }
}

impl DevInterfaceConfig {
    pub fn load(config_path: &Path) -> Self {
        let mut defaults = Self::default();
        let Ok(raw_text) = fs::read_to_string(config_path) else {
            return defaults;
        };
        let Ok(raw_json) = serde_json::from_str::<Value>(&raw_text) else {
            return defaults;
        };
        let Some(obj) = raw_json.get("dev_interface").and_then(Value::as_object) else {
            return defaults;
        };
        if let Some(v) = obj.get("enabled").and_then(Value::as_bool) {
            defaults.enabled = v;
        }
        if let Some(v) = obj.get("listen_host").and_then(Value::as_str) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                defaults.listen_host = trimmed.to_string();
            }
        }
        if let Some(v) = obj.get("listen_port").and_then(Value::as_u64) {
            defaults.listen_port = v.clamp(1024, 65535) as u16;
        }
        if let Some(v) = obj.get("token_env").and_then(Value::as_str) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                defaults.token_env = trimmed.to_string();
            }
        }
        if let Some(v) = obj.get("allow_code_edit").and_then(Value::as_bool) {
            defaults.allow_code_edit = v;
        }
        if let Some(v) = obj.get("allow_remote_control").and_then(Value::as_bool) {
            defaults.allow_remote_control = v;
        }
        defaults
    }

    pub fn resolve_token(&self, root: &Path) -> String {
        if let Some(env_val) = read_user_env_var(&self.token_env) {
            return env_val;
        }
        let token_path = root.join("data").join("dev-token.txt");
        if let Ok(file_val) = fs::read_to_string(&token_path) {
            let trimmed = file_val.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        use rand::RngCore;
        let mut bytes = [0u8; 24];
        rand::thread_rng().fill_bytes(&mut bytes);
        let token = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        if let Some(parent) = token_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&token_path, &token);
        token
    }
}

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub default_model: ModelEndpoint,
    pub cloud: ModelEndpoint,
    pub vision_model: ModelEndpoint,
    pub router: RouterConfig,
    pub listen_host: String,
    pub listen_port: u16,
}

#[derive(Debug, Deserialize, Serialize)]
struct RawEndpoint {
    id: Option<String>,
    name: Option<String>,
    base_url: String,
    model: String,
    #[serde(default)]
    api_key_env: String,
    #[serde(default = "default_timeout")]
    timeout_seconds: f64,
    #[serde(default = "default_max_tokens")]
    max_tokens: u32,
    #[serde(default = "default_temperature")]
    temperature: f64,
    #[serde(default)]
    extra_body: Map<String, Value>,
}

fn default_timeout() -> f64 {
    120.0
}
fn default_max_tokens() -> u32 {
    1024
}
fn default_temperature() -> f64 {
    0.7
}

fn parse_endpoint(val: &Value, endpoint_id: &str) -> Result<ModelEndpoint, String> {
    let raw: RawEndpoint =
        serde_json::from_value(val.clone()).map_err(|e| format!("模型 {endpoint_id} 配置无效: {e}"))?;
    Ok(ModelEndpoint {
        endpoint_id: endpoint_id.to_string(),
        display_name: raw
            .name
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| endpoint_id.to_string()),
        base_url: raw.base_url.trim_end_matches('/').to_string(),
        model: raw.model,
        api_key_env: raw.api_key_env,
        timeout_seconds: raw.timeout_seconds,
        max_tokens: raw.max_tokens,
        temperature: raw.temperature,
        extra_body: raw.extra_body,
    })
}

pub fn load_config(path: &Path) -> Result<AppConfig, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("无法读取配置文件 {}: {e}", path.display()))?;
    let raw: Value =
        serde_json::from_str(&text).map_err(|e| format!("配置文件 JSON 无效: {e}"))?;
    let router_raw = raw.get("router").and_then(Value::as_object);

    let (default_model, cloud_model, vision_model) =
        if let Some(models_arr) = raw.get("models").and_then(Value::as_array) {
            let mut order: Vec<String> = Vec::new();
            let mut by_id: HashMap<String, &Value> = HashMap::new();
            for item in models_arr {
                if let Some(id) = item.get("id").and_then(Value::as_str).filter(|s| !s.is_empty())
                {
                    if !by_id.contains_key(id) {
                        order.push(id.to_string());
                    }
                    by_id.insert(id.to_string(), item);
                }
            }
            if order.is_empty() {
                return Err("settings.json 中的 models 列表不能为空".to_string());
            }
            let first_id = order[0].clone();
            let req_default = router_raw
                .and_then(|r| r.get("default_model_id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let default_id = if by_id.contains_key(req_default) {
                req_default.to_string()
            } else {
                first_id
            };
            let req_cloud = router_raw
                .and_then(|r| r.get("cloud_model_id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let cloud_id = if by_id.contains_key(req_cloud) {
                req_cloud.to_string()
            } else {
                default_id.clone()
            };
            let req_vision = router_raw
                .and_then(|r| r.get("vision_model_id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let vision_id = if by_id.contains_key(req_vision) {
                req_vision.to_string()
            } else {
                order
                    .iter()
                    .find(|id| {
                        by_id
                            .get(*id)
                            .and_then(|v| v.get("base_url"))
                            .and_then(Value::as_str)
                            .map(|u| {
                                let lower = u.to_ascii_lowercase();
                                lower.contains("127.0.0.1") || lower.contains("localhost")
                            })
                            .unwrap_or(false)
                    })
                    .cloned()
                    .unwrap_or_else(|| default_id.clone())
            };
            (
                parse_endpoint(by_id[&default_id], &default_id)?,
                parse_endpoint(by_id[&cloud_id], &cloud_id)?,
                parse_endpoint(by_id[&vision_id], &vision_id)?,
            )
        } else {
            let legacy_default_id = match router_raw
                .and_then(|r| r.get("default_route"))
                .and_then(Value::as_str)
            {
                Some("medium") => "medium",
                Some("cloud") => "cloud",
                _ => "local",
            };
            let legacy_cloud_id = if raw.get("medium").is_some() {
                "medium"
            } else {
                "cloud"
            };
            (
                parse_endpoint(
                    raw.get(legacy_default_id)
                        .ok_or("缺少默认模型配置段")?,
                    legacy_default_id,
                )?,
                parse_endpoint(
                    raw.get(legacy_cloud_id).ok_or("缺少云端模型配置段")?,
                    legacy_cloud_id,
                )?,
                parse_endpoint(raw.get("local").ok_or("缺少视觉模型配置段")?, "local")?,
            )
        };

    let router = RouterConfig {
        confidence_threshold: router_raw
            .and_then(|r| r.get("confidence_threshold"))
            .and_then(Value::as_f64)
            .unwrap_or(0.68),
        classify_timeout_seconds: router_raw
            .and_then(|r| r.get("classify_timeout_seconds"))
            .and_then(Value::as_f64)
            .unwrap_or(30.0),
        long_input_chars: router_raw
            .and_then(|r| r.get("long_input_chars"))
            .and_then(Value::as_u64)
            .unwrap_or(1600) as usize,
    };

    Ok(AppConfig {
        default_model,
        cloud: cloud_model,
        vision_model,
        router,
        listen_host: raw
            .get("listen_host")
            .and_then(Value::as_str)
            .unwrap_or("127.0.0.1")
            .to_string(),
        listen_port: raw
            .get("listen_port")
            .and_then(Value::as_u64)
            .unwrap_or(8077) as u16,
    })
}
