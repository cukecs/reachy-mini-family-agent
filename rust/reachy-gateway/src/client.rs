use crate::config::ModelEndpoint;
use futures_util::{Stream, StreamExt};
use reqwest::Client;
use serde_json::{Map, Value};
use std::pin::Pin;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct ModelError(pub String);

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for ModelError {}

#[derive(Clone)]
pub struct OpenAiCompatClient {
    pub endpoint: ModelEndpoint,
    http: Client,
}

pub type ChunkStream = Pin<Box<dyn Stream<Item = Value> + Send>>;

impl OpenAiCompatClient {
    pub fn new(endpoint: ModelEndpoint, http: Client) -> Self {
        Self { endpoint, http }
    }

    fn apply_auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let key = self.endpoint.api_key();
        if key.is_empty() {
            return req;
        }
        if self
            .endpoint
            .base_url
            .to_ascii_lowercase()
            .contains("aiplatform.googleapis.com")
            && !key.starts_with("ya29.")
        {
            req.header("x-goog-api-key", key)
        } else {
            req.bearer_auth(key)
        }
    }

    pub async fn health(&self, timeout_secs: f64) -> Result<Value, ModelError> {
        let url = format!("{}/models", self.endpoint.base_url);
        let req = self.apply_auth(
            self.http
                .get(&url)
                .timeout(Duration::from_secs_f64(timeout_secs)),
        );
        let resp = req.send().await.map_err(|e| ModelError(e.to_string()))?;
        let status = resp.status();
        let text = resp.text().await.map_err(|e| ModelError(e.to_string()))?;
        if !status.is_success() {
            let detail: String = text.chars().take(1000).collect();
            return Err(ModelError(format!("HTTP {}: {}", status.as_u16(), detail)));
        }
        serde_json::from_str(&text).map_err(|e| ModelError(e.to_string()))
    }

    pub async fn chat(
        &self,
        messages: &[Value],
        max_tokens: Option<u32>,
        temperature: f64,
        extra: Option<&Map<String, Value>>,
        timeout_override: Option<f64>,
    ) -> Result<Value, ModelError> {
        let mut body = Map::new();
        body.insert("model".into(), Value::String(self.endpoint.model.clone()));
        body.insert("messages".into(), Value::Array(messages.to_vec()));
        body.insert("temperature".into(), Value::from(temperature));
        body.insert(
            "max_tokens".into(),
            Value::from(max_tokens.unwrap_or(self.endpoint.max_tokens)),
        );
        body.insert("stream".into(), Value::Bool(false));
        if let Some(ext) = extra {
            for (k, v) in ext {
                body.insert(k.clone(), v.clone());
            }
        }

        let url = format!("{}/chat/completions", self.endpoint.base_url);
        let timeout_secs = timeout_override.unwrap_or(self.endpoint.timeout_seconds);
        let req = self.apply_auth(
            self.http
                .post(&url)
                .timeout(Duration::from_secs_f64(timeout_secs.max(1.0)))
                .json(&Value::Object(body)),
        );

        let resp = req.send().await.map_err(|e| ModelError(e.to_string()))?;
        let status = resp.status();
        let text = resp.text().await.map_err(|e| ModelError(e.to_string()))?;
        if !status.is_success() {
            let detail: String = text.chars().take(1000).collect();
            return Err(ModelError(format!("HTTP {}: {}", status.as_u16(), detail)));
        }
        serde_json::from_str(&text).map_err(|e| ModelError(e.to_string()))
    }

    pub async fn chat_stream(
        &self,
        messages: &[Value],
        max_tokens: Option<u32>,
        temperature: f64,
        extra: Option<&Map<String, Value>>,
    ) -> Result<ChunkStream, ModelError> {
        let mut body = Map::new();
        body.insert("model".into(), Value::String(self.endpoint.model.clone()));
        body.insert("messages".into(), Value::Array(messages.to_vec()));
        body.insert("temperature".into(), Value::from(temperature));
        body.insert(
            "max_tokens".into(),
            Value::from(max_tokens.unwrap_or(self.endpoint.max_tokens)),
        );
        body.insert("stream".into(), Value::Bool(true));
        if let Some(ext) = extra {
            for (k, v) in ext {
                body.insert(k.clone(), v.clone());
            }
        }

        let url = format!("{}/chat/completions", self.endpoint.base_url);
        let req = self.apply_auth(
            self.http
                .post(&url)
                .header("Accept", "text/event-stream")
                .timeout(Duration::from_secs_f64(self.endpoint.timeout_seconds.max(1.0)))
                .json(&Value::Object(body)),
        );

        let resp = req.send().await.map_err(|e| ModelError(e.to_string()))?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            let detail: String = text.chars().take(1000).collect();
            return Err(ModelError(format!("HTTP {}: {}", status.as_u16(), detail)));
        }

        let byte_stream = resp.bytes_stream();
        let stream = futures_util::stream::unfold(
            (byte_stream, String::new(), false),
            |(mut inner, mut buf, done)| async move {
                if done {
                    return None;
                }
                loop {
                    while let Some(pos) = buf.find('\n') {
                        let line = buf[..pos].trim().to_string();
                        buf.drain(..=pos);
                        if line.is_empty() || !line.starts_with("data:") {
                            continue;
                        }
                        let data_str = line[5..].trim();
                        if data_str == "[DONE]" {
                            return None;
                        }
                        if let Ok(chunk) = serde_json::from_str::<Value>(data_str) {
                            if chunk.is_object() {
                                return Some((chunk, (inner, buf, false)));
                            }
                        }
                    }
                    match inner.next().await {
                        Some(Ok(bytes)) => {
                            buf.push_str(&String::from_utf8_lossy(&bytes));
                        }
                        Some(Err(_)) | None => {
                            if !buf.trim().is_empty() {
                                let line = buf.trim().to_string();
                                buf.clear();
                                if let Some(rest) = line.strip_prefix("data:") {
                                    let data_str = rest.trim();
                                    if data_str != "[DONE]" {
                                        if let Ok(chunk) = serde_json::from_str::<Value>(data_str) {
                                            if chunk.is_object() {
                                                return Some((chunk, (inner, buf, true)));
                                            }
                                        }
                                    }
                                }
                            }
                            return None;
                        }
                    }
                }
            },
        );
        Ok(Box::pin(stream))
    }
}

pub fn assistant_text(response: &Value) -> Result<String, ModelError> {
    let content = response
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .ok_or_else(|| ModelError("模型返回结构缺少 choices[0].message.content".into()))?;
    content
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| ModelError("模型返回 content 不是文本".into()))
}
