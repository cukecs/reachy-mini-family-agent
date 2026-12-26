use crate::client::{ChunkStream, ModelError, OpenAiCompatClient};
use crate::config::AppConfig;
use crate::router::{RouteDecision, SmartRouter};
use futures_util::StreamExt;
use reqwest::Client;
use serde_json::{json, Map, Value};

#[derive(Clone)]
pub struct Orchestrator {
    pub config: AppConfig,
    pub local: OpenAiCompatClient,
    pub cloud: OpenAiCompatClient,
    pub vision: OpenAiCompatClient,
    pub router: SmartRouter,
}

struct PreparedChat {
    messages: Vec<Value>,
    decision: RouteDecision,
    internal_vision: bool,
    chosen: OpenAiCompatClient,
    max_tokens: Option<u32>,
    temperature: f64,
    caller_extra: Map<String, Value>,
}

impl Orchestrator {
    pub fn new(config: AppConfig) -> Self {
        let http = Client::builder()
            .pool_max_idle_per_host(8)
            .build()
            .expect("reqwest client build");
        let local = OpenAiCompatClient::new(config.default_model.clone(), http.clone());
        let cloud = OpenAiCompatClient::new(config.cloud.clone(), http.clone());
        let vision = OpenAiCompatClient::new(config.vision_model.clone(), http);
        let router = SmartRouter::new(local.clone(), config.router.clone());
        Self {
            config,
            local,
            cloud,
            vision,
            router,
        }
    }

    pub async fn route(&self, messages: &[Value], force_route: Option<&str>) -> RouteDecision {
        self.router.decide(messages, force_route).await
    }

    async fn prepare_chat(&self, mut payload: Map<String, Value>) -> Result<PreparedChat, String> {
        let messages = payload
            .remove("messages")
            .and_then(|v| match v {
                Value::Array(arr) if !arr.is_empty() => Some(arr),
                _ => None,
            })
            .ok_or_else(|| "messages 必须是非空数组".to_string())?;

        let forced_route = payload
            .remove("route")
            .and_then(|v| v.as_str().map(|s| s.to_string()));
        let internal_vision = forced_route.as_deref() == Some("vision");
        let decision = if internal_vision {
            RouteDecision {
                route: "local".into(),
                confidence: 1.0,
                reason: "内部本机视觉前端".into(),
                source: "vision".into(),
            }
        } else {
            self.route(&messages, forced_route.as_deref()).await
        };

        let chosen = if internal_vision {
            self.vision.clone()
        } else if decision.route == "cloud" {
            self.cloud.clone()
        } else {
            self.local.clone()
        };

        payload.remove("model");
        payload.remove("stream");
        let max_tokens = payload
            .remove("max_tokens")
            .and_then(|v| v.as_u64())
            .map(|n| n as u32);
        let temperature = payload
            .remove("temperature")
            .and_then(|v| v.as_f64())
            .unwrap_or(chosen.endpoint.temperature);

        Ok(PreparedChat {
            messages,
            decision,
            internal_vision,
            chosen,
            max_tokens,
            temperature,
            caller_extra: payload,
        })
    }

    fn route_metadata(decision: &RouteDecision, chosen: &OpenAiCompatClient) -> Value {
        json!({
            "route": decision.route,
            "confidence": decision.confidence,
            "reason": decision.reason,
            "source": decision.source,
            "model_id": chosen.endpoint.endpoint_id,
            "model_name": chosen.endpoint.display_name,
        })
    }

    fn fallback_target(&self, decision: &RouteDecision) -> (OpenAiCompatClient, RouteDecision) {
        if decision.route == "cloud" {
            (
                self.local.clone(),
                RouteDecision {
                    route: "local".into(),
                    confidence: 0.50,
                    reason: "复杂/云端模型不可达，降级到默认模型".into(),
                    source: "failover".into(),
                },
            )
        } else {
            (
                self.cloud.clone(),
                RouteDecision {
                    route: "cloud".into(),
                    confidence: 0.50,
                    reason: "默认模型不可达，改用复杂/云端模型".into(),
                    source: "failover".into(),
                },
            )
        }
    }

    fn merged_extra(
        client: &OpenAiCompatClient,
        caller_extra: &Map<String, Value>,
    ) -> Map<String, Value> {
        let mut merged = client.endpoint.extra_body.clone();
        for (k, v) in caller_extra {
            merged.insert(k.clone(), v.clone());
        }
        merged
    }

    pub async fn chat(
        &self,
        payload: Map<String, Value>,
    ) -> Result<(Value, RouteDecision), ChatFailure> {
        let prep = self
            .prepare_chat(payload)
            .await
            .map_err(ChatFailure::BadRequest)?;
        let mut chosen = prep.chosen;
        let mut decision = prep.decision;

        let primary_extra = Self::merged_extra(&chosen, &prep.caller_extra);
        let mut response = match chosen
            .chat(
                &prep.messages,
                prep.max_tokens,
                prep.temperature,
                Some(&primary_extra),
                None,
            )
            .await
        {
            Ok(r) => r,
            Err(primary_err) => {
                if prep.internal_vision {
                    return Err(ChatFailure::Model(primary_err));
                }
                let (fb_client, fb_decision) = self.fallback_target(&decision);
                let fb_extra = Self::merged_extra(&fb_client, &prep.caller_extra);
                match fb_client
                    .chat(
                        &prep.messages,
                        prep.max_tokens,
                        prep.temperature,
                        Some(&fb_extra),
                        None,
                    )
                    .await
                {
                    Ok(r) => {
                        chosen = fb_client;
                        decision = fb_decision;
                        r
                    }
                    Err(_) => return Err(ChatFailure::Model(primary_err)),
                }
            }
        };

        if let Some(obj) = response.as_object_mut() {
            obj.insert(
                "reachy_router".into(),
                Self::route_metadata(&decision, &chosen),
            );
        }
        Ok((response, decision))
    }

    pub async fn chat_stream(
        &self,
        payload: Map<String, Value>,
    ) -> Result<(ChunkStream, RouteDecision), ChatFailure> {
        let prep = self
            .prepare_chat(payload)
            .await
            .map_err(ChatFailure::BadRequest)?;
        let mut chosen = prep.chosen;
        let mut decision = prep.decision;

        let primary_extra = Self::merged_extra(&chosen, &prep.caller_extra);
        let stream = match chosen
            .chat_stream(
                &prep.messages,
                prep.max_tokens,
                prep.temperature,
                Some(&primary_extra),
            )
            .await
        {
            Ok(s) => s,
            Err(primary_err) => {
                if prep.internal_vision {
                    return Err(ChatFailure::Model(primary_err));
                }
                let (fb_client, fb_decision) = self.fallback_target(&decision);
                let fb_extra = Self::merged_extra(&fb_client, &prep.caller_extra);
                match fb_client
                    .chat_stream(
                        &prep.messages,
                        prep.max_tokens,
                        prep.temperature,
                        Some(&fb_extra),
                    )
                    .await
                {
                    Ok(s) => {
                        chosen = fb_client;
                        decision = fb_decision;
                        s
                    }
                    Err(_) => return Err(ChatFailure::Model(primary_err)),
                }
            }
        };

        let metadata = Self::route_metadata(&decision, &chosen);
        let wrapped = futures_util::stream::unfold((stream, Some(metadata)), |(mut s, mut meta)| async move {
            let mut chunk = s.next().await?;
            if let Some(m) = meta.take() {
                if let Some(obj) = chunk.as_object_mut() {
                    obj.insert("reachy_router".into(), m);
                }
            }
            Some((chunk, (s, meta)))
        });
        Ok((Box::pin(wrapped), decision))
    }

    pub async fn health(&self, deep: bool) -> Value {
        if !deep {
            return json!({
                "local": {
                    "ok": true,
                    "probed": false,
                    "reason": "路由器在线；浅检查不会调用模型 API",
                    "model_id": self.config.default_model.endpoint_id,
                    "base_url": self.config.default_model.base_url,
                },
                "cloud": {
                    "probed": false,
                    "reason": "浅健康检查不会请求或唤醒复杂/云端模型",
                    "model_id": self.config.cloud.endpoint_id,
                    "base_url": self.config.cloud.base_url,
                },
            });
        }
        let mut result = Map::new();
        for (name, client) in [
            ("local", &self.local),
            ("cloud", &self.cloud),
            ("vision", &self.vision),
        ] {
            match client.health(3.0).await {
                Ok(models) => {
                    let data = models.get("data").cloned().unwrap_or_else(|| json!([]));
                    result.insert(name.into(), json!({"ok": true, "models": data}));
                }
                Err(err) => {
                    result.insert(name.into(), json!({"ok": false, "error": err.0}));
                }
            }
        }
        Value::Object(result)
    }
}

#[derive(Debug)]
pub enum ChatFailure {
    BadRequest(String),
    Model(ModelError),
}
