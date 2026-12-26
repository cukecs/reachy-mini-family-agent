use crate::client::{assistant_text, OpenAiCompatClient};
use crate::config::RouterConfig;
use regex::Regex;
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize)]
pub struct RouteDecision {
    pub route: String, // "local" | "cloud"
    pub confidence: f64,
    pub reason: String,
    pub source: String,
}

fn explicit_medium_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(用|调用|切到).{0,8}(大模型|后端|中等模型|R9700)|(深入|深度|严谨).{0,8}(分析|研究|推理)|全面调研|完整审计")
            .unwrap()
    })
}

fn explicit_cloud_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(用|调用|切到|交给).{0,8}(DeepSeek|深度求索)|DeepSeek.{0,8}(回答|分析|处理)")
            .unwrap()
    })
}

fn explicit_local_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(用|调用|切到|交给).{0,8}(本地模型|本机模型|9B模型)|(?:本地模型|本机模型|9B模型).{0,8}(回答|处理)")
            .unwrap()
    })
}

fn high_stakes_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)诊断|处方|剂量|急救|法律意见|诉讼|合同审查|投资建议|资产配置|税务筹划|medical diagnosis|dosage|legal advice|investment advice")
            .unwrap()
    })
}

fn complex_markers_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)架构设计|根因分析|性能调优|迁移方案|安全审计|比较.{0,10}(方案|模型)|证明|推导|长文|论文|代码库|多文件|research|benchmark|architecture|debug")
            .unwrap()
    })
}

fn simple_local_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(你好|您好|早上好|晚上好|谢谢|再见|你是谁|几点了|讲个笑话|hello|hi|thanks|thank you)[！!。.?？ ]*$")
            .unwrap()
    })
}

pub fn message_text(messages: &[Value]) -> String {
    let selected = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .or_else(|| messages.last());
    let Some(msg) = selected else {
        return String::new();
    };
    let mut chunks = Vec::new();
    match msg.get("content") {
        Some(Value::String(s)) => chunks.push(s.as_str()),
        Some(Value::Array(items)) => {
            for item in items {
                if item.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(t) = item.get("text").and_then(Value::as_str) {
                        chunks.push(t);
                    }
                }
            }
        }
        _ => {}
    }
    chunks.join("\n").trim().to_string()
}

pub fn contains_image(messages: &[Value]) -> bool {
    for msg in messages {
        if let Some(Value::Array(items)) = msg.get("content") {
            for item in items {
                if matches!(
                    item.get("type").and_then(Value::as_str),
                    Some("image_url") | Some("input_image")
                ) {
                    return true;
                }
            }
        }
    }
    false
}

#[derive(Clone)]
pub struct SmartRouter {
    local_client: OpenAiCompatClient,
    config: RouterConfig,
}

impl SmartRouter {
    pub fn new(local_client: OpenAiCompatClient, config: RouterConfig) -> Self {
        Self {
            local_client,
            config,
        }
    }

    pub async fn decide(
        &self,
        messages: &[Value],
        force_route: Option<&str>,
    ) -> RouteDecision {
        if let Some(raw_force) = force_route {
            let normalized = match raw_force {
                "deepseek" | "medium" => "cloud",
                other => other,
            };
            if normalized == "local" || normalized == "cloud" {
                return RouteDecision {
                    route: normalized.to_string(),
                    confidence: 1.0,
                    reason: "调用方强制指定".to_string(),
                    source: "override".to_string(),
                };
            }
        }

        let text = message_text(messages);
        let has_image = contains_image(messages);
        let char_len = text.chars().count();

        if explicit_cloud_re().is_match(&text) {
            return RouteDecision {
                route: "cloud".into(),
                confidence: 0.99,
                reason: "用户明确要求 DeepSeek".into(),
                source: "hard-rule".into(),
            };
        }
        if explicit_local_re().is_match(&text) {
            return RouteDecision {
                route: "local".into(),
                confidence: 0.99,
                reason: "用户明确要求默认模型".into(),
                source: "hard-rule".into(),
            };
        }
        if explicit_medium_re().is_match(&text) {
            return RouteDecision {
                route: "cloud".into(),
                confidence: 0.99,
                reason: "用户明确要求强模型或深度分析".into(),
                source: "hard-rule".into(),
            };
        }
        if high_stakes_re().is_match(&text) {
            return RouteDecision {
                route: "cloud".into(),
                confidence: 0.98,
                reason: "高风险领域需要更强推理".into(),
                source: "hard-rule".into(),
            };
        }
        if char_len >= self.config.long_input_chars {
            return RouteDecision {
                route: "cloud".into(),
                confidence: 0.92,
                reason: "输入较长，超过默认模型路由阈值".into(),
                source: "hard-rule".into(),
            };
        }
        if text.matches("```").count() >= 4 || text.matches('\n').count() >= 35 {
            return RouteDecision {
                route: "cloud".into(),
                confidence: 0.90,
                reason: "多段代码或长结构化输入".into(),
                source: "hard-rule".into(),
            };
        }
        if simple_local_re().is_match(&text) {
            return RouteDecision {
                route: "local".into(),
                confidence: 0.99,
                reason: "日常实时对话使用默认模型".into(),
                source: "hard-rule".into(),
            };
        }

        let marker_count = complex_markers_re().find_iter(&text).count();
        if marker_count >= 2 {
            return RouteDecision {
                route: "cloud".into(),
                confidence: 0.88,
                reason: "命中多个复杂任务特征".into(),
                source: "hard-rule".into(),
            };
        }

        if char_len <= 180 && marker_count == 0 {
            return RouteDecision {
                route: "local".into(),
                confidence: 0.96,
                reason: "日常实时对话使用默认模型".into(),
                source: "hard-rule".into(),
            };
        }

        self.classify_with_local(&text, has_image, marker_count)
            .await
    }

    async fn classify_with_local(
        &self,
        text: &str,
        has_image: bool,
        marker_count: usize,
    ) -> RouteDecision {
        let snippet: String = text.chars().take(2200).collect();
        let prompt = format!(
            "你是机器人请求路由器。只输出一个JSON对象，不要markdown。字段：\
route只能是\"local\"或\"cloud\"；confidence为0到1；reason不超过30个汉字。\
local是用户选择的默认模型，适合日常聊天、简单问答、单步工具和普通看图；\
cloud是用户选择的复杂/云端模型，适合复杂推理、长代码、多约束规划、严肃专业问题、深度视觉分析。\
拿不准或完成任务需要多阶段验证时选cloud。\n\
是否包含图像：{has_image}\n请求：{snippet}"
        );
        let mut extra = Map::new();
        extra.insert("response_format".into(), json!({"type": "json_object"}));
        extra.insert(
            "chat_template_kwargs".into(),
            json!({"enable_thinking": false}),
        );
        let messages = vec![json!({"role": "user", "content": prompt})];

        match self
            .local_client
            .chat(
                &messages,
                Some(160),
                0.0,
                Some(&extra),
                Some(self.config.classify_timeout_seconds),
            )
            .await
        {
            Ok(resp) => {
                if let Ok(content) = assistant_text(&resp) {
                    if let Ok(parsed) = serde_json::from_str::<Value>(content.trim()) {
                        let route = parsed.get("route").and_then(Value::as_str).unwrap_or("");
                        let confidence = parsed
                            .get("confidence")
                            .and_then(Value::as_f64)
                            .unwrap_or(-1.0);
                        let reason: String = parsed
                            .get("reason")
                            .and_then(Value::as_str)
                            .unwrap_or("本地分类器判断")
                            .chars()
                            .take(80)
                            .collect();
                        if (route == "local" || route == "cloud")
                            && (0.0..=1.0).contains(&confidence)
                        {
                            if confidence < self.config.confidence_threshold {
                                return RouteDecision {
                                    route: "cloud".into(),
                                    confidence,
                                    reason: "分类置信度不足，安全升级".into(),
                                    source: "validator".into(),
                                };
                            }
                            return RouteDecision {
                                route: route.to_string(),
                                confidence,
                                reason,
                                source: "local-classifier".into(),
                            };
                        }
                    }
                }
            }
            Err(_) => {}
        }

        if marker_count > 0 || text.chars().count() > 500 || has_image {
            RouteDecision {
                route: "cloud".into(),
                confidence: 0.60,
                reason: "分类器不可用且任务有复杂特征".into(),
                source: "fallback".into(),
            }
        } else {
            RouteDecision {
                route: "local".into(),
                confidence: 0.58,
                reason: "分类器不可用，保留本地处理".into(),
                source: "fallback".into(),
            }
        }
    }
}
