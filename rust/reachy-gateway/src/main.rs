mod client;
mod config;
mod dev_server;
mod dev_tools;
mod orchestrator;
mod router;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use config::{default_config_path, default_root, load_config, DevInterfaceConfig};
use dev_server::{build_dev_router, DevState};
use futures_util::StreamExt;
use orchestrator::{ChatFailure, Orchestrator};
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(name = "reachy-gateway", about = "Reachy AI Rust smart routing & dev/MCP gateway")]
struct Cli {
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    root: Option<PathBuf>,
}

async fn get_health(State(orch): State<Orchestrator>) -> impl IntoResponse {
    Json(orch.health(false).await)
}

async fn get_health_deep(State(orch): State<Orchestrator>) -> impl IntoResponse {
    Json(orch.health(true).await)
}

async fn get_models() -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": "reachy-auto",
            "object": "model",
            "owned_by": "reachy-ai"
        }]
    }))
}

async fn post_route(
    State(orch): State<Orchestrator>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    let messages = payload
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let forced = payload.get("route").and_then(Value::as_str);
    let decision = orch.route(&messages, forced).await;
    Json(decision)
}

async fn post_chat_completions(
    State(orch): State<Orchestrator>,
    Json(payload): Json<Value>,
) -> Response {
    let Some(obj) = payload.as_object().cloned() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "request body must be a JSON object"})),
        )
            .into_response();
    };
    let is_stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if is_stream {
        match orch.chat_stream(obj).await {
            Ok((stream, _)) => {
                let sse_stream = stream
                    .map(|chunk| {
                        let line = format!(
                            "data: {}\n\n",
                            serde_json::to_string(&chunk).unwrap_or_else(|_| "{}".into())
                        );
                        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(line))
                    })
                    .chain(futures_util::stream::once(async {
                        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from_static(
                            b"data: [DONE]\n\n",
                        ))
                    }));
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                    .header(header::CACHE_CONTROL, "no-cache")
                    .body(Body::from_stream(sse_stream))
                    .unwrap()
            }
            Err(ChatFailure::BadRequest(msg)) => {
                (StatusCode::BAD_REQUEST, Json(json!({"error": msg}))).into_response()
            }
            Err(ChatFailure::Model(err)) => {
                (StatusCode::BAD_GATEWAY, Json(json!({"error": err.0}))).into_response()
            }
        }
    } else {
        match orch.chat(obj).await {
            Ok((resp, _)) => Json(resp).into_response(),
            Err(ChatFailure::BadRequest(msg)) => {
                (StatusCode::BAD_REQUEST, Json(json!({"error": msg}))).into_response()
            }
            Err(ChatFailure::Model(err)) => {
                (StatusCode::BAD_GATEWAY, Json(json!({"error": err.0}))).into_response()
            }
        }
    }
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let config_path = cli.config.unwrap_or_else(default_config_path);
    let root = cli.root.unwrap_or_else(default_root);

    let app_config = match load_config(&config_path) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("Failed to load config {}: {err}", config_path.display());
            std::process::exit(1);
        }
    };
    let dev_config = DevInterfaceConfig::load(&config_path);
    let orchestrator = Orchestrator::new(app_config.clone());

    let api_router = Router::new()
        .route("/health", get(get_health))
        .route("/health/deep", get(get_health_deep))
        .route("/v1/models", get(get_models))
        .route("/route", post(post_route))
        .route("/v1/route", post(post_route))
        .route("/v1/chat/completions", post(post_chat_completions))
        .with_state(orchestrator);

    let api_addr: SocketAddr = format!("{}:{}", app_config.listen_host, app_config.listen_port)
        .parse()
        .expect("valid router bind address");
    let api_listener = tokio::net::TcpListener::bind(api_addr)
        .await
        .expect("bind router listener");
    println!("Reachy AI Rust gateway: http://{api_addr}");

    let dev_handle = if dev_config.enabled {
        let token = dev_config.resolve_token(&root);
        let dev_addr: SocketAddr = format!("{}:{}", dev_config.listen_host, dev_config.listen_port)
            .parse()
            .expect("valid dev bind address");
        match tokio::net::TcpListener::bind(dev_addr).await {
            Ok(dev_listener) => {
                println!("Reachy AI Rust dev/MCP: http://{dev_addr}");
                let dev_state = DevState {
                    config: dev_config,
                    token,
                    root,
                    http: reqwest::Client::new(),
                };
                let dev_router = build_dev_router(dev_state);
                Some(tokio::spawn(async move {
                    if let Err(err) = axum::serve(
                        dev_listener,
                        dev_router.into_make_service_with_connect_info::<SocketAddr>(),
                    )
                    .await
                    {
                        eprintln!("Dev server error: {err}");
                    }
                }))
            }
            Err(err) => {
                eprintln!("Dev server bind skipped on {dev_addr}: {err}");
                None
            }
        }
    } else {
        None
    };

    if let Err(err) = axum::serve(api_listener, api_router).await {
        eprintln!("Router server error: {err}");
    }
    if let Some(handle) = dev_handle {
        handle.abort();
    }
}
