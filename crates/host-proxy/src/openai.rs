//! OpenAI `/v1/chat/completions` request parsing, SSE streaming, Qwen4 `<think>` /
//! `<tool_call>` formatting, and 3D mRoPE multimodal prompt preparation.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use inference::ipc::SamplingParams;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::model_store::build_session_pmi_table_with_templates;
use crate::scheduler::{ChatJob, JobEvent, PendingVision, SchedulerMsg, make_job_drafter};
use crate::server::{
    ActiveRequestGuard, ServerState, peer_disconnected, unix_ts, write_error, write_json_response,
};
use crate::tokenizer::{
    ChatDialect, ChatPart, GLIMMER_EOM, GLIMMER_EOT, GLIMMER_MESSAGE, GLIMMER_START,
    StreamDecoder, TEKKEN_ARGS, TEKKEN_TOOL_CALLS, TOK_TOOL_CALL_END, TOK_TOOL_CALL_START,
    Tokenizer, esc_glimmer_header,
};

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_TOOL_CALL_ID: AtomicU64 = AtomicU64::new(1);
static TOOL_CALL_BOOT_TAG: OnceLock<u32> = OnceLock::new();

/// Generate a globally unique OpenAI `tool_call.id` (`<= 40` ASCII chars) across turns
/// and across `host-proxy` restarts so multi-turn agents never see duplicate tool call IDs.
fn next_tool_call_id() -> String {
    let tag = *TOOL_CALL_BOOT_TAG.get_or_init(|| {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let mixed = (nanos as u64) ^ ((nanos >> 64) as u64) ^ ((std::process::id() as u64) << 16);
        (mixed ^ (mixed >> 32)) as u32
    });
    let seq = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
    format!("call_chaos_{tag:08x}_{seq}")
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<u32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
}

enum RawPart {
    Text(String),
    EscapedText(String),
    Special(u32),
    ToolName(String),
    ImageUrl { url: String, low_detail: bool },
}

fn append_assistant_tool_calls(
    dialect: ChatDialect,
    tool_calls: &[Value],
    glimmer_end_tok: u32,
    out: &mut Vec<RawPart>,
) {
    let total = tool_calls.len();
    for (ti, tc) in tool_calls.iter().enumerate() {
        let Some(func) = tc.get("function") else {
            continue;
        };
        let Some(name) = func.get("name").and_then(|s| s.as_str()) else {
            continue;
        };
        let args_val: Value = match func.get("arguments") {
            Some(Value::String(s)) => {
                serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
            }
            Some(v) => v.clone(),
            None => Value::Object(serde_json::Map::new()),
        };
        match dialect {
            ChatDialect::MistralV7 => {
                out.push(RawPart::Special(TEKKEN_TOOL_CALLS));
                out.push(RawPart::Text(name.to_string()));
                out.push(RawPart::Special(TEKKEN_ARGS));
                out.push(RawPart::Text(args_val.to_string()));
            }
            ChatDialect::MuseGlimmer => {
                let mut body = String::new();
                body.push_str("<atem:function_calls>\n<atem:invoke name=\"");
                body.push_str(name);
                body.push_str("\">\n");
                if let Value::Object(map) = args_val {
                    for (k, v) in map {
                        body.push_str("<atem:parameter name=\"");
                        body.push_str(&k);
                        body.push_str("\">");
                        match v {
                            Value::String(s) => body.push_str(&s),
                            Value::Bool(b) => body.push_str(if b { "true" } else { "false" }),
                            Value::Null => body.push_str("null"),
                            other => body.push_str(&other.to_string()),
                        }
                        body.push_str("</atem:parameter>\n");
                    }
                }
                body.push_str("</atem:invoke>\n</atem:function_calls>");
                out.push(RawPart::Special(GLIMMER_START));
                out.push(RawPart::Text(format!(
                    "assistant to={}",
                    esc_glimmer_header(name)
                )));
                out.push(RawPart::Special(GLIMMER_MESSAGE));
                out.push(RawPart::Text(body));
                out.push(RawPart::Special(if ti + 1 == total {
                    glimmer_end_tok
                } else {
                    GLIMMER_EOM
                }));
            }
            ChatDialect::Qwen4 => {
                let mut body = String::new();
                body.push_str("\n<function=");
                body.push_str(name);
                body.push_str(">\n");
                if let Value::Object(map) = args_val {
                    for (k, v) in map {
                        body.push_str("<parameter=");
                        body.push_str(&k);
                        body.push_str(">\n");
                        match v {
                            Value::String(s) => body.push_str(&s),
                            other => body.push_str(&other.to_string()),
                        }
                        body.push_str("\n</parameter>\n");
                    }
                }
                body.push_str("</function>\n");
                out.push(RawPart::Special(TOK_TOOL_CALL_START));
                out.push(RawPart::Text(body));
                out.push(RawPart::Special(TOK_TOOL_CALL_END));
                out.push(RawPart::Text("\n".to_string()));
            }
        }
    }
}

fn extract_content_parts(
    dialect: ChatDialect,
    m: &ChatMessage,
    glimmer_end_tok: u32,
    tool_id_to_name: &HashMap<String, String>,
) -> Result<Vec<RawPart>, String> {
    let mut parts = match &m.content {
        Value::String(s) => vec![RawPart::Text(s.clone())],
        Value::Array(arr) => {
            let mut ps = Vec::with_capacity(arr.len());
            for item in arr {
                let kind = item.get("type").and_then(|x| x.as_str()).unwrap_or("");
                if kind == "image_url" || kind == "input_image" || kind == "image" {
                    let img_obj = item.get("image_url");
                    let url_opt = img_obj
                        .and_then(|u| {
                            u.as_str()
                                .or_else(|| u.get("url").and_then(|s| s.as_str()))
                        })
                        .or_else(|| item.get("url").and_then(|s| s.as_str()))
                        .or_else(|| item.get("image").and_then(|s| s.as_str()));
                    let low_detail = img_obj
                        .and_then(|u| u.get("detail"))
                        .or_else(|| item.get("detail"))
                        .and_then(|d| d.as_str())
                        .is_some_and(|d| d.eq_ignore_ascii_case("low"));
                    if let Some(u) = url_opt {
                        ps.push(RawPart::ImageUrl {
                            url: u.to_string(),
                            low_detail,
                        });
                    } else {
                        return Err(format!("image content part (type={kind}) missing url"));
                    }
                } else if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    ps.push(RawPart::Text(t.to_string()));
                }
            }
            ps
        }
        _ => Vec::new(),
    };
    if dialect == ChatDialect::MuseGlimmer && m.role == "tool" {
        let resolved = m
            .name
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                m.tool_call_id
                    .as_deref()
                    .and_then(|id| tool_id_to_name.get(id).map(String::as_str))
            })
            .unwrap_or("tool");
        parts.insert(0, RawPart::ToolName(resolved.to_string()));
    }
    let glimmer_reasoning = if dialect == ChatDialect::MuseGlimmer && m.role == "assistant" {
        m.reasoning_content
            .as_deref()
            .or(m.reasoning.as_deref())
            .filter(|s| !s.is_empty())
    } else {
        None
    };
    if let Some(ref tcs) = m.tool_calls
        && !tcs.is_empty()
    {
        if dialect == ChatDialect::MuseGlimmer {
            // Render optional prior `reasoning_content` (`to=self`) and pre-tool commentary (`to=commentary`)
            // so multi-turn tool histories strictly follow the Muse Glimmer 1.5 chat template.
            let commentary: String = parts
                .iter()
                .filter_map(|p| match p {
                    RawPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect();
            parts.clear();
            if let Some(rtxt) = glimmer_reasoning {
                parts.push(RawPart::Special(GLIMMER_START));
                parts.push(RawPart::Text("assistant to=self".to_string()));
                parts.push(RawPart::Special(GLIMMER_MESSAGE));
                parts.push(RawPart::EscapedText(rtxt.to_string()));
                parts.push(RawPart::Special(GLIMMER_EOM));
            }
            if !commentary.trim().is_empty() {
                parts.push(RawPart::Special(GLIMMER_START));
                parts.push(RawPart::Text("assistant to=commentary".to_string()));
                parts.push(RawPart::Special(GLIMMER_MESSAGE));
                parts.push(RawPart::EscapedText(commentary));
                parts.push(RawPart::Special(GLIMMER_EOM));
            }
        }
        append_assistant_tool_calls(dialect, tcs, glimmer_end_tok, &mut parts);
    } else if let Some(rtxt) = glimmer_reasoning {
        let body: String = parts
            .iter()
            .filter_map(|p| match p {
                RawPart::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        parts.clear();
        parts.push(RawPart::Special(GLIMMER_START));
        parts.push(RawPart::Text("assistant to=self".to_string()));
        parts.push(RawPart::Special(GLIMMER_MESSAGE));
        parts.push(RawPart::EscapedText(rtxt.to_string()));
        parts.push(RawPart::Special(GLIMMER_EOM));
        if !body.is_empty() {
            parts.push(RawPart::Special(GLIMMER_START));
            parts.push(RawPart::Text("assistant to=user".to_string()));
            parts.push(RawPart::Special(GLIMMER_MESSAGE));
            parts.push(RawPart::EscapedText(body));
            parts.push(RawPart::Special(GLIMMER_EOT));
        }
    }
    Ok(parts)
}

/// Build Qwen3-VL/Qwen4 exact 3D mRoPE positions `[pos_t, pos_h, pos_w]` and `rope_delta`.
fn build_mrope_positions(
    prompt_len: usize,
    image_grids: &[(usize, u32, u32)], // (start_idx, llm_h, llm_w)
) -> (Vec<[u32; 3]>, i32) {
    let mut pos_thw = vec![[0u32; 3]; prompt_len];
    let mut cur_pos: u32 = 0;
    let mut i = 0usize;
    let mut img_i = 0usize;
    while i < prompt_len {
        if img_i < image_grids.len() && image_grids[img_i].0 == i {
            let (_, llm_h, llm_w) = image_grids[img_i];
            let n = (llm_h as usize) * (llm_w as usize);
            let mut k = 0usize;
            for r in 0..llm_h {
                for c in 0..llm_w {
                    if i + k < prompt_len {
                        pos_thw[i + k] = [cur_pos, cur_pos + r, cur_pos + c];
                    }
                    k += 1;
                }
            }
            cur_pos += llm_h.max(llm_w);
            i += n;
            img_i += 1;
        } else {
            pos_thw[i] = [cur_pos, cur_pos, cur_pos];
            cur_pos += 1;
            i += 1;
        }
    }
    let rope_delta = (cur_pos as i32) - (prompt_len as i32);
    (pos_thw, rope_delta)
}

struct SseChunkWriter<'a> {
    stream: &'a mut TcpStream,
    req_id: &'a str,
    created: u64,
    model_id: &'a str,
    headers_sent: bool,
}

impl<'a> SseChunkWriter<'a> {
    fn new(stream: &'a mut TcpStream, req_id: &'a str, created: u64, model_id: &'a str) -> Self {
        Self {
            stream,
            req_id,
            created,
            model_id,
            headers_sent: false,
        }
    }

    fn write_chunk(&mut self, body: &Value) -> std::io::Result<()> {
        let line = format!("data: {body}\n\n");
        self.stream.write_all(line.as_bytes())?;
        self.stream.flush()
    }

    fn send_headers_and_role(&mut self) -> std::io::Result<()> {
        if !self.headers_sent {
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            self.stream.write_all(hdr.as_bytes())?;
            self.headers_sent = true;
            self.send_delta(json!({"role": "assistant"}))?;
        }
        Ok(())
    }

    fn send_delta(&mut self, delta: Value) -> std::io::Result<()> {
        let chunk = json!({
            "id": self.req_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model_id,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": Value::Null,
            }]
        });
        self.write_chunk(&chunk)
    }

    fn send_final(&mut self, finish_reason: &str, usage: Option<Value>) {
        let fin = json!({
            "id": self.req_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model_id,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason,
            }],
            "usage": usage.unwrap_or(Value::Null),
        });
        let _ = self.write_chunk(&fin);
        let _ = self.stream.write_all(b"data: [DONE]\n\n");
        let _ = self.stream.flush();
    }
}

struct ChatMeta {
    req_id: String,
    created: u64,
    model_id: String,
    prompt_len: usize,
    enable_thinking: bool,
    has_tools: bool,
    is_stream: bool,
    include_usage: bool,
}

fn prepare_chat_job(
    state: &ServerState,
    body: &[u8],
    cancelled: Arc<AtomicBool>,
    tx: mpsc::Sender<JobEvent>,
) -> Result<(ChatMeta, ChatJob), (&'static str, String)> {
    let req: ChatRequest = serde_json::from_slice(body)
        .map_err(|e| ("400 Bad Request", format!("invalid JSON: {e}")))?;
    if req.messages.is_empty() {
        return Err(("400 Bad Request", "messages must be non-empty".into()));
    }

    let model_id = req.model.unwrap_or_else(|| state.model_name.clone());
    let mut enable_thinking = !model_id.ends_with("-nothink");
    if let Some(ref eff) = req.reasoning_effort
        && (eff.eq_ignore_ascii_case("off") || eff.eq_ignore_ascii_case("none"))
    {
        enable_thinking = false;
    }
    if let Some(ref kwargs) = req.chat_template_kwargs
        && let Some(b) = kwargs.get("enable_thinking").and_then(|v| v.as_bool())
    {
        enable_thinking = b;
    }

    let tools_json: Vec<String> = req
        .tools
        .as_ref()
        .map(|ts| ts.iter().map(|t| t.to_string()).collect())
        .unwrap_or_default();

    let dialect = state.tokenizer.dialect();
    let mut tool_id_to_name: HashMap<String, String> = HashMap::new();
    for m in &req.messages {
        if let Some(ref tcs) = m.tool_calls {
            for tc in tcs {
                if let (Some(id), Some(name)) = (
                    tc.get("id").and_then(Value::as_str),
                    tc.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str),
                ) {
                    tool_id_to_name.insert(id.to_string(), name.to_string());
                }
            }
        }
    }
    let mut raw_msgs: Vec<(String, Vec<RawPart>)> = Vec::with_capacity(req.messages.len());
    for (mi, m) in req.messages.iter().enumerate() {
        let same_next = req
            .messages
            .get(mi + 1)
            .is_some_and(|n| n.role == m.role);
        let glimmer_end_tok = if same_next { GLIMMER_EOM } else { GLIMMER_EOT };
        let parts = extract_content_parts(dialect, m, glimmer_end_tok, &tool_id_to_name)
            .map_err(|e| ("400 Bad Request", e))?;
        raw_msgs.push((m.role.clone(), parts));
    }
    let has_images = raw_msgs
        .iter()
        .any(|(_, parts)| parts.iter().any(|p| matches!(p, RawPart::ImageUrl { .. })));

    if has_images && (!state.vision_enabled || state.vision_backend.is_none()) {
        return Err((
            "400 Bad Request",
            "vision encoder is not enabled on this endpoint".into(),
        ));
    }

    let mut prep_imgs = Vec::new();
    let mut chat_msgs: Vec<(String, Vec<ChatPart>)> = Vec::with_capacity(raw_msgs.len());
    for (role, parts) in raw_msgs {
        let mut out_parts = Vec::with_capacity(parts.len());
        for part in parts {
            match part {
                RawPart::Text(t) => out_parts.push(ChatPart::Text(t)),
                RawPart::EscapedText(t) => out_parts.push(ChatPart::EscapedText(t)),
                RawPart::Special(id) => out_parts.push(ChatPart::Special(id)),
                RawPart::ToolName(n) => out_parts.push(ChatPart::ToolName(n)),
                RawPart::ImageUrl { url, low_detail } => {
                    let cap = if low_detail {
                        state.vision_max_pixels.min(262_144)
                    } else {
                        state.vision_max_pixels
                    };
                    let backend = state.vision_backend.ok_or_else(|| {
                        ("400 Bad Request", "vision encoder is not enabled on this endpoint".into())
                    })?;
                    let prep = backend.preprocess_image_url(&url, cap).map_err(|e| {
                        ("400 Bad Request", format!("image preprocess failed: {e}"))
                    })?;
                    let llm_h = (prep.grid_h / 2) as usize;
                    let llm_w = (prep.grid_w / 2) as usize;
                    prep_imgs.push(prep);
                    out_parts.push(ChatPart::ImageTokens { llm_h, llm_w });
                }
            }
        }
        chat_msgs.push((role, out_parts));
    }

    let current_date = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|kw| kw.get("current_date"))
        .and_then(Value::as_str);
    let (prompt_tokens, starts) = state.tokenizer.encode_chat(
        &chat_msgs,
        enable_thinking,
        req.reasoning_effort.as_deref(),
        current_date,
        &tools_json,
    );
    let vision_payload = if prep_imgs.is_empty() {
        None
    } else {
        let mut images = Vec::with_capacity(prep_imgs.len());
        let mut grids = Vec::with_capacity(prep_imgs.len());
        for (prep, start_idx) in prep_imgs.into_iter().zip(starts.into_iter()) {
            let llm_h = prep.grid_h / 2;
            let llm_w = prep.grid_w / 2;
            grids.push((start_idx, llm_h, llm_w));
            images.push((start_idx, prep));
        }
        let (pos_thw, rope_delta) = if state.vision_backend.is_some_and(|b| b.uses_mrope()) {
            build_mrope_positions(prompt_tokens.len(), &grids)
        } else {
            (Vec::new(), 0)
        };
        Some(PendingVision {
            images,
            pos_thw,
            rope_delta,
        })
    };

    let prompt_len = prompt_tokens.len();
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(state.default_max_tokens)
        .clamp(1, state.max_gen_tokens);
    let temperature = req.temperature.unwrap_or(state.default_sampling.temperature);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err((
            "400 Bad Request",
            "temperature must be finite and >= 0.0".into(),
        ));
    }
    let top_p = req.top_p.unwrap_or(state.default_sampling.top_p);
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(("400 Bad Request", "top_p must be finite and in (0.0, 1.0]".into()));
    }
    let top_k = req.top_k.unwrap_or(state.default_sampling.top_k);
    let min_p = req.min_p.unwrap_or(state.default_sampling.min_p);
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err(("400 Bad Request", "min_p must be finite and in [0.0, 1.0]".into()));
    }
    let presence_penalty = req
        .presence_penalty
        .unwrap_or(state.default_sampling.presence_penalty);
    if !presence_penalty.is_finite() || !(-2.0..=2.0).contains(&presence_penalty) {
        return Err((
            "400 Bad Request",
            "presence_penalty must be finite and in [-2.0, 2.0]".into(),
        ));
    }
    let frequency_penalty = req
        .frequency_penalty
        .unwrap_or(state.default_sampling.frequency_penalty);
    if !frequency_penalty.is_finite() || !(-2.0..=2.0).contains(&frequency_penalty) {
        return Err((
            "400 Bad Request",
            "frequency_penalty must be finite and in [-2.0, 2.0]".into(),
        ));
    }
    let sampling = SamplingParams {
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        frequency_penalty,
    };
    let req_seq = NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed);
    let seed = req.seed.unwrap_or_else(|| {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or_else(|_| unix_ts());
        let mut z = nanos ^ req_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)).max(1)
    });
    let is_stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .is_some_and(|o| o.include_usage);

    // Normalize loop_depth to the effective execution mode so prefix cache keys never miss on 0 vs 1/3.
    let loop_tag = model_id.strip_suffix("-nothink").unwrap_or(&model_id);
    let raw_loop_depth = if loop_tag.ends_with("-fast") || loop_tag.ends_with("-t1") {
        1u32
    } else if loop_tag.ends_with("-loop") || loop_tag.ends_with("-t3") {
        3u32
    } else {
        state.default_loop_depth
    };
    let req_loop_depth = if !state.model.has_loop_adapter() || raw_loop_depth == 1 {
        1u32
    } else if raw_loop_depth == 0 {
        state
            .model
            .header()
            .map(|h| h.loop_adapter.num_passes.max(1))
            .unwrap_or(1)
    } else {
        raw_loop_depth
    };

    let req_id = format!("chatcmpl-chaos-{}-{req_seq}", unix_ts());
    let created = unix_ts();
    let eos_id = state
        .model
        .header()
        .map(|h| h.ple_eos_token_id)
        .unwrap_or_else(|| state.tokenizer.eos_token_id());

    // Identify semantic message boundaries (system+tools end + before last user turn) so shared prefixes cache cleanly.
    let turn_tok = state.tokenizer.turn_boundary_token_id();
    let im_starts: Vec<usize> = prompt_tokens
        .iter()
        .enumerate()
        .filter_map(|(idx, &t)| if t == turn_tok { Some(idx) } else { None })
        .collect();
    let mut split_points: Vec<usize> = Vec::new();
    if im_starts.len() >= 2 && im_starts[1] >= 64 {
        split_points.push(im_starts[1]);
    }
    // Last `<|im_start|>` is `assistant`; second-to-last is the latest user message.
    if im_starts.len() >= 3 {
        let before_last_user = im_starts[im_starts.len() - 2];
        if before_last_user >= 64 {
            split_points.push(before_last_user);
        }
    }

    let tool_templates = build_tool_grammar_templates(req.tools.as_deref(), &state.tokenizer);

    // Off-thread job prep (`v0.22.0`): build the per-request SuffixDrafter and initial DForkTree
    // session PMI table on this HTTP thread so admission on the single GPU scheduler thread incurs
    // zero 15-35 ms hash-table build / rehash bubbles while other slots are streaming decode.
    let is_glimmer = state.model.engine_kind() == inference::ipc::EngineKind::Glimmer;
    let drafter = make_job_drafter(
        &prompt_tokens,
        tool_templates.clone(),
        max_tokens,
        state.digit0,
        state.host_draft_enabled,
        is_glimmer,
    );
    let initial_pmi_table = if is_glimmer && state.model.spec_draft_len() > 0 {
        Some(build_session_pmi_table_with_templates(&prompt_tokens, &tool_templates))
    } else {
        None
    };

    let meta = ChatMeta {
        req_id,
        created,
        model_id,
        prompt_len,
        enable_thinking,
        has_tools: !tools_json.is_empty(),
        is_stream,
        include_usage,
    };
    let job = ChatJob {
        prompt_tokens,
        vision: vision_payload,
        split_points,
        tool_templates,
        drafter,
        initial_pmi_table,
        max_tokens,
        sampling,
        seed,
        loop_depth: req_loop_depth,
        eos_id,
        stop_tokens: state.tokenizer.stop_token_ids(),
        created_at: Instant::now(),
        cancelled,
        tx,
    };
    Ok((meta, job))
}

struct CompletionOutcome {
    ttft_ms: f64,
    prefill_gpu_ns: u64,
    cached_tokens: usize,
    cache_restore_ms: f64,
    decode_t0: Instant,
    full_think: String,
    full_content: String,
    streamed_tool_calls: usize,
    comp_tokens: u32,
    decode_gpu_ns: u64,
    spec_rounds: u32,
    spec_accepted: u32,
    finish_reason: &'static str,
}

/// Detects both exact repeating token cycles and quasi-periodic high-repetition loops
/// (e.g. numbered lines repeating the same template) in reasoning or content output.
struct OutputLoopGuard {
    tail: Vec<u32>,
    since_check: usize,
    min_run_tokens: usize,
    min_repeats: usize,
    ngram_window: usize,
    ngram_repeat_pct: usize,
    ngram_uniq_pct: usize,
}

impl OutputLoopGuard {
    const MAX_TAIL: usize = 1536;
    const MAX_PERIOD: usize = 128;
    const NGRAM_HISTORY: usize = 512;
    const NGRAM_LEN: usize = 5;

    fn for_thinking() -> Self {
        Self {
            tail: Vec::with_capacity(Self::MAX_TAIL),
            since_check: 0,
            min_run_tokens: 256,
            min_repeats: 6,
            ngram_window: 256,
            ngram_repeat_pct: 65,
            ngram_uniq_pct: 40,
        }
    }

    fn for_content() -> Self {
        Self {
            tail: Vec::with_capacity(Self::MAX_TAIL),
            since_check: 0,
            min_run_tokens: 384,
            min_repeats: 8,
            ngram_window: 384,
            ngram_repeat_pct: 68,
            ngram_uniq_pct: 38,
        }
    }

    fn clear(&mut self) {
        self.tail.clear();
        self.since_check = 0;
    }

    #[inline]
    fn hash_ngram(s: &[u32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &tok in s {
            h ^= tok as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    fn push_and_check(&mut self, tok: u32) -> bool {
        if self.tail.len() == Self::MAX_TAIL {
            self.tail.drain(..Self::MAX_TAIL / 3);
        }
        self.tail.push(tok);
        self.since_check += 1;
        if self.since_check < 16 || self.tail.len() < self.min_run_tokens {
            return false;
        }
        self.since_check = 0;
        let n = self.tail.len();
        // 1. Exact periodic cycle check (`1 <= p <= 128`)
        let max_p = Self::MAX_PERIOD.min(n / self.min_repeats);
        for p in 1..=max_p {
            let need = self.min_run_tokens.max(p * self.min_repeats);
            if n < need {
                continue;
            }
            let start = n - need;
            let mut matched = true;
            for i in (start + p)..n {
                if self.tail[i] != self.tail[i - p] {
                    matched = false;
                    break;
                }
            }
            if matched {
                return true;
            }
        }
        // 2. Quasi-periodic 8-gram repetition check (catches slightly varying numbered/template loops)
        let need_ng = Self::NGRAM_HISTORY + self.ngram_window;
        if n >= need_ng {
            let win_start = n - self.ngram_window;
            let hist_start = win_start - Self::NGRAM_HISTORY;
            let mut hist = HashSet::with_capacity(Self::NGRAM_HISTORY);
            for i in hist_start..=(win_start - Self::NGRAM_LEN) {
                hist.insert(Self::hash_ngram(&self.tail[i..i + Self::NGRAM_LEN]));
            }
            let total = self.ngram_window - Self::NGRAM_LEN + 1;
            let mut hits = 0usize;
            let mut uniq = HashSet::with_capacity(total);
            for i in win_start..=(n - Self::NGRAM_LEN) {
                let h = Self::hash_ngram(&self.tail[i..i + Self::NGRAM_LEN]);
                uniq.insert(h);
                if hist.contains(&h) {
                    hits += 1;
                }
            }
            if hits * 100 >= total * self.ngram_repeat_pct
                && uniq.len() * 100 <= total * self.ngram_uniq_pct
            {
                return true;
            }
        }
        false
    }
}

fn run_completion_stream(
    stream: &mut TcpStream,
    state: &ServerState,
    prep: &ChatMeta,
    ev_rx: mpsc::Receiver<JobEvent>,
    cancelled: &AtomicBool,
) -> Option<CompletionOutcome> {
    let mut sse = SseChunkWriter::new(stream, &prep.req_id, prep.created, &prep.model_id);
    let mut ttft_ms = 0.0f64;
    let mut prefill_gpu_ns = 0u64;
    let mut cached_tokens = 0usize;
    let mut cache_restore_ms = 0.0f64;
    let mut decode_t0 = Instant::now();

    let mut in_think = state.tokenizer.starts_in_think(prep.enable_thinking);
    let mut in_tool_call = false;
    let mut tool_call_buf = String::new();
    let mut streamed_tool_calls = 0usize;
    let mut dec_think = StreamDecoder::new();
    let mut dec_content = StreamDecoder::new();
    let mut full_think = String::new();
    let mut full_content = String::new();
    // Muse Glimmer 1.5 recipient header state machine (`to=self|commentary|user|<tool>`).
    let is_glimmer = state.tokenizer.dialect() == ChatDialect::MuseGlimmer;
    // When thinking is enabled OR tools are offered, prompt ends with `<|start|>assistant`
    // (expecting header ` to=...<|message|>`). Only when thinking is disabled AND no tools are
    // offered does the prompt prefill `<|start|>assistant to=user<|message|>`.
    let mut gl_in_header = is_glimmer && (prep.enable_thinking || prep.has_tools);
    let mut gl_header_buf = String::new();
    let mut gl_in_tool = false;
    let mut comp_tokens = 0u32;
    let mut think_tokens = 0u32;
    let mut think_guard = OutputLoopGuard::for_thinking();
    let mut content_guard = OutputLoopGuard::for_content();
    let mut decode_gpu_ns = 0u64;
    let mut spec_rounds = 0u32;
    let mut spec_accepted = 0u32;
    let mut finish_reason = "length";

    loop {
        let ev = match ev_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(ev) => ev,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if peer_disconnected(sse.stream) {
                    cancelled.store(true, Ordering::Relaxed);
                    return None;
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        match ev {
            JobEvent::Error(e) => {
                if e == "client disconnected" {
                    return None;
                }
                state
                    .metrics
                    .requests_errors_total
                    .fetch_add(1, Ordering::Relaxed);
                if !sse.headers_sent {
                    let (status, msg) = if let Some(rest) = e.strip_prefix("400:") {
                        ("400 Bad Request", rest)
                    } else {
                        ("500 Internal Server Error", e.as_str())
                    };
                    write_error(sse.stream, status, msg);
                } else {
                    eprintln!("[http] mid-stream error: {e}");
                }
                return None;
            }
            JobEvent::PrefillDone {
                ttft_ms: t,
                prefill_gpu_ns: p_ns,
                cached_tokens: c_tok,
                cache_restore_ms: r_ms,
            } => {
                ttft_ms = t;
                prefill_gpu_ns = p_ns;
                cached_tokens = c_tok;
                cache_restore_ms = r_ms;
                decode_t0 = Instant::now();
                if prep.is_stream && sse.send_headers_and_role().is_err() {
                    return None;
                }
            }
            JobEvent::Token {
                tok: cur_tok,
                gpu_ns,
                spec_round_inc,
                spec_acc_inc,
            } => {
                decode_gpu_ns = decode_gpu_ns.saturating_add(gpu_ns);
                spec_rounds += spec_round_inc;
                spec_accepted += spec_acc_inc;
                comp_tokens += 1;

                if is_glimmer {
                    if cur_tok == GLIMMER_START {
                        gl_in_header = true;
                        gl_header_buf.clear();
                    } else if cur_tok == GLIMMER_MESSAGE {
                        let recip = gl_header_buf
                            .trim()
                            .rsplit_once("to=")
                            .map(|(_, r)| r.trim().to_string())
                            .unwrap_or_else(|| "user".to_string());
                        gl_in_header = false;
                        gl_header_buf.clear();
                        match recip.as_str() {
                            "self" => {
                                in_think = true;
                                gl_in_tool = false;
                            }
                            "user" | "commentary" => {
                                in_think = false;
                                gl_in_tool = false;
                            }
                            _ => {
                                in_think = false;
                                gl_in_tool = true;
                                tool_call_buf.clear();
                            }
                        }
                    } else if cur_tok == GLIMMER_EOM || cur_tok == GLIMMER_EOT {
                        if gl_in_tool && !tool_call_buf.is_empty() {
                            let (clean, parsed) = parse_glimmer_tool_calls(&tool_call_buf);
                            if !clean.is_empty() {
                                full_content.push_str(&clean);
                                if prep.is_stream
                                    && sse.send_delta(json!({"content": clean})).is_err()
                                {
                                    return None;
                                }
                            }
                            for mut tc in parsed {
                                if tc.get("id").and_then(Value::as_str).is_none_or(str::is_empty) {
                                    tc["id"] = json!(next_tool_call_id());
                                }
                                tc["index"] = json!(streamed_tool_calls);
                                streamed_tool_calls += 1;
                                if prep.is_stream
                                    && sse.send_delta(json!({"tool_calls": [tc]})).is_err()
                                {
                                    return None;
                                }
                            }
                            if !prep.is_stream {
                                full_content.push_str(&tool_call_buf);
                            }
                            tool_call_buf.clear();
                        }
                        in_think = false;
                        gl_in_tool = false;
                        gl_in_header = true;
                        gl_header_buf.clear();
                    } else if gl_in_header {
                        let bytes = state.tokenizer.token_bytes(cur_tok);
                        gl_header_buf.push_str(&String::from_utf8_lossy(bytes));
                    } else {
                        let bytes = state.tokenizer.token_bytes(cur_tok);
                        if in_think {
                            let s = dec_think.push(bytes);
                            full_think.push_str(&s);
                            if prep.is_stream
                                && !s.is_empty()
                                && sse.send_delta(json!({"reasoning_content": s})).is_err()
                            {
                                return None;
                            }
                        } else if gl_in_tool {
                            let s = dec_content.push(bytes);
                            tool_call_buf.push_str(&s);
                        } else {
                            let s = dec_content.push(bytes);
                            full_content.push_str(&s);
                            if prep.is_stream
                                && !s.is_empty()
                                && sse.send_delta(json!({"content": s})).is_err()
                            {
                                return None;
                            }
                        }
                    }
                } else if state.tokenizer.think_end_token_id() == Some(cur_tok) {
                    in_think = false;
                } else if state.tokenizer.think_start_token_id() == Some(cur_tok) {
                    in_think = true;
                } else {
                    let bytes = state.tokenizer.token_bytes(cur_tok);
                    let piece = if in_think {
                        let s = dec_think.push(bytes);
                        full_think.push_str(&s);
                        s
                    } else {
                        let s = dec_content.push(bytes);
                        full_content.push_str(&s);
                        s
                    };
                    if prep.is_stream && !piece.is_empty() {
                        if in_think {
                            if sse.send_delta(json!({"reasoning_content": piece})).is_err() {
                                return None;
                            }
                        } else if state.tokenizer.dialect() == ChatDialect::MistralV7 {
                            if in_tool_call
                                || cur_tok == TEKKEN_TOOL_CALLS
                                || piece.contains("[TOOL_CALLS]")
                                || ends_with_partial_tag(&piece, "[TOOL_CALLS]")
                            {
                                tool_call_buf.push_str(&piece);
                                let mut prefix = String::new();
                                let mut parsed = Vec::new();
                                in_tool_call = drain_mistral_tool_calls(
                                    &mut tool_call_buf,
                                    &mut prefix,
                                    &mut parsed,
                                );
                                if !prefix.is_empty()
                                    && sse.send_delta(json!({"content": prefix})).is_err()
                                {
                                    return None;
                                }
                                for mut tc in parsed {
                                    if tc.get("id").and_then(Value::as_str).is_none_or(str::is_empty) {
                                        tc["id"] = json!(next_tool_call_id());
                                    }
                                    tc["index"] = json!(streamed_tool_calls);
                                    streamed_tool_calls += 1;
                                    if sse.send_delta(json!({"tool_calls": [tc]})).is_err() {
                                        return None;
                                    }
                                }
                            } else if sse.send_delta(json!({"content": piece})).is_err() {
                                return None;
                            }
                        } else if in_tool_call || piece.contains("<tool_call>") {
                            in_tool_call = true;
                            tool_call_buf.push_str(&piece);
                            if tool_call_buf.contains("</tool_call>") {
                                let (surrounding, parsed) = parse_qwen4_tool_calls(&tool_call_buf);
                                if !surrounding.is_empty()
                                    && sse.send_delta(json!({"content": surrounding})).is_err()
                                {
                                    return None;
                                }
                                for mut tc in parsed {
                                    if tc.get("id").and_then(Value::as_str).is_none_or(str::is_empty) {
                                        tc["id"] = json!(next_tool_call_id());
                                    }
                                    tc["index"] = json!(streamed_tool_calls);
                                    streamed_tool_calls += 1;
                                    if sse.send_delta(json!({"tool_calls": [tc]})).is_err() {
                                        return None;
                                    }
                                }
                                tool_call_buf.clear();
                                in_tool_call = false;
                            }
                        } else if sse.send_delta(json!({"content": piece})).is_err() {
                            return None;
                        }
                    }
                }
                if in_think {
                    if !content_guard.tail.is_empty() {
                        content_guard.clear();
                    }
                    think_tokens += 1;
                    let hit_budget = state.max_thinking_tokens > 0
                        && think_tokens >= state.max_thinking_tokens;
                    let hit_loop =
                        state.loop_guard_enabled && think_guard.push_and_check(cur_tok);
                    if hit_budget || hit_loop {
                        eprintln!(
                            "[http] req={} stopped by {} at comp={} think={}",
                            prep.req_id,
                            if hit_loop { "think_loop_guard" } else { "max_thinking_tokens" },
                            comp_tokens,
                            think_tokens,
                        );
                        cancelled.store(true, Ordering::Relaxed);
                        finish_reason = "length";
                        break;
                    }
                } else {
                    if !think_guard.tail.is_empty() {
                        think_guard.clear();
                    }
                    if !gl_in_tool && !in_tool_call && !gl_in_header {
                        if state.loop_guard_enabled && content_guard.push_and_check(cur_tok) {
                            eprintln!(
                                "[http] req={} stopped by content_loop_guard at comp={} think={}",
                                prep.req_id, comp_tokens, think_tokens,
                            );
                            cancelled.store(true, Ordering::Relaxed);
                            finish_reason = "length";
                            break;
                        }
                    } else if !content_guard.tail.is_empty() {
                        content_guard.clear();
                    }
                }
            }
            JobEvent::Done { finish_reason: fr } => {
                finish_reason = fr;
                break;
            }
        }
    }

    let tail_t = dec_think.flush();
    let tail_c = dec_content.flush();
    full_think.push_str(&tail_t);
    if is_glimmer && gl_in_tool {
        tool_call_buf.push_str(&tail_c);
        if !prep.is_stream && !tool_call_buf.is_empty() {
            full_content.push_str(&tool_call_buf);
            tool_call_buf.clear();
        }
    } else {
        full_content.push_str(&tail_c);
    }
    if prep.is_stream {
        if !tail_t.is_empty() {
            let _ = sse.send_delta(json!({"reasoning_content": tail_t}));
        }
        let mut flush_content = String::new();
        if !tool_call_buf.is_empty() || (!gl_in_tool && !tail_c.is_empty()) {
            if !gl_in_tool {
                tool_call_buf.push_str(&tail_c);
            }
            if state.tokenizer.dialect() == ChatDialect::MistralV7
                || state.tokenizer.dialect() == ChatDialect::MuseGlimmer
            {
                let (clean, parsed) = if is_glimmer {
                    parse_glimmer_tool_calls(&tool_call_buf)
                } else {
                    parse_mistral_tool_calls(&tool_call_buf)
                };
                if !clean.is_empty() {
                    flush_content.push_str(&clean);
                }
                for mut tc in parsed {
                    if tc.get("id").and_then(Value::as_str).is_none_or(str::is_empty) {
                        tc["id"] = json!(next_tool_call_id());
                    }
                    tc["index"] = json!(streamed_tool_calls);
                    streamed_tool_calls += 1;
                    let _ = sse.send_delta(json!({"tool_calls": [tc]}));
                }
                tool_call_buf.clear();
            } else {
                flush_content.push_str(&tool_call_buf);
                tool_call_buf.clear();
            }
        }
        if !flush_content.is_empty() {
            let _ = sse.send_delta(json!({"content": flush_content}));
        }
        if !sse.headers_sent {
            let _ = sse.send_delta(json!({}));
        }
    }

    Some(CompletionOutcome {
        ttft_ms,
        prefill_gpu_ns,
        cached_tokens,
        cache_restore_ms,
        decode_t0,
        full_think,
        full_content,
        streamed_tool_calls,
        comp_tokens,
        decode_gpu_ns,
        spec_rounds,
        spec_accepted,
        finish_reason,
    })
}

fn finalize_completion_response(
    stream: &mut TcpStream,
    state: &ServerState,
    prep: &ChatMeta,
    out: CompletionOutcome,
) {
    let decode_sec = out.decode_t0.elapsed().as_secs_f64().max(1e-6);
    let decode_tps = (out.comp_tokens as f64) / decode_sec;
    let total_tokens = prep.prompt_len + (out.comp_tokens as usize);
    let pm = &state.metrics;
    pm.prompt_tokens_total.fetch_add(prep.prompt_len as u64, Ordering::Relaxed);
    pm.completion_tokens_total.fetch_add(out.comp_tokens as u64, Ordering::Relaxed);
    if out.cached_tokens > 0 {
        pm.prefix_hits_total.fetch_add(1, Ordering::Relaxed);
        pm.prefix_cached_tokens_total.fetch_add(out.cached_tokens as u64, Ordering::Relaxed);
    }
    if out.spec_rounds > 0 {
        pm.spec_rounds_total.fetch_add(out.spec_rounds as u64, Ordering::Relaxed);
        pm.spec_accepted_tokens_total.fetch_add(out.spec_accepted as u64, Ordering::Relaxed);
    }
    if out.comp_tokens > 0 {
        pm.last_decode_tps_milli.store((decode_tps * 1000.0) as u64, Ordering::Relaxed);
    }
    let avg_acc = if out.spec_rounds > 0 {
        (out.spec_accepted as f64) / (out.spec_rounds as f64)
    } else {
        1.0
    };
    let spec_block = if state.tokenizer.dialect() == ChatDialect::MuseGlimmer { 16 } else { 8 };
    eprintln!(
        "[req]  prompt={} tok (cached={} tok, restore={:.2}ms, {:.1}ms TTFT)  gen={} tok ({:.1} tok/s wall, {:.1} tok/s GPU, df2_acc={:.2}/{})  finish={}",
        prep.prompt_len,
        out.cached_tokens,
        out.cache_restore_ms,
        out.ttft_ms,
        out.comp_tokens,
        decode_tps,
        if out.decode_gpu_ns > 0 {
            ((out.comp_tokens.saturating_sub(1)) as f64) / ((out.decode_gpu_ns as f64) * 1e-9)
        } else {
            0.0
        },
        avg_acc,
        spec_block,
        out.finish_reason
    );

    let usage_json = json!({
        "prompt_tokens": prep.prompt_len,
        "completion_tokens": out.comp_tokens,
        "total_tokens": total_tokens,
        "prompt_tokens_details": {
            "cached_tokens": out.cached_tokens,
        },
    });

    if prep.is_stream {
        let final_finish = if out.streamed_tool_calls > 0 && out.finish_reason == "stop" {
            "tool_calls"
        } else {
            out.finish_reason
        };
        let mut sse = SseChunkWriter::new(stream, &prep.req_id, prep.created, &prep.model_id);
        sse.send_final(final_finish, prep.include_usage.then_some(usage_json));
    } else {
        let (clean_content, tool_calls) = match state.tokenizer.dialect() {
            ChatDialect::Qwen4 => parse_qwen4_tool_calls(&out.full_content),
            ChatDialect::MistralV7 => parse_mistral_tool_calls(&out.full_content),
            ChatDialect::MuseGlimmer => parse_glimmer_tool_calls(&out.full_content),
        };
        let final_finish = if !tool_calls.is_empty() && out.finish_reason == "stop" {
            "tool_calls"
        } else {
            out.finish_reason
        };
        let mut msg = json!({
            "role": "assistant",
            "content": if clean_content.is_empty() && !tool_calls.is_empty() { Value::Null } else { json!(clean_content) },
        });
        if !tool_calls.is_empty() {
            msg["tool_calls"] = json!(tool_calls);
        }
        if !out.full_think.is_empty() {
            msg["reasoning_content"] = json!(out.full_think);
        }
        let resp = json!({
            "id": prep.req_id,
            "object": "chat.completion",
            "created": prep.created,
            "model": prep.model_id,
            "choices": [{
                "index": 0,
                "message": msg,
                "finish_reason": final_finish,
            }],
            "usage": usage_json,
            "timings": {
                "ttft_ms": out.ttft_ms,
                "prefill_gpu_ms": (out.prefill_gpu_ns as f64) * 1e-6,
                "cache_restore_ms": out.cache_restore_ms,
                "prefix_hit_tokens": out.cached_tokens,
                "decode_gpu_ms": (out.decode_gpu_ns as f64) * 1e-6,
                "decode_tok_per_s": decode_tps,
            }
        });
        write_json_response(stream, "200 OK", &resp);
    }
}

pub(crate) fn handle_chat_completions(stream: &mut TcpStream, state: &ServerState, body: &[u8]) {
    let cancelled = Arc::new(AtomicBool::new(false));
    struct CancelOnDrop(Arc<AtomicBool>);
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancelled));

    let (ev_tx, ev_rx) = mpsc::channel::<JobEvent>();
    let (meta, job) = match prepare_chat_job(state, body, Arc::clone(&cancelled), ev_tx) {
        Ok(pair) => pair,
        Err((status, msg)) => {
            write_error(stream, status, &msg);
            return;
        }
    };

    let _active_guard = ActiveRequestGuard::enter(&state.metrics.requests_active);
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    if state.job_tx.send(SchedulerMsg::Chat(job)).is_err() {
        state.metrics.requests_errors_total.fetch_add(1, Ordering::Relaxed);
        write_error(stream, "503 Service Unavailable", "GPU scheduler unavailable");
        return;
    }

    if let Some(outcome) = run_completion_stream(stream, state, &meta, ev_rx, &cancelled) {
        finalize_completion_response(stream, state, &meta, outcome);
    }
}

/// Parse Qwen4 `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`
/// blocks into standard OpenAI `tool_calls` objects.
/// Pre-tokenize Qwen4 XML `<tool_call>` templates for `req.tools` so `SuffixDrafter` (`GaaD`,
/// arxiv:2611.28349) can merge deterministic out-degree-1 forced tokens into verify rows.
fn build_tool_grammar_templates(
    tools: Option<&[Value]>,
    tokenizer: &Tokenizer,
) -> Vec<Vec<u32>> {
    let dialect = tokenizer.dialect();
    let Some(tools) = tools else {
        return Vec::new();
    };
    if tools.is_empty() {
        return Vec::new();
    }
    let mut templates: Vec<Vec<u32>> = Vec::new();
    for tool in tools.iter().take(32) {
        let fobj = tool.get("function").unwrap_or(tool);
        let Some(name) = fobj.get("name").and_then(Value::as_str) else {
            continue;
        };
        let mut params: Vec<&str> = Vec::new();
        if let Some(pobj) = fobj.get("parameters") {
            if let Some(req_arr) = pobj.get("required").and_then(Value::as_array) {
                for r in req_arr {
                    if let Some(s) = r.as_str() {
                        params.push(s);
                    }
                }
            }
            if let Some(props) = pobj.get("properties").and_then(Value::as_object) {
                for k in props.keys() {
                    if !params.contains(&k.as_str()) {
                        params.push(k.as_str());
                    }
                }
            }
        }
        match dialect {
            ChatDialect::MuseGlimmer => {
                let mut open = Vec::new();
                if let Some(&p0) = params.first() {
                    tokenizer.encode_ordinary(
                        &format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n<atem:parameter name=\"{p0}\">"),
                        &mut open,
                    );
                } else {
                    tokenizer.encode_ordinary(
                        &format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n</atem:invoke>\n</atem:function_calls>"),
                        &mut open,
                    );
                }
                templates.push(open);
                for pair in params.windows(2) {
                    let mut trans = Vec::new();
                    tokenizer.encode_ordinary(
                        &format!("</atem:parameter>\n<atem:parameter name=\"{}\">", pair[1]),
                        &mut trans,
                    );
                    templates.push(trans);
                }
            }
            ChatDialect::Qwen4 => {
                // Opening template: `<tool_call>\n<function=NAME>\n<parameter=FIRST_PARAM>\n` (or `</function>\n</tool_call>` if 0 params).
                let mut open = vec![TOK_TOOL_CALL_START];
                if let Some(&p0) = params.first() {
                    tokenizer.encode_ordinary(&format!("\n<function={name}>\n<parameter={p0}>\n"), &mut open);
                } else {
                    tokenizer.encode_ordinary(&format!("\n<function={name}>\n</function>\n"), &mut open);
                    open.push(TOK_TOOL_CALL_END);
                }
                templates.push(open);

                // Parameter-to-parameter transition templates for multi-parameter tools.
                for pair in params.windows(2) {
                    let mut trans = Vec::new();
                    tokenizer.encode_ordinary(
                        &format!("\n</parameter>\n<parameter={}>\n", pair[1]),
                        &mut trans,
                    );
                    if trans.len() >= 4 {
                        templates.push(trans);
                    }
                }
            }
            ChatDialect::MistralV7 => {
                // Opening template: `[TOOL_CALLS]NAME[ARGS]{"FIRST_PARAM":` (or `{}` if 0 params).
                let mut open = vec![TEKKEN_TOOL_CALLS];
                tokenizer.encode_ordinary(name, &mut open);
                open.push(TEKKEN_ARGS);
                if let Some(&p0) = params.first() {
                    tokenizer.encode_ordinary(&format!("{{\"{p0}\":"), &mut open);
                } else {
                    tokenizer.encode_ordinary("{}", &mut open);
                }
                templates.push(open);
            }
        }
    }
    if dialect == ChatDialect::Qwen4 {
        // Shared closing template when a parameter ends and the tool call finishes.
        let mut close = Vec::new();
        tokenizer.encode_ordinary("\n</parameter>\n</function>\n", &mut close);
        close.push(TOK_TOOL_CALL_END);
        templates.push(close);
    }
    templates
}

fn parse_qwen4_tool_calls(text: &str) -> (String, Vec<Value>) {
    let mut calls = Vec::new();
    let mut clean = String::new();
    let mut rest = text;

    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        let Some(end) = after.find("</tool_call>") else {
            clean.push_str(&rest[start..]);
            return (clean.trim().to_string(), calls);
        };
        let block = &after[..end];
        rest = &after[end + "</tool_call>".len()..];

        if let Some(f_start) = block.find("<function=") {
            let f_after = &block[f_start + "<function=".len()..];
            if let Some(gt) = f_after.find('>') {
                let fn_name = f_after[..gt].trim();
                let mut params_area = &f_after[gt + 1..];
                if let Some(f_end) = params_area.find("</function>") {
                    params_area = &params_area[..f_end];
                }
                let mut args_map = serde_json::Map::new();
                let mut p_rest = params_area;
                while let Some(p_start) = p_rest.find("<parameter=") {
                    let p_after = &p_rest[p_start + "<parameter=".len()..];
                    let Some(p_gt) = p_after.find('>') else {
                        break;
                    };
                    let p_name = p_after[..p_gt].trim();
                    let v_after = &p_after[p_gt + 1..];
                    let Some(p_end) = v_after.find("</parameter>") else {
                        break;
                    };
                    let raw_val = v_after[..p_end].trim();
                    let parsed_val: Value = serde_json::from_str(raw_val)
                        .unwrap_or_else(|_| Value::String(raw_val.to_string()));
                    args_map.insert(p_name.to_string(), parsed_val);
                    p_rest = &v_after[p_end + "</parameter>".len()..];
                }
                calls.push(json!({
                    "id": next_tool_call_id(),
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": Value::Object(args_map).to_string(),
                    }
                }));
            }
        }
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

/// Returns true if `s` ends with a non-empty strict prefix of `tag`.
fn ends_with_partial_tag(s: &str, tag: &str) -> bool {
    let sb = s.as_bytes();
    let tb = tag.as_bytes();
    let max_len = sb.len().min(tb.len().saturating_sub(1));
    for len in 1..=max_len {
        if sb.ends_with(&tb[..len]) {
            return true;
        }
    }
    false
}

/// Incremental streaming parser for Mistral 5 Tekken v15 `[TOOL_CALLS]name[ARGS]{...}` blocks.
/// Drains any completed prefix text into `out_prefix` and completed JSON tool calls into `out_calls`.
/// Returns `true` when `buf` still holds an incomplete `[TOOL_CALLS]...` sequence that must stay buffered.
fn drain_mistral_tool_calls(
    buf: &mut String,
    out_prefix: &mut String,
    out_calls: &mut Vec<Value>,
) -> bool {
    loop {
        if let Some(start) = buf.find("[TOOL_CALLS]") {
            if start > 0 {
                out_prefix.push_str(&buf[..start]);
            }
            let after = &buf[start + "[TOOL_CALLS]".len()..];
            let Some(args_pos) = after.find("[ARGS]") else {
                // Still streaming function name before `[ARGS]`.
                *buf = buf[start..].to_string();
                return true;
            };
            let fn_name = after[..args_pos].trim().to_string();
            let after_args = &after[args_pos + "[ARGS]".len()..];
            let trimmed = after_args.trim_start();
            if trimmed.is_empty() {
                *buf = buf[start..].to_string();
                return true;
            }
            let mut de = serde_json::Deserializer::from_str(after_args).into_iter::<Value>();
            match de.next() {
                Some(Ok(val)) => {
                    let consumed = de.byte_offset();
                    out_calls.push(json!({
                        "id": "",
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": val.to_string(),
                        }
                    }));
                    *buf = after_args[consumed..].to_string();
                    if buf.is_empty() {
                        return false;
                    }
                    // Continue draining back-to-back `[TOOL_CALLS]...` blocks.
                    continue;
                }
                Some(Err(e)) if e.is_eof() => {
                    *buf = buf[start..].to_string();
                    return true;
                }
                None => {
                    *buf = buf[start..].to_string();
                    return true;
                }
                Some(Err(_)) => {
                    // Malformed non-JSON after `[ARGS]`: wait for next `[TOOL_CALLS]` or EOS flush.
                    *buf = buf[start..].to_string();
                    return true;
                }
            }
        } else {
            // Check if tail of `buf` is a partial `[TOOL_CALLS]` prefix.
            let sb = buf.as_bytes();
            let tb = b"[TOOL_CALLS]";
            let max_len = sb.len().min(tb.len() - 1);
            let mut hold = 0usize;
            for len in (1..=max_len).rev() {
                if sb.ends_with(&tb[..len]) {
                    hold = len;
                    break;
                }
            }
            let emit_end = buf.len() - hold;
            if emit_end > 0 {
                out_prefix.push_str(&buf[..emit_end]);
            }
            if hold > 0 {
                *buf = buf[emit_end..].to_string();
                return true;
            }
            buf.clear();
            return false;
        }
    }
}

/// Parse Mistral 5 Tekken v15 `[TOOL_CALLS]name[ARGS]{...}` blocks into OpenAI `tool_calls`.
fn parse_mistral_tool_calls(text: &str) -> (String, Vec<Value>) {
    let mut calls = Vec::new();
    let mut clean = String::new();
    let mut rest = text;

    while let Some(start) = rest.find("[TOOL_CALLS]") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + "[TOOL_CALLS]".len()..];
        let Some(args_pos) = after.find("[ARGS]") else {
            clean.push_str(&rest[start..]);
            return (clean.trim().to_string(), calls);
        };
        let fn_name = after[..args_pos].trim();
        let after_args = &after[args_pos + "[ARGS]".len()..];
        // Parse the single JSON object immediately following `[ARGS]`.
        let mut de = serde_json::Deserializer::from_str(after_args).into_iter::<Value>();
        match de.next() {
            Some(Ok(val)) => {
                let consumed = de.byte_offset();
                calls.push(json!({
                    "id": next_tool_call_id(),
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": val.to_string(),
                    }
                }));
                rest = &after_args[consumed..];
            }
            _ => {
                clean.push_str(&rest[start..]);
                return (clean.trim().to_string(), calls);
            }
        }
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

/// Parse Meta Muse Glimmer 1.5 `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>` blocks.
fn parse_glimmer_tool_calls(text: &str) -> (String, Vec<Value>) {
    let mut calls = Vec::new();
    let mut clean = String::new();
    let mut rest = text;

    while let Some(inv_start) = rest.find("<atem:invoke") {
        // Strip surrounding `<atem:function_calls>` wrapper from preceding text.
        let before = rest[..inv_start]
            .replace("<atem:function_calls>", "")
            .replace("</atem:function_calls>", "");
        clean.push_str(&before);

        let after_tag = &rest[inv_start + "<atem:invoke".len()..];
        let Some(gt) = after_tag.find('>') else {
            clean.push_str(&rest[inv_start..]);
            return (clean.trim().to_string(), calls);
        };
        let attrs = &after_tag[..gt];
        let fn_name = extract_xml_attr(attrs, "name").unwrap_or_default();
        let body_start = &after_tag[gt + 1..];
        let Some(inv_end) = body_start.find("</atem:invoke>") else {
            clean.push_str(&rest[inv_start..]);
            return (clean.trim().to_string(), calls);
        };
        let mut p_rest = &body_start[..inv_end];
        let mut args_map = serde_json::Map::new();
        while let Some(p_start) = p_rest.find("<atem:parameter") {
            let pa = &p_rest[p_start + "<atem:parameter".len()..];
            let Some(pgt) = pa.find('>') else { break };
            let pattrs = &pa[..pgt];
            let key = extract_xml_attr(pattrs, "name").unwrap_or_default();
            let pval_start = &pa[pgt + 1..];
            let Some(p_end) = pval_start.find("</atem:parameter>") else { break };
            let raw_val = &pval_start[..p_end];
            let parsed_val = serde_json::from_str::<Value>(raw_val)
                .unwrap_or_else(|_| Value::String(raw_val.to_string()));
            if !key.is_empty() {
                args_map.insert(key, parsed_val);
            }
            p_rest = &pval_start[p_end + "</atem:parameter>".len()..];
        }
        if !fn_name.is_empty() {
            calls.push(json!({
                "id": next_tool_call_id(),
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": Value::Object(args_map).to_string(),
                }
            }));
        }
        rest = &body_start[inv_end + "</atem:invoke>".len()..];
    }
    let tail = rest
        .replace("<atem:function_calls>", "")
        .replace("</atem:function_calls>", "");
    clean.push_str(&tail);
    (clean.trim().to_string(), calls)
}

fn extract_xml_attr(attrs: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=\"");
    let pos = attrs.find(&needle)?;
    let val_start = &attrs[pos + needle.len()..];
    let end = val_start.find('"')?;
    Some(val_start[..end].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_glimmer_atem_tool_calls_exact() {
        let raw = r#"<atem:function_calls>
<atem:invoke name="read_file">
<atem:parameter name="path">/tmp/test.rs</atem:parameter>
<atem:parameter name="limit">42</atem:parameter>
<atem:parameter name="strict">true</atem:parameter>
</atem:invoke>
</atem:function_calls>"#;
        let (clean, calls) = parse_glimmer_tool_calls(raw);
        assert!(clean.is_empty(), "unexpected leftover: {clean:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "read_file");
        let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["path"], "/tmp/test.rs");
        assert_eq!(args["limit"], 42);
        assert_eq!(args["strict"], true);
    }

    #[test]
    fn stream_mistral_multi_tool_calls_exact() {
        let raw = r#"[TOOL_CALLS]mem0_search[ARGS]{"query": "NemoChonk Nano 95B A7B", "top_k": 10}[TOOL_CALLS]skill_view[ARGS]{"name": "gpu02-llm"}"#;
        let mut buf = String::new();
        let mut all_prefix = String::new();
        let mut all_calls = Vec::new();
        // Feed 3-char chunks to stress partial tag and JSON boundaries.
        for chunk in raw.as_bytes().chunks(3) {
            buf.push_str(std::str::from_utf8(chunk).unwrap());
            let mut p = String::new();
            let mut c = Vec::new();
            let _ = drain_mistral_tool_calls(&mut buf, &mut p, &mut c);
            all_prefix.push_str(&p);
            all_calls.extend(c);
        }
        assert!(buf.is_empty(), "leftover buf: {buf:?}");
        assert!(all_prefix.is_empty(), "leaked prefix: {all_prefix:?}");
        assert_eq!(all_calls.len(), 2);
        assert_eq!(all_calls[0]["function"]["name"], "mem0_search");
        assert_eq!(all_calls[1]["function"]["name"], "skill_view");
        let a0: Value = serde_json::from_str(all_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(a0["top_k"], 10);
    }

    #[test]
    fn tool_call_ids_are_globally_unique_across_calls() {
        let raw = r#"<atem:function_calls><atem:invoke name="ping"><atem:parameter name="x">1</atem:parameter></atem:invoke></atem:function_calls>"#;
        let (_, c1) = parse_glimmer_tool_calls(raw);
        let (_, c2) = parse_glimmer_tool_calls(raw);
        let id1 = c1[0]["id"].as_str().unwrap();
        let id2 = c2[0]["id"].as_str().unwrap();
        assert_ne!(id1, id2, "multi-turn tool_call_id must not repeat");
        assert!(id1.starts_with("call_chaos_"));
        assert!(id1.len() <= 40 && id2.len() <= 40);
    }

    #[test]
    fn think_loop_guard_catches_repeating_cycles_and_allows_normal_cot() {
        let mut tg = OutputLoopGuard::for_thinking();
        let mut cg = OutputLoopGuard::for_content();
        // 1,200 distinct non-repeating tokens must never trip either guard.
        for tok in 0u32..1200 {
            assert!(!tg.push_and_check(tok));
            assert!(!cg.push_and_check(tok));
        }
        // Exact repeating 12-token phrase must trip thinking <= 280 and content <= 410.
        let phrase = [10u32, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let mut tripped_t = None;
        let mut tripped_c = None;
        for step in 0..500 {
            let tk = phrase[step % phrase.len()];
            if tripped_t.is_none() && tg.push_and_check(tk) {
                tripped_t = Some(step);
            }
            if tripped_c.is_none() && cg.push_and_check(tk) {
                tripped_c = Some(step);
            }
        }
        assert!(tripped_t.expect("thinking exact loop") <= 280);
        assert!(tripped_c.expect("content exact loop") <= 410);

        // Quasi-periodic numbered loop (`Step N: <15 fixed tokens>`) must trip content guard.
        let mut qg = OutputLoopGuard::for_content();
        let mut tripped_q = None;
        for line in 0u32..80 {
            let seq = [
                1000 + line, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011,
                2012, 2013, 2014, 2015,
            ];
            for (k, &tk) in seq.iter().enumerate() {
                if qg.push_and_check(tk) {
                    tripped_q = Some((line as usize) * seq.len() + k);
                    break;
                }
            }
            if tripped_q.is_some() {
                break;
            }
        }
        assert!(
            tripped_q.is_some(),
            "expected quasi-periodic numbered content loop to trip OutputLoopGuard"
        );
    }

    #[test]
    fn glimmer_multiturn_tool_history_preserves_commentary_and_tool_names() {
        let mut id_map = HashMap::new();
        id_map.insert("call_1".to_string(), "read_file".to_string());

        let assistant_msg = ChatMessage {
            role: "assistant".to_string(),
            content: Value::String("Checking config now.".to_string()),
            reasoning_content: Some("Need to inspect /etc/hosts first.".to_string()),
            reasoning: None,
            name: None,
            tool_call_id: None,
            tool_calls: Some(vec![json!({
                "id": "call_1",
                "type": "function",
                "function": { "name": "read_file", "arguments": "{\"path\":\"/etc/hosts\"}" }
            })]),
        };
        let parts = extract_content_parts(
            ChatDialect::MuseGlimmer,
            &assistant_msg,
            GLIMMER_EOT,
            &id_map,
        )
        .unwrap();
        // Prior reasoning wrapped in `<|start|>assistant to=self<|message|>...<|eom|>`
        assert!(matches!(parts[0], RawPart::Special(GLIMMER_START)));
        assert!(matches!(&parts[1], RawPart::Text(s) if s == "assistant to=self"));
        assert!(matches!(parts[2], RawPart::Special(GLIMMER_MESSAGE)));
        assert!(matches!(&parts[3], RawPart::EscapedText(s) if s == "Need to inspect /etc/hosts first."));
        assert!(matches!(parts[4], RawPart::Special(GLIMMER_EOM)));
        // Commentary wrapped in `<|start|>assistant to=commentary<|message|>...<|eom|>`
        assert!(matches!(parts[5], RawPart::Special(GLIMMER_START)));
        assert!(matches!(&parts[6], RawPart::Text(s) if s == "assistant to=commentary"));
        assert!(matches!(parts[7], RawPart::Special(GLIMMER_MESSAGE)));
        assert!(matches!(&parts[8], RawPart::EscapedText(s) if s == "Checking config now."));
        assert!(matches!(parts[9], RawPart::Special(GLIMMER_EOM)));
        // Final tool call ends cleanly in GLIMMER_EOT (no double <|eom|><|eot|>)
        assert!(matches!(parts.last(), Some(RawPart::Special(GLIMMER_EOT))));

        let tool_msg = ChatMessage {
            role: "tool".to_string(),
            content: Value::String("127.0.0.1 localhost".to_string()),
            reasoning_content: None,
            reasoning: None,
            name: None,
            tool_call_id: Some("call_1".to_string()),
            tool_calls: None,
        };
        let tparts =
            extract_content_parts(ChatDialect::MuseGlimmer, &tool_msg, GLIMMER_EOT, &id_map)
                .unwrap();
        assert!(matches!(&tparts[0], RawPart::ToolName(n) if n == "read_file"));
    }
}
