//! Minimal zero-dependency OpenAI-compatible HTTP/1.1 + SSE server for `host-proxy`.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /metrics` (Prometheus exposition format + Ring-0 GPU telemetry)
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (streaming SSE & non-streaming JSON, Qwen4 `<think>` split)

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use inference::ipc::SamplingParams;
use serde_json::{Value, json};

use crate::MappedShm;
use crate::model_store::MappedModel;
use crate::openai::handle_chat_completions;
use crate::scheduler::{ClockJob, PowerJob, SchedulerMsg};
pub use crate::scheduler::spawn_gpu_scheduler;
use crate::tokenizer::Tokenizer;
use crate::vision::VisionBackend;

const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024;

#[inline]
pub(crate) fn peer_disconnected(stream: &TcpStream) -> bool {
    let mut pfd = libc::pollfd {
        fd: stream.as_raw_fd(),
        events: libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
    rc > 0 && (pfd.revents & (libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0
}

#[derive(Default)]
pub struct ProxyMetrics {
    pub scheduler_alive: AtomicBool,
    pub requests_total: AtomicU64,
    pub requests_errors_total: AtomicU64,
    pub requests_active: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub completion_tokens_total: AtomicU64,
    pub prefix_hits_total: AtomicU64,
    pub prefix_cached_tokens_total: AtomicU64,
    pub spec_rounds_total: AtomicU64,
    pub spec_accepted_tokens_total: AtomicU64,
    pub host_draft_rounds_total: AtomicU64,
    pub host_draft_accepted_total: AtomicU64,
    pub last_decode_tps_milli: AtomicU64,
    pub host_prefix_entries: AtomicU64,
    pub host_prefix_bytes: AtomicU64,
    pub host_prefix_parks_total: AtomicU64,
    pub host_prefix_reloads_total: AtomicU64,
}

pub(crate) struct ActiveRequestGuard<'a>(&'a AtomicU64);

impl<'a> ActiveRequestGuard<'a> {
    pub(crate) fn enter(counter: &'a AtomicU64) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(counter)
    }
}

impl Drop for ActiveRequestGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct ServerState {
    pub model_name: String,
    pub default_loop_depth: u32,
    pub default_sampling: SamplingParams,
    pub default_max_tokens: u32,
    pub max_gen_tokens: u32,
    pub max_thinking_tokens: u32,
    pub loop_guard_enabled: bool,
    pub vram_mib: u64,
    pub prefix_slots: usize,
    pub max_seq_len: u32,
    pub batch_slots: usize,
    pub model: Arc<MappedModel>,
    pub vision_enabled: bool,
    pub vision_backend: Option<VisionBackend>,
    pub vision_max_pixels: usize,
    pub digit0: Option<u32>,
    pub host_draft_enabled: bool,
    pub admin_token: Option<String>,
    pub tokenizer: Tokenizer,
    pub job_tx: mpsc::Sender<SchedulerMsg>,
    pub shm: Arc<MappedShm>,
    pub metrics: Arc<ProxyMetrics>,
}

pub(crate) fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(crate) fn write_json_response(stream: &mut impl Write, status: &str, body: &Value) {
    let payload = body.to_string();
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(payload.as_bytes());
    let _ = stream.flush();
}

pub(crate) fn write_error(stream: &mut impl Write, status: &str, msg: &str) {
    write_json_response(stream, status, &json!({"error": {"message": msg}}));
}

fn write_text_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn format_prometheus_metrics(state: &ServerState) -> String {
    use std::fmt::Write as _;
    let m = state.model_name.replace('\\', "\\\\").replace('"', "\\\"");
    let t = state.shm.read_gpu_telemetry();
    let pm = &state.metrics;
    let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let mut out = String::with_capacity(2048);
    let mut emit = |name: &str, kind: &str, help: &str, val: std::fmt::Arguments<'_>| {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}\n{name}{{model=\"{m}\"}} {val}");
    };

    let up = u8::from(pm.scheduler_alive.load(Ordering::Acquire));
    emit("chaos_blackwell_up", "gauge", "1 when the chaOS Blackwell proxy is ready.", format_args!("{up}"));
    if t.temp_mc > 0 {
        emit("chaos_blackwell_gpu_temperature_celsius", "gauge", "Live Ring-0 GSP-RM GPU die temperature in Celsius.", format_args!("{:.3}", (t.temp_mc as f64) / 1000.0));
    }
    if t.mem_temp_mc > 0 {
        emit("chaos_blackwell_gpu_mem_temperature_celsius", "gauge", "Live Ring-0 RUSD GDDR7 memory junction temperature in Celsius.", format_args!("{:.3}", (t.mem_temp_mc as f64) / 1000.0));
    }
    if t.power_mw > 0 {
        emit("chaos_blackwell_gpu_power_watts", "gauge", "Live Ring-0 GSP-RM GPU power draw in watts.", format_args!("{:.3}", (t.power_mw as f64) / 1000.0));
    }
    if t.power_limit_mw > 0 {
        emit("chaos_blackwell_gpu_power_limit_watts", "gauge", "Enforced Ring-0 GSP-RM TGP power limit in watts.", format_args!("{:.3}", (t.power_limit_mw as f64) / 1000.0));
    }
    if t.gpc_mhz > 0 {
        emit("chaos_blackwell_gpu_gpc_clock_mhz", "gauge", "Live Ring-0 RUSD graphics/GPC clock frequency in MHz.", format_args!("{}", t.gpc_mhz));
    }
    if t.mclk_mhz > 0 {
        emit("chaos_blackwell_gpu_mem_clock_mhz", "gauge", "Live Ring-0 RUSD GDDR7 memory clock frequency in MHz.", format_args!("{}", t.mclk_mhz));
    }
    if t.fan_rpm > 0 {
        emit("chaos_blackwell_gpu_fan_rpm", "gauge", "Live Ring-0 RUSD primary GPU fan speed in RPM.", format_args!("{}", t.fan_rpm));
    }
    emit("chaos_blackwell_gpu_throttle_mask", "gauge", "Live Ring-0 RUSD clock throttle reason bitmask (0 = none).", format_args!("{}", t.throttle_mask));
    emit("chaos_blackwell_gpu_vram_total_bytes", "gauge", "Total GPU VRAM in bytes.", format_args!("{}", state.vram_mib * 1024 * 1024));
    emit("chaos_blackwell_gpu_vram_used_bytes", "gauge", "Allocated GPU VRAM in bytes.", format_args!("{}", (t.vram_used_mib as u64) * 1024 * 1024));
    if t.pstate != u32::MAX {
        emit("chaos_blackwell_gpu_pstate_mask", "gauge", "Current GPU P-state bitmask (1 = P0).", format_args!("{}", t.pstate));
    }
    let int_metrics: &[(&str, &str, &str, u64)] = &[
        ("chaos_blackwell_gpu_telemetry_updates_total", "counter", "Number of Ring-0 telemetry updates written to shared memory.", t.seq as u64),
        ("chaos_blackwell_batch_slots", "gauge", "Active continuous-batching GPU slots.", state.batch_slots as u64),
        ("chaos_blackwell_prefix_slots", "gauge", "GDDR7 prefix cache slots.", state.prefix_slots as u64),
        ("chaos_blackwell_max_seq_len", "gauge", "Maximum context length on primary slot.", state.max_seq_len as u64),
        ("chaos_blackwell_requests_total", "counter", "Total chat completion requests served.", load(&pm.requests_total)),
        ("chaos_blackwell_requests_errors_total", "counter", "Total chat completion requests that failed.", load(&pm.requests_errors_total)),
        ("chaos_blackwell_requests_active", "gauge", "Currently active chat completion requests.", load(&pm.requests_active)),
        ("chaos_blackwell_prompt_tokens_total", "counter", "Total prompt tokens processed.", load(&pm.prompt_tokens_total)),
        ("chaos_blackwell_completion_tokens_total", "counter", "Total completion tokens generated.", load(&pm.completion_tokens_total)),
        ("chaos_blackwell_prefix_cache_hits_total", "counter", "Total requests with a GDDR7 prefix cache hit.", load(&pm.prefix_hits_total)),
        ("chaos_blackwell_prefix_cache_tokens_total", "counter", "Total prompt tokens served from GDDR7 prefix cache.", load(&pm.prefix_cached_tokens_total)),
        ("chaos_blackwell_dflash2_rounds_total", "counter", "Total DFlash2 speculative decoding rounds.", load(&pm.spec_rounds_total)),
        ("chaos_blackwell_dflash2_accepted_tokens_total", "counter", "Total tokens accepted via DFlash2 speculative decoding.", load(&pm.spec_accepted_tokens_total)),
        ("chaos_blackwell_host_draft_rounds_total", "counter", "Total host-side suffix/numeric speculative draft rounds.", load(&pm.host_draft_rounds_total)),
        ("chaos_blackwell_host_draft_accepted_total", "counter", "Total tokens accepted via host-side speculative drafting.", load(&pm.host_draft_accepted_total)),
        ("chaos_blackwell_host_prefix_entries", "gauge", "Number of KV prefix checkpoints parked in host DDR5 RAM.", load(&pm.host_prefix_entries)),
        ("chaos_blackwell_host_prefix_bytes", "gauge", "Host DDR5 RAM bytes used by parked KV prefix checkpoints.", load(&pm.host_prefix_bytes)),
        ("chaos_blackwell_host_prefix_parks_total", "counter", "Total KV prefix checkpoints exported from GDDR7 to host DDR5 RAM.", load(&pm.host_prefix_parks_total)),
        ("chaos_blackwell_host_prefix_reloads_total", "counter", "Total KV prefix checkpoints reloaded from host DDR5 RAM into GDDR7.", load(&pm.host_prefix_reloads_total)),
    ];
    for &(name, kind, help, val) in int_metrics {
        emit(name, kind, help, format_args!("{val}"));
    }
    emit("chaos_blackwell_last_decode_tokens_per_second", "gauge", "Wall-clock decode throughput of the most recent completed request.", format_args!("{:.3}", (load(&pm.last_decode_tps_milli) as f64) / 1000.0));
    out
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    let mut diff = left.len() ^ right.len();
    for index in 0..left.len().max(right.len()) {
        let left_byte = left.get(index).copied().unwrap_or(0);
        let right_byte = right.get(index).copied().unwrap_or(0);
        diff |= usize::from(left_byte ^ right_byte);
    }
    diff == 0
}

fn handle_admin_request(
    stream: &mut impl Write,
    peer_addr: SocketAddr,
    method: &str,
    path: &str,
    authorization: Option<&str>,
    body: &[u8],
    admin_token: Option<&str>,
    job_tx: &mpsc::Sender<SchedulerMsg>,
) {
    if let Some(expected_token) = admin_token {
        let provided_token = authorization.and_then(|value| {
            let (scheme, token) = value.split_once(' ')?;
            scheme.eq_ignore_ascii_case("Bearer").then_some(token)
        });
        if !provided_token
            .is_some_and(|token| constant_time_eq(token.as_bytes(), expected_token.as_bytes()))
        {
            write_error(
                stream,
                "401 Unauthorized",
                "missing or invalid admin bearer token",
            );
            return;
        }
    } else if !peer_addr.ip().to_canonical().is_loopback() {
        write_error(
            stream,
            "403 Forbidden",
            "admin endpoints require a loopback peer or HOST_PROXY_ADMIN_TOKEN",
        );
        return;
    }

    match (method, path) {
        ("GET", "/v1/admin/clocks") | ("POST", "/v1/admin/clocks") => {
            let (gpc_mhz, mem_eff_mhz, probe_only, gpc_max_wire) = if method == "GET" {
                (0i32, 0i32, true, 0u32)
            } else {
                let v: Value = match serde_json::from_slice(body) {
                    Ok(v) => v,
                    Err(e) => {
                        write_error(stream, "400 Bad Request", &format!("invalid JSON: {e}"));
                        return;
                    }
                };
                let gpc = v.get("gpc_offset_mhz").and_then(Value::as_i64).unwrap_or(0) as i32;
                let mem = v
                    .get("mclk_offset_mhz")
                    .and_then(Value::as_i64)
                    .unwrap_or(0) as i32;
                let probe = v.get("probe_only").and_then(Value::as_bool).unwrap_or(true);
                let max_wire = match v.get("gpc_max_mhz").and_then(Value::as_u64) {
                    None => 0u32,
                    Some(0) => u32::MAX,
                    Some(m) => m.min(u32::MAX as u64 - 1) as u32,
                };
                (gpc, mem, probe, max_wire)
            };
            let (reply_tx, reply_rx) = mpsc::channel();
            if job_tx
                .send(SchedulerMsg::Clocks(ClockJob {
                    gpc_mhz,
                    mem_eff_mhz,
                    probe_only,
                    gpc_max_wire,
                    reply_tx,
                }))
                .is_err()
            {
                write_error(
                    stream,
                    "503 Service Unavailable",
                    "GPU scheduler unavailable",
                );
                return;
            }
            match reply_rx.recv_timeout(Duration::from_secs(15)) {
                Ok(Ok(r)) => {
                    write_json_response(
                        stream,
                        "200 OK",
                        &json!({
                            "status": r.status,
                            "mask": r.mask,
                            "probe_only": probe_only,
                            "gpc_applied_khz": r.gpc_applied_khz,
                            "mclk_applied_khz": r.mclk_applied_khz,
                            "vbios_gpc_khz": [r.gpc_min_khz, r.gpc_max_khz],
                            "vbios_mclk_khz": [r.mclk_min_khz, r.mclk_max_khz],
                            "gpc_max_applied_khz": r.gpc_max_applied_khz,
                            "gpc_max_status": r.gpc_max_status,
                        }),
                    );
                }
                Ok(Err(e)) => write_error(stream, "502 Bad Gateway", &e),
                Err(_) => write_error(stream, "504 Gateway Timeout", "clock RPC timed out"),
            }
        }
        ("GET", "/v1/admin/power") | ("POST", "/v1/admin/power") => {
            let (requested_w, target_mw) = if method == "GET" {
                (None, 0u32)
            } else {
                let v: Value = match serde_json::from_slice(body) {
                    Ok(v) => v,
                    Err(e) => {
                        write_error(stream, "400 Bad Request", &format!("invalid JSON: {e}"));
                        return;
                    }
                };
                let Some(watts) = v.get("power_limit_w").and_then(Value::as_u64) else {
                    write_error(
                        stream,
                        "400 Bad Request",
                        "missing integer field `power_limit_w` (150..=600)",
                    );
                    return;
                };
                if !(150..=600).contains(&watts) {
                    write_error(
                        stream,
                        "400 Bad Request",
                        "power_limit_w must be between 150 and 600",
                    );
                    return;
                }
                (Some(watts), (watts as u32).saturating_mul(1000))
            };
            let (reply_tx, reply_rx) = mpsc::channel();
            if job_tx
                .send(SchedulerMsg::Power(PowerJob {
                    target_mw,
                    reply_tx,
                }))
                .is_err()
            {
                write_error(
                    stream,
                    "503 Service Unavailable",
                    "GPU scheduler unavailable",
                );
                return;
            }
            match reply_rx.recv_timeout(Duration::from_secs(15)) {
                Ok(Ok(eff_mw)) => {
                    write_json_response(
                        stream,
                        "200 OK",
                        &json!({
                            "requested_w": requested_w,
                            "effective_w": (eff_mw as f64) / 1000.0,
                            "effective_mw": eff_mw,
                        }),
                    );
                }
                Ok(Err(e)) => write_error(stream, "502 Bad Gateway", &e),
                Err(_) => write_error(stream, "504 Gateway Timeout", "power limit RPC timed out"),
            }
        }
        _ => {
            write_error(
                stream,
                "404 Not Found",
                &format!("unknown endpoint {method} {path}"),
            );
        }
    }
}

pub fn run_http_server(listen: &str, state: Arc<ServerState>) -> Result<(), String> {
    let listener =
        TcpListener::bind(listen).map_err(|e| format!("bind {listen} failed: {e}"))?;
    eprintln!(
        "[http] listening on http://{listen}  model={}  (OpenAI /v1/chat/completions + SSE)",
        state.model_name
    );
    if state.admin_token.is_none() {
        eprintln!(
            "[http] admin endpoints are loopback-only until HOST_PROXY_ADMIN_TOKEN is configured"
        );
    }

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        let _ = stream.set_nodelay(true);
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            handle_connection(stream, &st);
        });
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, state: &ServerState) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let mut reader = match stream.try_clone() {
        Ok(s) => BufReader::new(s),
        Err(_) => return,
    };

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length: Option<usize> = None;
    let mut authorization: Option<String> = None;
    let mut is_chunked = false;
    let mut expect_continue = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                match v.trim().parse::<usize>() {
                    Ok(n) => content_length = Some(n),
                    Err(_) => {
                        write_error(&mut stream, "400 Bad Request", "invalid Content-Length header");
                        return;
                    }
                }
            } else if k.eq_ignore_ascii_case("authorization") {
                authorization = Some(v.trim().to_string());
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if k.eq_ignore_ascii_case("expect")
                && v.trim().eq_ignore_ascii_case("100-continue")
            {
                expect_continue = true;
            }
        }
    }

    if let Some(cl) = content_length
        && cl > MAX_HTTP_BODY_BYTES
    {
        write_error(
            &mut stream,
            "413 Payload Too Large",
            &format!("request body {cl} bytes exceeds 32 MiB limit"),
        );
        return;
    }
    if expect_continue && stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").is_err() {
        return;
    }

    let body = if is_chunked {
        let mut buf = Vec::new();
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line).unwrap_or(0) == 0 {
                return;
            }
            let sz_hex = sz_line.trim().split(';').next().unwrap_or("");
            let Ok(chunk_sz) = usize::from_str_radix(sz_hex, 16) else {
                write_error(&mut stream, "400 Bad Request", "invalid chunked encoding");
                return;
            };
            if chunk_sz == 0 {
                let mut crlf = String::new();
                let _ = reader.read_line(&mut crlf);
                break;
            }
            if buf.len().saturating_add(chunk_sz) > MAX_HTTP_BODY_BYTES {
                write_error(
                    &mut stream,
                    "413 Payload Too Large",
                    "chunked request body exceeds 32 MiB limit",
                );
                return;
            }
            let old_len = buf.len();
            buf.resize(old_len + chunk_sz, 0);
            if reader.read_exact(&mut buf[old_len..]).is_err() {
                return;
            }
            let mut crlf = [0u8; 2];
            if reader.read_exact(&mut crlf).is_err() {
                return;
            }
        }
        buf
    } else {
        let mut buf = vec![0u8; content_length.unwrap_or(0)];
        if !buf.is_empty() && reader.read_exact(&mut buf).is_err() {
            return;
        }
        buf
    };

    if path.starts_with("/v1/admin/") {
        let Ok(peer_addr) = stream.peer_addr() else {
            return;
        };
        handle_admin_request(
            &mut stream,
            peer_addr,
            method,
            path,
            authorization.as_deref(),
            &body,
            state.admin_token.as_deref(),
            &state.job_tx,
        );
        return;
    }

    match (method, path) {
        ("GET", "/health") => {
            let t = state.shm.read_gpu_telemetry();
            let temp_c = if t.temp_mc > 0 {
                json!((t.temp_mc as f64) / 1000.0)
            } else {
                Value::Null
            };
            let mem_temp_c = if t.mem_temp_mc > 0 {
                json!((t.mem_temp_mc as f64) / 1000.0)
            } else {
                Value::Null
            };
            let power_w = if t.power_mw > 0 {
                json!((t.power_mw as f64) / 1000.0)
            } else {
                Value::Null
            };
            let power_limit_w = if t.power_limit_mw > 0 {
                json!((t.power_limit_mw as f64) / 1000.0)
            } else {
                Value::Null
            };
            let gpc_mhz = if t.gpc_mhz > 0 { json!(t.gpc_mhz) } else { Value::Null };
            let mclk_mhz = if t.mclk_mhz > 0 { json!(t.mclk_mhz) } else { Value::Null };
            let fan_rpm = if t.fan_rpm > 0 { json!(t.fan_rpm) } else { Value::Null };
            let pstate = if t.pstate != u32::MAX {
                json!(t.pstate)
            } else {
                Value::Null
            };
            let alive = state.metrics.scheduler_alive.load(Ordering::Acquire);
            write_json_response(
                &mut stream,
                if alive { "200 OK" } else { "503 Service Unavailable" },
                &json!({
                    "status": if alive { "ok" } else { "degraded" },
                    "scheduler_alive": alive,
                    "model": state.model_name,
                    "backend": "chaOS-Ring0-GA102",
                    "vram_mib": state.vram_mib,
                    "vram_used_mib": t.vram_used_mib,
                    "gpu_temp_c": temp_c,
                    "gpu_mem_temp_c": mem_temp_c,
                    "gpu_power_w": power_w,
                    "gpu_power_limit_w": power_limit_w,
                    "gpu_gpc_mhz": gpc_mhz,
                    "gpu_mclk_mhz": mclk_mhz,
                    "gpu_fan_rpm": fan_rpm,
                    "gpu_throttle_mask": t.throttle_mask,
                    "gpu_pstate": pstate,
                    "gpu_telemetry_seq": t.seq,
                    "prefix_slots": state.prefix_slots,
                    "batch_slots": state.batch_slots,
                    "max_seq_len": state.max_seq_len,
                    "vision": state.vision_enabled,
                    "vision_backend": if state.vision_enabled { "chaOS-Ring0-GA102-ViT" } else { "none" },
                }),
            );
        }
        ("GET", "/metrics") => {
            let body = format_prometheus_metrics(state);
            write_text_response(
                &mut stream,
                "200 OK",
                "text/plain; version=0.0.4; charset=utf-8",
                &body,
            );
        }
        ("GET", "/v1/models") => {
            let now = unix_ts();
            let model_entry = |id: String| {
                json!({
                    "id": id,
                    "object": "model",
                    "created": now,
                    "owned_by": "chaOS",
                })
            };
            let mut models = vec![
                model_entry(state.model_name.clone()),
                model_entry(format!("{}-nothink", state.model_name)),
            ];
            if state.model.has_loop_adapter() && state.default_loop_depth != 1 {
                models.push(model_entry(format!("{}-fast", state.model_name)));
                models.push(model_entry(format!("{}-loop", state.model_name)));
            }
            write_json_response(
                &mut stream,
                "200 OK",
                &json!({
                    "object": "list",
                    "data": models,
                }),
            );
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(&mut stream, state, &body);
        }
        _ => {
            write_error(
                &mut stream,
                "404 Not Found",
                &format!("unknown endpoint {method} {path}"),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_store::ClockApplyResp;

    fn remote_peer() -> SocketAddr {
        "192.0.2.1:12345".parse().expect("valid test peer")
    }

    #[test]
    fn admin_rejects_non_loopback_without_token_before_scheduling() {
        let (job_tx, job_rx) = mpsc::channel();
        let mut response = Vec::new();

        handle_admin_request(
            &mut response,
            remote_peer(),
            "POST",
            "/v1/admin/clocks",
            None,
            br#"{"probe_only":false}"#,
            None,
            &job_tx,
        );

        assert!(response.starts_with(b"HTTP/1.1 403 Forbidden\r\n"));
        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    }

    #[test]
    fn admin_rejects_missing_and_wrong_bearer_before_scheduling() {
        let (job_tx, job_rx) = mpsc::channel();

        for authorization in [None, Some("Bearer wrong-token")] {
            let mut response = Vec::new();
            handle_admin_request(
                &mut response,
                remote_peer(),
                "POST",
                "/v1/admin/clocks",
                authorization,
                br#"{"probe_only":false}"#,
                Some("test-token"),
                &job_tx,
            );
            assert!(response.starts_with(b"HTTP/1.1 401 Unauthorized\r\n"));
        }

        assert!(matches!(job_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    }

    #[test]
    fn admin_bearer_defaults_clock_request_to_probe_only() {
        let (job_tx, job_rx) = mpsc::channel();
        let scheduler = std::thread::spawn(move || {
            let msg = job_rx
                .recv_timeout(Duration::from_secs(1))
                .expect("clock scheduler message");
            match msg {
                SchedulerMsg::Clocks(job) => {
                    assert!(job.probe_only);
                    job.reply_tx
                        .send(Ok(ClockApplyResp::default()))
                        .expect("clock reply receiver");
                }
                _ => panic!("unexpected hardware-apply scheduler message"),
            }
        });
        let mut response = Vec::new();

        handle_admin_request(
            &mut response,
            remote_peer(),
            "POST",
            "/v1/admin/clocks",
            Some("Bearer test-token"),
            br#"{"gpc_offset_mhz":25}"#,
            Some("test-token"),
            &job_tx,
        );

        scheduler.join().expect("scheduler test thread");
        assert!(response.starts_with(b"HTTP/1.1 200 OK\r\n"));
        let response = String::from_utf8(response).expect("UTF-8 HTTP response");
        assert!(response.contains("\"probe_only\":true"));
    }
}
