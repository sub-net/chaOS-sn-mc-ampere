//! Host shared-memory IPC client, `.chaosbin` zero-pin loader, Qwen4 tokenizer,
//! and OpenAI-compatible HTTP/SSE server for `chaOS-sn-mc-blackwell`.

mod model_store;
mod openai;
mod scheduler;
mod server;
mod suffix_drafter;
mod tokenizer;
mod vision;

use std::env;
use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use chaos_drv_ga102::gpu::{ChipId, card_name};
use chaos_ipc::{GuestState, HostState, MIN_SHM_SIZE, Message, MsgType, ShmLayout};
use inference::ipc::SamplingParams;

use crate::model_store::{MappedModel, ShmClient};
use crate::server::{ProxyMetrics, ServerState, run_http_server};
use crate::tokenizer::{ChatDialect, StreamDecoder, Tokenizer};
use crate::vision::{DEFAULT_VISION_MAX_PIXELS, VisionBackend};

const DEFAULT_SHM_PATH: &str = "/dev/shm/chaos-ampere-ipc";
const DEFAULT_LISTEN: &str = "[::]:8010";
const DEFAULT_MODEL_NAME: &str = "muse-glimmer-1.5-30b";

pub struct MappedShm {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `MappedShm` only exposes atomic read access to `ShmHeader` fields across threads
// once mapped, and unmaps only when the last `Arc<MappedShm>` is dropped on process exit.
unsafe impl Send for MappedShm {}
unsafe impl Sync for MappedShm {}

impl MappedShm {
    fn open(path: &PathBuf) -> Result<Self, String> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| format!("open {}: {e}", path.display()))?;

        let meta = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?;
        let len = meta.len() as usize;
        if len < MIN_SHM_SIZE {
            return Err(format!(
                "{} is {} bytes; need at least {} bytes",
                path.display(),
                len,
                MIN_SHM_SIZE
            ));
        }

        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!(
                "mmap {} failed: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }

        Ok(Self {
            ptr: ptr as *mut u8,
            len,
        })
    }

    fn layout(&self) -> Result<&ShmLayout, String> {
        unsafe { chaos_ipc::map_layout(self.ptr, self.len) }
            .map_err(|e| format!("invalid ShmLayout mapping: {e:?}"))
    }

    pub fn read_gpu_telemetry(&self) -> chaos_ipc::ShmGpuTelemetry {
        self.layout()
            .map(|l| l.read_gpu_telemetry())
            .unwrap_or_default()
    }
}

impl Drop for MappedShm {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

fn wait_guest_ready(shm: &ShmLayout, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if shm.is_initialized() && shm.guest_state() == GuestState::Ready {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(5));
    }
    Err(format!(
        "timed out waiting for guest READY (initialized={}, state={:?})",
        shm.is_initialized(),
        shm.guest_state()
    ))
}

fn print_status(shm: &ShmLayout) {
    let hdr = &shm.header;
    let init = shm.is_initialized();
    let state = shm.guest_state();
    let gsp_state = shm.gsp_state();
    let dma_mib = hdr.dma_pool_mib.load(Ordering::Acquire);
    let boots = hdr.guest_boot_count.load(Ordering::Acquire);
    let vid = hdr.gpu_vendor_id.load(Ordering::Acquire) as u16;
    let did = hdr.gpu_device_id.load(Ordering::Acquire) as u16;
    let boot0 = hdr.gpu_pmc_boot_0.load(Ordering::Acquire);
    let boot42 = hdr.gpu_pmc_boot_42.load(Ordering::Acquire);
    let bar0 = hdr.gpu_bar0_addr.load(Ordering::Acquire);
    let bar1 = hdr.gpu_bar1_addr.load(Ordering::Acquire);
    let bar1_size = hdr.gpu_bar1_size.load(Ordering::Acquire);
    let vram_bytes = hdr.gpu_vram_bytes.load(Ordering::Acquire);

    println!("shm_initialized : {init}");
    println!("guest_state     : {state:?}");
    println!("guest_boots     : {boots}");
    println!("dma_pool        : {dma_mib} MiB");
    println!("gsp_state       : {gsp_state:?}");
    if vram_bytes > 0 {
        println!("gpu_vram        : {} MiB", vram_bytes / (1024 * 1024));
    }
    let telem = shm.read_gpu_telemetry();
    if telem.seq > 0 {
        if telem.temp_mc > 0 {
            println!("gpu_temp        : {:.1} C", (telem.temp_mc as f64) / 1000.0);
        }
        if telem.power_mw > 0 || telem.power_limit_mw > 0 {
            println!(
                "gpu_power       : {:.1} W / {:.1} W",
                (telem.power_mw as f64) / 1000.0,
                (telem.power_limit_mw as f64) / 1000.0
            );
        }
        if telem.vram_used_mib > 0 {
            println!("gpu_vram_used   : {} MiB", telem.vram_used_mib);
        }
        if telem.pstate != u32::MAX {
            println!("gpu_pstate      : {:#x} (seq={})", telem.pstate, telem.seq);
        } else {
            println!("gpu_pstate      : n/a (seq={})", telem.seq);
        }
    }
    if vid != 0 {
        let chip = ChipId::decode(boot0, boot42);
        println!("gpu_pci         : {vid:04x}:{did:04x} ({})", card_name(did));
        println!("gpu_bar0        : {bar0:#018x}");
        println!(
            "gpu_bar1        : {bar1:#018x} ({} MiB)",
            bar1_size / (1024 * 1024)
        );
        println!("gpu_pmc_boot_0  : {boot0:#010x}");
        println!("gpu_pmc_boot_42 : {boot42:#010x}");
        println!(
            "gpu_silicon     : arch={:#04x} impl={:#04x} rev={:x}.{:x} ga102={}",
            chip.arch,
            chip.implementation,
            chip.major_rev,
            chip.minor_rev,
            chip.is_ga102()
        );
    } else {
        println!("gpu_pci         : none");
    }
}

fn round_trip(
    shm: &ShmLayout,
    req: Message,
    timeout: Duration,
) -> Result<(Message, Duration), String> {
    let start = Instant::now();
    while shm.h2g.try_push(req).is_err() {
        if start.elapsed() > timeout {
            return Err("timed out pushing request to h2g ring".into());
        }
        std::hint::spin_loop();
    }

    loop {
        if let Some(reply) = shm.g2h.try_pop() {
            return Ok((reply, start.elapsed()));
        }
        if start.elapsed() > timeout {
            return Err(format!("timed out waiting for reply to seq={}", req.seq));
        }
        std::hint::spin_loop();
    }
}

fn env_f32(name: &str, default: f32, lo: f32, hi: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= lo && *v <= hi)
        .unwrap_or(default)
}

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(default)
}

/// Official dialect-aware sampling defaults, overridable per-request and via env vars.
/// - Muse Glimmer 1.5: temp=1.0, top_p=0.95, top_k=64, presence_penalty=0.0
/// - Qwen4 thinking:   temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0
/// - MistralV7:        temp=0.7, top_p=0.95, top_k=0,  presence_penalty=0.0
fn default_sampling_for_dialect(dialect: ChatDialect) -> SamplingParams {
    let (def_temp, def_top_p, def_top_k) = match dialect {
        ChatDialect::MuseGlimmer => (1.0f32, 0.95f32, 64u32),
        ChatDialect::Qwen4 => (1.0f32, 0.95f32, 20u32),
        ChatDialect::MistralV7 => (0.7f32, 0.95f32, 0u32),
    };
    SamplingParams {
        temperature: env_f32("CHAOS_DEFAULT_TEMP", def_temp, 0.0, 10.0),
        top_p: env_f32("CHAOS_DEFAULT_TOP_P", def_top_p, 1e-4, 1.0),
        top_k: env_u32("CHAOS_DEFAULT_TOP_K", def_top_k),
        min_p: env_f32("CHAOS_DEFAULT_MIN_P", 0.0, 0.0, 1.0),
        presence_penalty: env_f32("CHAOS_PRESENCE_PENALTY", 0.0, -2.0, 2.0),
        frequency_penalty: env_f32("CHAOS_FREQUENCY_PENALTY", 0.0, -2.0, 2.0),
    }
}

fn usage() {
    eprintln!("Usage:");
    eprintln!("  host-proxy status   [--shm PATH]");
    eprintln!("  host-proxy ping     [--shm PATH] [--count N] [--timeout-ms MS]");
    eprintln!("  host-proxy shutdown [--shm PATH] [--timeout-ms MS]");
    eprintln!(
        "  host-proxy serve    --model-bin PATH --tokenizer PATH [--shm PATH] [--listen ADDR] [--model NAME] [--max-seq N] [--loop-depth 0|1|2|3] [--vision-safetensors PATH] [--vision-max-pixels N] [--skip-load] [--regraph]"
    );
    eprintln!(
        "  host-proxy generate --model-bin PATH --tokenizer PATH --prompt TEXT [--shm PATH] [--max-tokens N] [--temp F] [--no-think] [--loop-depth 0|1|2|3] [--skip-load] [--regraph]"
    );
}

struct CliArgs {
    cmd: String,
    shm_path: PathBuf,
    count: u64,
    timeout_ms: u64,
    model_bin: Option<PathBuf>,
    tokenizer_path: Option<PathBuf>,
    listen: String,
    model_name: String,
    max_seq: u32,
    loop_depth: u32,
    skip_load: bool,
    regraph: bool,
    prompt: String,
    max_tokens: u32,
    temp: f32,
    enable_thinking: bool,
    vision_safetensors: Option<PathBuf>,
    vision_max_pixels: usize,
}

impl CliArgs {
    fn parse() -> Result<Self, ExitCode> {
        let args: Vec<String> = env::args().skip(1).collect();
        if args.is_empty() {
            usage();
            return Err(ExitCode::from(2));
        }

        let mut cfg = Self {
            cmd: args[0].clone(),
            shm_path: PathBuf::from(DEFAULT_SHM_PATH),
            count: 5,
            timeout_ms: 15_000,
            model_bin: None,
            tokenizer_path: None,
            listen: DEFAULT_LISTEN.to_string(),
            model_name: DEFAULT_MODEL_NAME.to_string(),
            max_seq: 131_072,
            loop_depth: 0, // 0 = auto (use adapter num_passes if present, else 1)
            skip_load: false,
            regraph: false,
            prompt: String::from("What is 2 + 2? Answer with just the number."),
            max_tokens: 128,
            temp: 0.0,
            enable_thinking: true,
            vision_safetensors: None,
            vision_max_pixels: DEFAULT_VISION_MAX_PIXELS,
        };

        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--shm" => {
                    i += 1;
                    if i >= args.len() {
                        eprintln!("--shm requires a path");
                        return Err(ExitCode::from(2));
                    }
                    cfg.shm_path = PathBuf::from(&args[i]);
                }
                "--count" => {
                    i += 1;
                    cfg.count = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(5);
                }
                "--timeout-ms" => {
                    i += 1;
                    cfg.timeout_ms = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(15_000);
                }
                "--model-bin" => {
                    i += 1;
                    cfg.model_bin = args.get(i).map(PathBuf::from);
                }
                "--tokenizer" => {
                    i += 1;
                    cfg.tokenizer_path = args.get(i).map(PathBuf::from);
                }
                "--listen" => {
                    i += 1;
                    if let Some(v) = args.get(i) {
                        cfg.listen = v.clone();
                    }
                }
                "--model" => {
                    i += 1;
                    if let Some(v) = args.get(i) {
                        cfg.model_name = v.clone();
                    }
                }
                "--max-seq" => {
                    i += 1;
                    cfg.max_seq = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(131_072);
                }
                "--loop-depth" => {
                    i += 1;
                    cfg.loop_depth = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
                }
                "--skip-load" => cfg.skip_load = true,
                "--regraph" => cfg.regraph = true,
                "--prompt" => {
                    i += 1;
                    if let Some(v) = args.get(i) {
                        cfg.prompt = v.clone();
                    }
                }
                "--max-tokens" => {
                    i += 1;
                    cfg.max_tokens = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(128);
                }
                "--temp" => {
                    i += 1;
                    cfg.temp = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                }
                "--no-think" => cfg.enable_thinking = false,
                "--vision-safetensors" => {
                    i += 1;
                    cfg.vision_safetensors = args.get(i).map(PathBuf::from);
                }
                "--vision-max-pixels" => {
                    i += 1;
                    cfg.vision_max_pixels = args
                        .get(i)
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(DEFAULT_VISION_MAX_PIXELS);
                }
                other => {
                    eprintln!("unknown argument: {other}");
                    usage();
                    return Err(ExitCode::from(2));
                }
            }
            i += 1;
        }

        Ok(cfg)
    }
}

fn cmd_ping(shm: &ShmLayout, count: u64, timeout: Duration) -> ExitCode {
    if let Err(e) = wait_guest_ready(shm, timeout) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    shm.header
        .host_state
        .store(HostState::Ready as u32, Ordering::Release);
    print_status(shm);

    let info_req = Message::new(MsgType::InfoRequest, 0, b"");
    match round_trip(shm, info_req, timeout) {
        Ok((resp, rtt)) => {
            let tag = String::from_utf8_lossy(resp.payload_slice());
            println!(
                "info            : {:?} payload=\"{}\" rtt={:.2} us",
                resp.kind(),
                tag,
                rtt.as_secs_f64() * 1e6
            );
        }
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }

    let mut min_us = f64::INFINITY;
    let mut max_us = 0.0f64;
    let mut sum_us = 0.0f64;
    for seq in 1..=count {
        let payload = format!("ping-{seq}");
        let req = Message::new(MsgType::Ping, seq, payload.as_bytes());
        match round_trip(shm, req, timeout) {
            Ok((resp, rtt)) => {
                if resp.kind() != MsgType::Pong
                    || resp.seq != seq
                    || resp.payload_slice() != payload.as_bytes()
                {
                    eprintln!(
                        "error: mismatched pong for seq={seq}: got kind={:?} seq={}",
                        resp.kind(),
                        resp.seq
                    );
                    return ExitCode::FAILURE;
                }
                let us = rtt.as_secs_f64() * 1e6;
                min_us = min_us.min(us);
                max_us = max_us.max(us);
                sum_us += us;
                println!("pong seq={seq} payload=\"{payload}\" rtt={us:.2} us");
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    if count > 0 {
        println!(
            "summary         : {count}/{count} OK  min={min_us:.2} us  avg={:.2} us  max={max_us:.2} us",
            sum_us / (count as f64)
        );
    }
    ExitCode::SUCCESS
}

fn cmd_shutdown(shm: &ShmLayout, timeout: Duration) -> ExitCode {
    if let Err(e) = wait_guest_ready(shm, timeout) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let req = Message::new(MsgType::Shutdown, 0, b"shutdown");
    match round_trip(shm, req, timeout) {
        Ok((resp, rtt)) => {
            println!(
                "shutdown ack    : {:?} payload=\"{}\" rtt={:.2} us",
                resp.kind(),
                String::from_utf8_lossy(resp.payload_slice()),
                rtt.as_secs_f64() * 1e6
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_generate(
    cfg: &CliArgs,
    tokenizer: &Tokenizer,
    model: &MappedModel,
    client: &mut ShmClient,
) -> ExitCode {
    let (toks, _) = tokenizer.encode_chat(
        &[(
            "user".to_string(),
            vec![tokenizer::ChatPart::Text(cfg.prompt.clone())],
        )],
        cfg.enable_thinking,
        None,
        None,
        &[],
    );
    eprintln!("[gen]  prompt tokens ({}): {:?}", toks.len(), toks);
    let eos_id = model
        .header()
        .map(|h| h.ple_eos_token_id)
        .unwrap_or_else(|| tokenizer.eos_token_id());
    if let Err(e) = client.reset_session(
        SamplingParams {
            temperature: cfg.temp,
            ..SamplingParams::default()
        },
        42,
        cfg.loop_depth,
    ) {
        eprintln!("reset failed: {e}");
        return ExitCode::FAILURE;
    }
    let t0 = Instant::now();
    let (mut cur, prefill_ns, mut p2, mut p1) = match client.prefill(model, &toks, eos_id) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("prefill failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut dec = StreamDecoder::new();
    let mut gen_cnt = 0u32;
    let mut dec_ns = 0u64;
    let dec_t0 = Instant::now();
    let mut gen_ids = Vec::new();
    for step in 0..cfg.max_tokens {
        if tokenizer.is_stop_token(cur) {
            break;
        }
        gen_cnt += 1;
        gen_ids.push(cur);
        print!("{}", dec.push(tokenizer.token_bytes(cur)));
        let _ = std::io::Write::flush(&mut std::io::stdout());
        if step + 1 >= cfg.max_tokens {
            break;
        }
        match client.decode_one(model, p2, p1, cur, eos_id) {
            Ok((nx, ns, np2, np1)) => {
                cur = nx;
                dec_ns += ns;
                p2 = np2;
                p1 = np1;
            }
            Err(e) => {
                eprintln!("\ndecode error: {e}");
                break;
            }
        }
    }
    println!("{}", dec.flush());
    let dec_s = dec_t0.elapsed().as_secs_f64().max(1e-6);
    eprintln!(
        "[gen]  prompt={} tok (TTFT {:.1} ms, GPU {:.1} ms) | gen={} tok ({:.1} tok/s wall, {:.1} tok/s GPU) | ids={:?}",
        toks.len(),
        ttft_ms,
        (prefill_ns as f64) * 1e-6,
        gen_cnt,
        (gen_cnt as f64) / dec_s,
        if dec_ns > 0 {
            (gen_cnt.saturating_sub(1) as f64) / ((dec_ns as f64) * 1e-9)
        } else {
            0.0
        },
        &gen_ids[..gen_ids.len().min(16)]
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let cfg = match CliArgs::parse() {
        Ok(c) => c,
        Err(code) => return code,
    };

    let mapped = match MappedShm::open(&cfg.shm_path) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let shm = match mapped.layout() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let timeout = Duration::from_millis(cfg.timeout_ms);

    match cfg.cmd.as_str() {
        "status" => {
            print_status(shm);
            ExitCode::SUCCESS
        }
        "ping" => cmd_ping(shm, cfg.count, timeout),
        "shutdown" => cmd_shutdown(shm, timeout),
        "serve" | "generate" => {
            let Some(ref mpath) = cfg.model_bin else {
                eprintln!("--model-bin PATH is required for {}", cfg.cmd);
                return ExitCode::from(2);
            };
            let Some(ref tpath) = cfg.tokenizer_path else {
                eprintln!("--tokenizer PATH is required for {}", cfg.cmd);
                return ExitCode::from(2);
            };
            if let Err(e) = wait_guest_ready(shm, timeout) {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
            shm.header
                .host_state
                .store(HostState::Ready as u32, Ordering::Release);
            let vram_mib = shm.header.gpu_vram_bytes.load(Ordering::Acquire) / (1024 * 1024);

            let model = match MappedModel::open(mpath) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("model open failed: {e}");
                    return ExitCode::FAILURE;
                }
            };

            let t_tok = Instant::now();
            let tokenizer = match Tokenizer::from_path(model.engine_kind(), tpath) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("tokenizer load failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            eprintln!(
                "[tok]  loaded {} ({}) in {:.2}s",
                tpath.display(),
                model.engine_kind().as_str(),
                t_tok.elapsed().as_secs_f64()
            );

            let mut client = match ShmClient::new(mapped.ptr, mapped.len) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("shm client init failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if !cfg.skip_load {
                if let Err(e) = client.load_model(
                    &model,
                    cfg.max_seq,
                    cfg.loop_depth,
                    cfg.regraph,
                    cfg.vision_safetensors.as_deref(),
                ) {
                    eprintln!("model load failed: {e}");
                    return ExitCode::FAILURE;
                }
            } else {
                let _ = client.query_cache_info();
            }

            if cfg.cmd == "serve" {
                let vision_backend = VisionBackend::from_engine(model.engine_kind());
                let vision_enabled = cfg.vision_safetensors.is_some() && vision_backend.is_some();
                let prefix_slots = client.prefix_slot_count();
                let max_seq_len = client.max_seq_len();
                let batch_slots = client.active_slot_count();
                let model = Arc::new(model);
                let metrics = Arc::new(ProxyMetrics::default());
                let digit0 = tokenizer.digit0_token_id();
                let host_draft_enabled = std::env::var("CHAOS_HOST_DRAFT")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(true);
                let job_tx = server::spawn_gpu_scheduler(
                    Arc::clone(&model),
                    client,
                    digit0,
                    host_draft_enabled,
                    Arc::clone(&metrics),
                );
                let default_sampling = default_sampling_for_dialect(tokenizer.dialect());
                let max_gen_tokens = env_u32("CHAOS_MAX_GEN_TOKENS", 65_536).clamp(1, 131_072);
                let default_max_tokens = env_u32("CHAOS_DEFAULT_MAX_TOKENS", 16_384).clamp(1, max_gen_tokens);
                let max_thinking_tokens = env_u32("CHAOS_MAX_THINKING_TOKENS", 8_192);
                let loop_guard_enabled = std::env::var("CHAOS_LOOP_GUARD")
                    .ok()
                    .map(|s| !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
                    .unwrap_or(true);
                eprintln!(
                    "[http] defaults: temp={:.2} top_p={:.2} top_k={} min_p={:.3} pres={:.2} freq={:.2} def_max={} max_gen={} max_think={} loop_guard={}",
                    default_sampling.temperature,
                    default_sampling.top_p,
                    default_sampling.top_k,
                    default_sampling.min_p,
                    default_sampling.presence_penalty,
                    default_sampling.frequency_penalty,
                    default_max_tokens,
                    max_gen_tokens,
                    max_thinking_tokens,
                    loop_guard_enabled,
                );
                let admin_token = std::env::var("HOST_PROXY_ADMIN_TOKEN")
                    .ok()
                    .map(|token| token.trim().to_string())
                    .filter(|token| !token.is_empty());
                let state = Arc::new(ServerState {
                    model_name: cfg.model_name,
                    default_loop_depth: cfg.loop_depth,
                    default_sampling,
                    default_max_tokens,
                    max_gen_tokens,
                    max_thinking_tokens,
                    loop_guard_enabled,
                    vram_mib,
                    prefix_slots,
                    max_seq_len,
                    batch_slots,
                    model,
                    vision_enabled,
                    vision_backend,
                    vision_max_pixels: cfg.vision_max_pixels,
                    digit0,
                    host_draft_enabled,
                    admin_token,
                    tokenizer,
                    job_tx,
                    shm: Arc::clone(&mapped),
                    metrics,
                });
                if let Err(e) = run_http_server(&cfg.listen, state) {
                    eprintln!("http server error: {e}");
                    return ExitCode::FAILURE;
                }
                ExitCode::SUCCESS
            } else {
                cmd_generate(&cfg, &tokenizer, &model, &mut client)
            }
        }
        _ => {
            usage();
            ExitCode::from(2)
        }
    }
}
