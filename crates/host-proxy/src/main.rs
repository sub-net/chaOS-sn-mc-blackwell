//! Host shared-memory IPC client, `.chaosbin` zero-pin loader, Qwen4 tokenizer,
//! and OpenAI-compatible HTTP/SSE server for `chaOS-sn-mc-blackwell`.

mod audio;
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

use chaos_drv_gb202::gpu::{ChipId, card_name};
use chaos_ipc::{GuestState, HostState, MIN_SHM_SIZE, Message, MsgType, ShmLayout};
use inference::ipc::SamplingParams;

use crate::model_store::{MappedModel, ShmClient};
use crate::server::{ProxyMetrics, ServerState, run_http_server};
use crate::tokenizer::{ChatDialect, StreamDecoder, Tokenizer};
use crate::vision::{DEFAULT_VISION_MAX_PIXELS, VisionBackend};

const DEFAULT_SHM_PATH: &str = "/dev/shm/chaos-blackwell-ipc";
const DEFAULT_LISTEN: &str = "[::]:8004";
const DEFAULT_MODEL_NAME: &str = "local-qwen4-38b";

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
            "gpu_silicon     : arch={:#04x} impl={:#04x} rev={:x}.{:x} gb202={}",
            chip.arch,
            chip.implementation,
            chip.major_rev,
            chip.minor_rev,
            chip.is_gb202()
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
/// - Muse Glimmer 1.5: temp=1.0, top_p=0.95, top_k=64, min_p=0.0,   presence_penalty=0.0
/// - Qwen4 thinking:   temp=1.0, top_p=0.95, top_k=20, min_p=0.0,   presence_penalty=0.0
/// - MistralV7:        temp=0.7, top_p=0.95, top_k=0,  min_p=0.005, presence_penalty=0.0
fn default_sampling_for_dialect(dialect: ChatDialect) -> SamplingParams {
    let (def_temp, def_top_p, def_top_k, def_min_p) = match dialect {
        ChatDialect::MuseGlimmer => (1.0f32, 0.95f32, 64u32, 0.0f32),
        ChatDialect::Qwen4 => (1.0f32, 0.95f32, 20u32, 0.0f32),
        ChatDialect::MistralV7 => (0.7f32, 0.95f32, 0u32, 0.005f32),
    };
    SamplingParams {
        temperature: env_f32("CHAOS_DEFAULT_TEMP", def_temp, 0.0, 10.0),
        top_p: env_f32("CHAOS_DEFAULT_TOP_P", def_top_p, 1e-4, 1.0),
        top_k: env_u32("CHAOS_DEFAULT_TOP_K", def_top_k),
        min_p: env_f32("CHAOS_DEFAULT_MIN_P", def_min_p, 0.0, 1.0),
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
        "  host-proxy serve    --model-bin PATH --tokenizer PATH [--shm PATH] [--listen ADDR] [--model NAME] [--max-seq N] [--loop-depth 0|1|2|3] [--vision-safetensors PATH] [--audio-safetensors PATH] [--vision-max-pixels N] [--skip-load] [--regraph]"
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
    audio_safetensors: Option<PathBuf>,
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
            audio_safetensors: None,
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
                "--audio-safetensors" => {
                    i += 1;
                    cfg.audio_safetensors = args.get(i).map(PathBuf::from);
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

            let audio_safetensors: Option<PathBuf> =
                if model.engine_kind() == inference::ipc::EngineKind::MiniCpmO {
                    if let Some(ref p) = cfg.audio_safetensors {
                        Some(p.clone())
                    } else if let Some(ref p) = cfg.vision_safetensors
                        && audio::has_minicpmo_audio_weights(p)
                    {
                        Some(p.clone())
                    } else {
                        None
                    }
                } else {
                    None
                };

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
                    audio_safetensors.as_deref(),
                ) {
                    eprintln!("model load failed: {e}");
                    return ExitCode::FAILURE;
                }
            } else {
                let _ = client.query_cache_info();
            }

            if model.engine_kind() == inference::ipc::EngineKind::NemoChonk {
                let coprune_cfg = parse_nc_coprune_env();
                if let Err(e) = client.set_coprune_cfg(coprune_cfg) {
                    eprintln!("[nc] set_coprune_cfg(0x{coprune_cfg:08x}) warning: {e}");
                } else if (coprune_cfg & inference::nemochonk::COPRUNE_ACCEPTMOE_FLAG) != 0 {
                    eprintln!(
                        "[nc] AcceptMoE CoPrune active: cfg=0x{coprune_cfg:08x} (beta={:.2} p_step={:.2} anchor={} k_floor={})",
                        (coprune_cfg & 0xFF) as f32 * 0.01,
                        ((coprune_cfg >> 8) & 0xFF) as f32 * 0.01,
                        (coprune_cfg >> 16) & 1,
                        (coprune_cfg >> 17) & 0x7F,
                    );
                } else if coprune_cfg != 0 {
                    eprintln!(
                        "[nc] LuckySpec CoPrune active: cfg=0x{coprune_cfg:06x} (k_min={} resid={} anchor={})",
                        coprune_cfg & 0xFF,
                        (coprune_cfg >> 8) & 0xFF,
                        (coprune_cfg >> 16) & 1
                    );
                }
                let frspec_tiles = parse_nc_frspec_env();
                if frspec_tiles < 8192 {
                    let perm = build_nc_frspec_perm(&tokenizer, inference::nemochonk::VOCAB_SIZE);
                    match client.set_frspec_perm(Some(&perm), frspec_tiles) {
                        Ok(repack_ns) => eprintln!(
                            "[nc] Lossless FR-Spec active: draft_vocab={}K ({frspec_tiles}/8192 tiles, repack={:.2}ms)",
                            (frspec_tiles * 32) / 1024,
                            repack_ns as f64 / 1e6
                        ),
                        Err(e) => eprintln!("[nc] set_frspec_perm({frspec_tiles}) warning: {e}"),
                    }
                } else if let Err(e) = client.set_frspec_perm(None, 8192) {
                    eprintln!("[nc] set_frspec_perm(8192) warning: {e}");
                }
                let dg_cfg = parse_nc_driftguard_env();
                if dg_cfg.is_enabled() {
                    let t_mask = std::time::Instant::now();
                    let (mask, protected_cnt) =
                        build_nc_driftguard_mask(&tokenizer, inference::nemochonk::VOCAB_SIZE);
                    match client.set_driftguard_cfg(dg_cfg, Some(&mask)) {
                        Ok(flags) => eprintln!(
                            "[nc] DriftGuard+AdaptiveSpec active: flags=0x{flags:x} tau_sharp={:.2} alpha={:.3} p_min={:.3} r_max={} m={} d_max={:.2} gamma={:.2} tau_piv={:.2} | protected={}/{} ({:.1}%, built={:.1}ms)",
                            dg_cfg.tau_sharp,
                            dg_cfg.alpha,
                            dg_cfg.p_min,
                            dg_cfg.r_max,
                            dg_cfg.m_consec,
                            dg_cfg.d_max,
                            dg_cfg.gamma,
                            dg_cfg.tau_piv,
                            protected_cnt,
                            inference::nemochonk::VOCAB_SIZE,
                            (protected_cnt as f64) * 100.0 / (inference::nemochonk::VOCAB_SIZE as f64),
                            t_mask.elapsed().as_secs_f64() * 1e3,
                        ),
                        Err(e) => eprintln!("[nc] set_driftguard_cfg warning: {e}"),
                    }
                } else if let Err(e) =
                    client.set_driftguard_cfg(inference::nemochonk::NcDriftGuardCfg::OFF, None)
                {
                    eprintln!("[nc] set_driftguard_cfg(off) warning: {e}");
                }
            }

            if cfg.cmd == "serve" {
                let vision_backend = VisionBackend::from_engine(model.engine_kind());
                let vision_enabled = cfg.vision_safetensors.is_some() && vision_backend.is_some();
                let audio_enabled = audio_safetensors.is_some();
                let prefix_slots = client.prefix_slot_count();
                let max_seq_len = client.max_seq_len();
                let batch_slots = client.active_slot_count();
                let model = Arc::new(model);
                let tokenizer = Arc::new(tokenizer);
                let metrics = Arc::new(ProxyMetrics::default());
                let digit0 = tokenizer.digit0_token_id();
                let job_tx = server::spawn_gpu_scheduler(
                    Arc::clone(&model),
                    Arc::clone(&tokenizer),
                    client,
                    digit0,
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
                    audio_enabled,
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

fn parse_nc_coprune_env() -> u32 {
    match std::env::var("CHAOS_NC_COPRUNE") {
        Ok(v) => parse_nc_coprune_str(&v),
        Err(_) => 0,
    }
}

fn parse_nc_coprune_str(input: &str) -> u32 {
    let raw = input.trim().to_ascii_lowercase();
    if raw.is_empty() || matches!(raw.as_str(), "0" | "off" | "false" | "exact") {
        return 0;
    }
    if let Some(hex) = raw.strip_prefix("0x") {
        if let Ok(v) = u32::from_str_radix(hex, 16) {
            return v;
        }
    }
    if let Ok(v) = raw.parse::<u32>() {
        return v;
    }
    // AcceptMoE (arXiv:2608.02989) syntax:
    //   "accept" | "accept:0.75" | "accept:b0.5:p0.72:a1:k0" | "accept:a0"
    if raw == "accept" || raw == "acceptmoe" || raw.starts_with("accept:") || raw.starts_with("acceptmoe:") {
        let mut beta_pct: u32 = 50;
        let mut p_step_pct: u32 = 72;
        let mut use_anc: bool = true;
        let mut k_floor: u32 = 0;
        if let Some((_, rest)) = raw.split_once(':') {
            for part in rest.split([':', ',']).filter(|s| !s.is_empty()) {
                if let Some(v) = part.strip_prefix('b') {
                    if let Ok(f) = v.parse::<f32>() {
                        if f.is_finite() {
                            beta_pct = (f.clamp(0.0, 2.0) * 100.0).round() as u32;
                        }
                    }
                } else if let Some(v) = part.strip_prefix('p') {
                    if let Ok(f) = v.parse::<f32>() {
                        if f.is_finite() {
                            p_step_pct = (f.clamp(0.20, 0.99) * 100.0).round() as u32;
                        }
                    }
                } else if let Some(v) = part.strip_prefix('a') {
                    if let Ok(n) = v.parse::<u32>() {
                        use_anc = n != 0;
                    }
                } else if let Some(v) = part.strip_prefix('k') {
                    if let Ok(n) = v.parse::<u32>() {
                        k_floor = n.min(9);
                    }
                } else if let Ok(f) = part.parse::<f32>() {
                    if f.is_finite() {
                        beta_pct = (f.clamp(0.0, 2.0) * 100.0).round() as u32;
                    }
                }
            }
        }
        return inference::nemochonk::encode_acceptmoe_cfg(beta_pct, p_step_pct, use_anc, k_floor);
    }
    // Shorthand like "k6r2a1", "k5r0a1", "k5r0", "k4r2"
    let mut k_min = 0u32;
    let mut resid = 0u32;
    let mut anc = 0u32;
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let tag = bytes[i];
        i += 1;
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let val: u32 = raw[start..i].parse().unwrap_or(0);
        match tag {
            b'k' => k_min = val.min(9),
            b'r' => resid = val.min(32),
            b'a' => anc = if val != 0 { 1 } else { 0 },
            _ => {}
        }
    }
    if k_min == 0 {
        0
    } else {
        k_min | (resid << 8) | (anc << 16)
    }
}

/// Parse `CHAOS_NC_FRSPEC` into a Q2 tile count (`<= 8192`, 32 rows/tile).
/// Default: `4096` (`128K` ASCII+Latin rank-ordered draft shortlist — 99.2-100% coverage, 100% lossless!).
fn parse_nc_frspec_env() -> u32 {
    let raw = match std::env::var("CHAOS_NC_FRSPEC") {
        Ok(v) => v.trim().to_ascii_lowercase(),
        Err(_) => return 4096,
    };
    if raw.is_empty() || matches!(raw.as_str(), "default" | "on" | "true" | "128k") {
        return 4096;
    }
    if matches!(raw.as_str(), "0" | "off" | "false" | "exact" | "262k" | "full") {
        return 8192;
    }
    if let Some(k_str) = raw.strip_suffix('k') {
        if let Ok(k) = k_str.parse::<u32>() {
            return (k.saturating_mul(32)).clamp(64, 8192);
        }
    }
    raw.parse::<u32>().map(|t| t.clamp(64, 8192)).unwrap_or(4096)
}

/// Build a lossless bijection `perm[0..vocab_size]` placing Tekken specials, all single bytes,
/// and all Latin-extended UTF-8 tokens (in corpus-frequency rank order) in the front tiles.
fn build_nc_frspec_perm(tokenizer: &tokenizer::Tokenizer, vocab_size: usize) -> Vec<u32> {
    let mut seen = vec![false; vocab_size];
    let mut perm = Vec::with_capacity(vocab_size);
    // 1. All special tokens (0..1000)
    for id in 0..1000.min(vocab_size) {
        seen[id] = true;
        perm.push(id as u32);
    }
    // 2. All 1-byte raw tokens (full UTF-8 fallback coverage)
    for id in 0..vocab_size {
        if !seen[id] && tokenizer.token_bytes(id as u32).len() == 1 {
            seen[id] = true;
            perm.push(id as u32);
        }
    }
    // 3. All ASCII + Latin-extended + common math/typographic tokens in Tekken rank order
    for id in 0..vocab_size {
        if seen[id] {
            continue;
        }
        let b = tokenizer.token_bytes(id as u32);
        if let Ok(s) = std::str::from_utf8(b) {
            if !s.is_empty()
                && s.chars().all(|c| {
                    (c as u32) < 0x0250
                        || "€—–…“”‘’•·×÷±≤≥≠≈∞→←↔⇒⇔°µΩαβγδελμπσφω".contains(c)
                })
            {
                seen[id] = true;
                perm.push(id as u32);
            }
        }
    }
    // 4. All remaining tokens (CJK, Cyrillic, Arabic, emoji, rare multi-byte) in rank order
    for id in 0..vocab_size {
        if !seen[id] {
            seen[id] = true;
            perm.push(id as u32);
        }
    }
    debug_assert_eq!(perm.len(), vocab_size);
    perm
}

/// Parse `CHAOS_NC_DRIFTGUARD` (default: `off` -> 100% exact / zero overhead).
/// Supported presets: `off`, `default` / `safe`, `safe+`, `strict`, `fast` / `aggressive`,
/// `fast+`, `adaptive` / `adaptivespec`, plus optional `:key=val` overrides
/// (`dmax`, `alpha`/`kappa`, `tau`, `pmin`, `rmax`, `m`, `gamma`/`g`, `piv`, `adapt`, `noadapt`).
fn parse_nc_driftguard_env() -> inference::nemochonk::NcDriftGuardCfg {
    match std::env::var("CHAOS_NC_DRIFTGUARD") {
        Ok(v) => parse_nc_driftguard_str(&v),
        Err(_) => inference::nemochonk::NcDriftGuardCfg::OFF,
    }
}

fn parse_nc_driftguard_str(input: &str) -> inference::nemochonk::NcDriftGuardCfg {
    use inference::nemochonk::{
        DG_FLAG_ADAPTIVE_SPEC, DG_FLAG_PIVOT_TRUNC, NcDriftGuardCfg,
    };
    let raw = input.trim().to_ascii_lowercase();
    if raw.is_empty() || matches!(raw.as_str(), "0" | "off" | "false" | "exact" | "none") {
        return NcDriftGuardCfg::OFF;
    }
    let (head, rest) = raw.split_once(':').unwrap_or((raw.as_str(), ""));
    let mut cfg = match head {
        "default" | "safe" | "on" | "true" | "1" => NcDriftGuardCfg::SAFE,
        "default+" | "safe+" => {
            let mut c = NcDriftGuardCfg::SAFE;
            c.flags |= DG_FLAG_PIVOT_TRUNC;
            c.tau_piv = 1.2;
            c
        }
        "strict" => NcDriftGuardCfg::STRICT,
        "fast" | "aggressive" => NcDriftGuardCfg::FAST,
        "fast+" | "aggressive+" => {
            let mut c = NcDriftGuardCfg::FAST;
            c.flags |= DG_FLAG_PIVOT_TRUNC;
            c.tau_piv = 1.2;
            c
        }
        "adaptive" | "adaptivespec" => NcDriftGuardCfg::ADAPTIVE,
        _ => return NcDriftGuardCfg::OFF,
    };
    for part in rest.split([':', ',']).filter(|s| !s.is_empty()) {
        if part == "noadapt" {
            cfg.flags &= !DG_FLAG_ADAPTIVE_SPEC;
        } else if part == "adapt" {
            cfg.flags |= DG_FLAG_ADAPTIVE_SPEC;
        } else if part == "piv" {
            cfg.flags |= DG_FLAG_PIVOT_TRUNC;
            if cfg.tau_piv <= 0.0 {
                cfg.tau_piv = 1.2;
            }
        } else if part == "nopiv" {
            cfg.flags &= !DG_FLAG_PIVOT_TRUNC;
            cfg.tau_piv = 0.0;
        } else if let Some((k, v)) = part.split_once('=') {
            match k {
                "dmax" | "d" => {
                    if let Ok(f) = v.parse::<f32>() && f.is_finite() {
                        cfg.d_max = f.clamp(0.0, 32.0);
                    }
                }
                "alpha" | "kappa" | "a" => {
                    if let Ok(f) = v.parse::<f32>() && f.is_finite() {
                        cfg.alpha = f.clamp(0.0, 1.0);
                    }
                }
                "tau" | "sharp" => {
                    if let Ok(f) = v.parse::<f32>() && f.is_finite() {
                        cfg.tau_sharp = f.clamp(0.0, 1.0);
                    }
                }
                "pmin" => {
                    if let Ok(f) = v.parse::<f32>() && f.is_finite() {
                        cfg.p_min = f.clamp(0.0, 1.0);
                    }
                }
                "rmax" | "r" => {
                    if let Ok(n) = v.parse::<u32>() {
                        cfg.r_max = n.clamp(1, 64);
                    }
                }
                "m" | "consec" => {
                    if let Ok(n) = v.parse::<u32>() {
                        cfg.m_consec = n.clamp(1, 8);
                    }
                }
                "gamma" | "g" => {
                    if let Ok(f) = v.parse::<f32>() && f.is_finite() {
                        cfg.gamma = f.clamp(0.0, 0.999);
                    }
                }
                "piv" => {
                    if let Ok(f) = v.parse::<f32>() && f.is_finite() {
                        if f > 0.0 {
                            cfg.flags |= DG_FLAG_PIVOT_TRUNC;
                            cfg.tau_piv = f.clamp(0.0, 16.0);
                        } else {
                            cfg.flags &= !DG_FLAG_PIVOT_TRUNC;
                            cfg.tau_piv = 0.0;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    cfg
}

/// Classify whether a Tekken vocabulary token belongs to the DriftGuard+ protected red-zone `R`
/// (`arXiv:2612.19204` §3.1): special/EOS, digits, operators/brackets/delimiters/punctuation,
/// Python multi-space indentation / control chars, control & negation keywords, DriftGuard+
/// English arithmetic quantifiers, and CJK fullwidth digits / negation / numerals / math symbols.
fn is_driftguard_protected_token(id: u32, bytes: &[u8], is_stop: bool) -> bool {
    // (f) EOS, all Tekken control/special tokens (0..1000), empty or raw incomplete UTF-8 byte tokens
    if id < 1000 || is_stop || bytes.is_empty() {
        return true;
    }
    let Ok(s) = std::str::from_utf8(bytes) else {
        return true;
    };
    // (c) Python multi-space indentation (`>= 2` spaces), tabs/newlines, or pure whitespace
    if s.contains("  ") || s.chars().all(|c| c.is_whitespace()) {
        return true;
    }
    for &b in bytes {
        // Control chars (\n, \r, \t, etc.)
        if b < 0x20 || b == 0x7F {
            return true;
        }
        // (a) ASCII digits 0-9
        if b.is_ascii_digit() {
            return true;
        }
        // (b) Math/logic/comparison/code operators, brackets, delimiters, quotes, identifiers `_`
        if matches!(
            b,
            b'+' | b'-'
                | b'*'
                | b'/'
                | b'%'
                | b'='
                | b'!'
                | b'<'
                | b'>'
                | b'&'
                | b'|'
                | b'^'
                | b'~'
                | b'?'
                | b':'
                | b';'
                | b','
                | b'.'
                | b'('
                | b')'
                | b'['
                | b']'
                | b'{'
                | b'}'
                | b'\\'
                | b'`'
                | b'"'
                | b'\''
                | b'#'
                | b'@'
                | b'$'
                | b'_'
        ) {
            return true;
        }
    }
    // (e) CJK fullwidth digits, CJK negation/numerals, Unicode arrows/math operators
    for c in s.chars() {
        let cp = c as u32;
        if (0xFF10..=0xFF19).contains(&cp)
            || (0x2070..=0x209F).contains(&cp)
            || (0x2190..=0x22FF).contains(&cp)
            || matches!(
                c,
                '×' | '÷' | '±' | '¬' | '°' | 'µ' | '¹' | '²' | '³'
                    | '不' | '没' | '沒' | '非' | '无' | '無' | '未' | '否' | '别' | '勿'
                    | '零' | '〇' | '一' | '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九'
                    | '十' | '百' | '千' | '万' | '萬' | '亿' | '億' | '两' | '兩'
            )
        {
            return true;
        }
    }
    // (d) Control & negation keywords + DriftGuard+ English arithmetic quantifiers
    let word = s.trim();
    if word.is_ascii() && (1..=12).contains(&word.len()) {
        let mut lower_buf = [0u8; 12];
        for (i, &b) in word.as_bytes().iter().enumerate() {
            lower_buf[i] = b.to_ascii_lowercase();
        }
        if let Ok(lw) = std::str::from_utf8(&lower_buf[..word.len()]) {
            if matches!(
                lw,
                // Negation & boolean/null literals
                "not" | "no" | "nor" | "never" | "none" | "neither" | "cannot" | "without"
                    | "false" | "true" | "null" | "nil" | "nan" | "inf" | "undefined"
                // Control & code syntax keywords
                    | "if" | "elif" | "else" | "for" | "while" | "loop" | "match" | "switch"
                    | "case" | "break" | "continue" | "return" | "yield" | "raise" | "throw"
                    | "try" | "except" | "catch" | "finally" | "def" | "fn" | "func" | "function"
                    | "class" | "struct" | "enum" | "impl" | "trait" | "pub" | "let" | "const"
                    | "var" | "mut" | "static" | "async" | "await" | "import" | "from" | "export"
                    | "use" | "mod" | "in" | "is" | "as" | "and" | "or" | "xor" | "pass" | "del"
                    | "assert" | "with" | "lambda" | "select" | "where" | "delete" | "drop"
                    | "insert" | "update"
                // DriftGuard+ arithmetic quantifiers & number words
                    | "half" | "twice" | "double" | "triple" | "quadruple" | "quarter" | "third"
                    | "fourth" | "fifth" | "total" | "remaining" | "remainder" | "sum"
                    | "difference" | "product" | "quotient" | "fewer" | "more" | "less"
                    | "greater" | "smaller" | "larger" | "equal" | "equals" | "plus" | "minus"
                    | "times" | "divided" | "percent" | "percentage" | "ratio" | "average"
                    | "mean" | "median" | "minimum" | "maximum" | "min" | "max"
                    | "zero" | "one" | "two" | "three" | "four" | "five" | "six" | "seven"
                    | "eight" | "nine" | "ten" | "hundred" | "thousand" | "million" | "billion"
                    | "negative" | "positive" | "even" | "odd" | "prime"
            ) {
                return true;
            }
        }
    }
    false
}

/// Build the 32 KiB (`vocab_size / 8 = 32,768 B`) protected-vocabulary bitmask once at boot.
/// Bit `(id & 7)` of `mask[id >> 3]` (equivalently `(u32_word[id >> 5] >> (id & 31)) & 1` on GPU)
/// is `1` iff token `id` is protected.
fn build_nc_driftguard_mask(tokenizer: &tokenizer::Tokenizer, vocab_size: usize) -> (Vec<u8>, usize) {
    let mut mask = vec![0u8; vocab_size.div_ceil(8)];
    let mut protected = 0usize;
    for id in 0..vocab_size {
        let tid = id as u32;
        if is_driftguard_protected_token(tid, tokenizer.token_bytes(tid), tokenizer.is_stop_token(tid))
        {
            mask[id >> 3] |= 1u8 << (id & 7);
            protected += 1;
        }
    }
    (mask, protected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference::nemochonk::{COPRUNE_ACCEPTMOE_DEFAULT, COPRUNE_ACCEPTMOE_FLAG, encode_acceptmoe_cfg};

    #[test]
    fn parse_nc_coprune_supports_legacy_and_acceptmoe_modes() {
        assert_eq!(parse_nc_coprune_str("off"), 0);
        assert_eq!(parse_nc_coprune_str("exact"), 0);
        assert_eq!(parse_nc_coprune_str("k5r0"), 5);
        assert_eq!(parse_nc_coprune_str("k5r0a1"), 5 | (1 << 16));
        assert_eq!(parse_nc_coprune_str("k6r2a1"), 6 | (2 << 8) | (1 << 16));

        assert_eq!(parse_nc_coprune_str("accept"), COPRUNE_ACCEPTMOE_DEFAULT);
        assert_eq!(
            parse_nc_coprune_str("accept:0.75"),
            encode_acceptmoe_cfg(75, 72, true, 0)
        );
        assert_eq!(
            parse_nc_coprune_str("accept:b0.65:p0.80:a0:k2"),
            encode_acceptmoe_cfg(65, 80, false, 2)
        );
        // Legacy modes must keep bit 24 clear so existing behavior is bit-identical.
        assert_eq!(parse_nc_coprune_str("k5r0") & COPRUNE_ACCEPTMOE_FLAG, 0);
        assert_ne!(parse_nc_coprune_str("accept") & COPRUNE_ACCEPTMOE_FLAG, 0);
    }

    #[test]
    fn acceptmoe_depth_derivation_and_base2_effective_rank_match_spec() {
        // Verify bit-manipulation depth extraction across solo B=8, L=4 D=3 (0x0249), L=8 D=2 (0x5555).
        let depth_of = |mask: u32, t: u32| -> u32 {
            let m_le = mask & ((2u32 << t) - 1u32);
            let anc = if m_le != 0 { 31 - m_le.leading_zeros() } else { 0 };
            t - anc
        };
        for t in 0..8u32 {
            assert_eq!(depth_of(0x0001, t), t);
        }
        for t in 0..12u32 {
            assert_eq!(depth_of(0x0249, t), t % 3);
        }
        for t in 0..16u32 {
            assert_eq!(depth_of(0x5555, t), t % 2);
        }

        // Verify base-2 entropy identity `2^(log2(Z) - (1/Z)*sum(u*log2(u))) == exp(-sum(q*ln(q)))`.
        let u = [0.60f32, 0.25, 0.10, 0.05];
        let z: f32 = u.iter().sum();
        let h_nat: f32 = u.iter().map(|&x| { let q = x / z; -q * q.ln() }).sum();
        let h2_fast: f32 = z.log2() - u.iter().map(|&x| x * x.log2()).sum::<f32>() / z;
        assert!((h_nat.exp() - h2_fast.exp2()).abs() < 1e-5);
        assert_eq!(h2_fast.exp2().ceil() as u32, 3);

        // Uniform over K=8 residual experts gives exact effective rank == 8.
        let unif = [0.125f32; 8];
        let zu: f32 = unif.iter().sum();
        let h2_u = zu.log2() - unif.iter().map(|&x| x * x.log2()).sum::<f32>() / zu;
        assert!((h2_u.exp2() - 8.0).abs() < 1e-5);
    }

    #[test]
    fn parse_nc_driftguard_presets_and_overrides() {
        use inference::nemochonk::{DG_FLAG_ADAPTIVE_SPEC, DG_FLAG_PIVOT_TRUNC, NcDriftGuardCfg};
        assert_eq!(parse_nc_driftguard_str(""), NcDriftGuardCfg::OFF);
        assert_eq!(parse_nc_driftguard_str("off"), NcDriftGuardCfg::OFF);
        assert_eq!(parse_nc_driftguard_str("exact"), NcDriftGuardCfg::OFF);
        assert!(!parse_nc_driftguard_str("0").is_enabled());

        assert_eq!(parse_nc_driftguard_str("default"), NcDriftGuardCfg::SAFE);
        assert_eq!(parse_nc_driftguard_str("safe"), NcDriftGuardCfg::SAFE);
        assert_eq!(parse_nc_driftguard_str("strict"), NcDriftGuardCfg::STRICT);
        assert_eq!(parse_nc_driftguard_str("fast"), NcDriftGuardCfg::FAST);
        assert_eq!(parse_nc_driftguard_str("aggressive"), NcDriftGuardCfg::FAST);
        assert_eq!(parse_nc_driftguard_str("adaptive"), NcDriftGuardCfg::ADAPTIVE);

        let safe_p = parse_nc_driftguard_str("safe+");
        assert_ne!(safe_p.flags & DG_FLAG_PIVOT_TRUNC, 0);
        assert!((safe_p.tau_piv - 1.2).abs() < 1e-6);

        let custom = parse_nc_driftguard_str("default:dmax=4.2:alpha=0.10:rmax=8:m=3:g=0.84:piv=1.1:noadapt");
        assert!(custom.is_enabled());
        assert!((custom.d_max - 4.2).abs() < 1e-6);
        assert!((custom.alpha - 0.10).abs() < 1e-6);
        assert_eq!(custom.r_max, 8);
        assert_eq!(custom.m_consec, 3);
        assert!((custom.gamma - 0.84).abs() < 1e-6);
        assert_ne!(custom.flags & DG_FLAG_PIVOT_TRUNC, 0);
        assert!((custom.tau_piv - 1.1).abs() < 1e-6);
        assert_eq!(custom.flags & DG_FLAG_ADAPTIVE_SPEC, 0);
    }

    #[test]
    fn driftguard_bitmask_classifies_tekken_tokens_and_packs_u32_parity() {
        // Special tokens & EOS (0..1000) -> protected
        assert!(is_driftguard_protected_token(2, b"</s>", true));
        assert!(is_driftguard_protected_token(9, b"[TOOL_CALLS]", false));
        assert!(is_driftguard_protected_token(34, b"[THINK]", false));
        // Digits, operators, brackets, punctuation, multi-space indent -> protected
        assert!(is_driftguard_protected_token(1048, b"0", false));
        assert!(is_driftguard_protected_token(2042, b" 42", false));
        assert!(is_driftguard_protected_token(1043, b"+", false));
        assert!(is_driftguard_protected_token(1061, b" == ", false));
        assert!(is_driftguard_protected_token(1040, b"(", false));
        assert!(is_driftguard_protected_token(1123, b"{", false));
        assert!(is_driftguard_protected_token(1046, b".", false));
        assert!(is_driftguard_protected_token(1044, b",", false));
        assert!(is_driftguard_protected_token(1010, b"\n", false));
        assert!(is_driftguard_protected_token(1500, b"    ", false));
        assert!(is_driftguard_protected_token(1501, b"foo_bar", false));
        // Control/negation keywords & DriftGuard+ arithmetic quantifiers -> protected
        assert!(is_driftguard_protected_token(1800, b" not", false));
        assert!(is_driftguard_protected_token(1801, b" return", false));
        assert!(is_driftguard_protected_token(1802, b" if", false));
        assert!(is_driftguard_protected_token(1803, b" half", false));
        assert!(is_driftguard_protected_token(1804, b" total", false));
        assert!(is_driftguard_protected_token(1805, b" remaining", false));
        // CJK fullwidth digits, negation, numerals, math symbols -> protected
        assert!(is_driftguard_protected_token(50000, "不".as_bytes(), false));
        assert!(is_driftguard_protected_token(50001, "没有".as_bytes(), false));
        assert!(is_driftguard_protected_token(50002, "三".as_bytes(), false));
        assert!(is_driftguard_protected_token(50003, "５".as_bytes(), false));
        assert!(is_driftguard_protected_token(50004, "≤".as_bytes(), false));
        // Incomplete raw UTF-8 bytes -> protected
        assert!(is_driftguard_protected_token(1200, &[0xE2, 0x80], false));

        // Ordinary prose words -> ELIGIBLE (not protected)
        assert!(!is_driftguard_protected_token(1500, b" the", false));
        assert!(!is_driftguard_protected_token(1501, b" system", false));
        assert!(!is_driftguard_protected_token(1502, b" quickly", false));
        assert!(!is_driftguard_protected_token(1503, b" explanation", false));
        assert!(!is_driftguard_protected_token(1504, b" architecture", false));
        assert!(!is_driftguard_protected_token(1505, "Bonjour".as_bytes(), false));

        // Verify little-endian u32 bit addressing matches GPU `(mask_u32[tok >> 5] >> (tok & 31)) & 1`
        let mut mask = vec![0u8; inference::nemochonk::DRIFTGUARD_MASK_BYTES];
        let test_ids = [2usize, 9, 31, 32, 33, 1000, 12345, 262_143];
        for &id in &test_ids {
            mask[id >> 3] |= 1u8 << (id & 7);
        }
        for &id in &test_ids {
            let w_off = (id >> 5) * 4;
            let word = u32::from_le_bytes(mask[w_off..w_off + 4].try_into().unwrap());
            assert_eq!((word >> (id & 31)) & 1, 1);
        }
        // Unset neighbor bit stays 0
        let w_off = (12346usize >> 5) * 4;
        let word = u32::from_le_bytes(mask[w_off..w_off + 4].try_into().unwrap());
        assert_eq!((word >> (12346 & 31)) & 1, 0);
    }
}
