//! Proxmox host shared-memory IPC client for `chaOS-sn-mc-blackwell`.
//!
//! Milestone 1 implements `ping`, `status`, and `shutdown` over the
//! `ivshmem-plain` backing file (default `/dev/shm/chaos-blackwell-ipc`).
//! Milestone 4 layers the OpenAI-compatible HTTP/SSE proxy and tokenizer on top.

use std::env;
use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use chaos_drv_gb202::gpu::{ChipId, card_name};
use chaos_ipc::{GuestState, HostState, MIN_SHM_SIZE, Message, MsgType, ShmLayout};

const DEFAULT_SHM_PATH: &str = "/dev/shm/chaos-blackwell-ipc";

struct MappedShm {
    ptr: *mut u8,
    len: usize,
}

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

fn round_trip(shm: &ShmLayout, req: Message, timeout: Duration) -> Result<(Message, Duration), String> {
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

fn usage() {
    eprintln!("Usage:");
    eprintln!("  host-proxy status   [--shm PATH]");
    eprintln!("  host-proxy ping     [--shm PATH] [--count N] [--timeout-ms MS]");
    eprintln!("  host-proxy shutdown [--shm PATH] [--timeout-ms MS]");
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        usage();
        return ExitCode::from(2);
    }

    let cmd = args[0].as_str();
    let mut shm_path = PathBuf::from(DEFAULT_SHM_PATH);
    let mut count: u64 = 5;
    let mut timeout_ms: u64 = 5000;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--shm" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--shm requires a path");
                    return ExitCode::from(2);
                }
                shm_path = PathBuf::from(&args[i]);
            }
            "--count" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--count requires a number");
                    return ExitCode::from(2);
                }
                match args[i].parse() {
                    Ok(v) => count = v,
                    Err(e) => {
                        eprintln!("invalid --count: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--timeout-ms" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--timeout-ms requires a number");
                    return ExitCode::from(2);
                }
                match args[i].parse() {
                    Ok(v) => timeout_ms = v,
                    Err(e) => {
                        eprintln!("invalid --timeout-ms: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            other => {
                eprintln!("unknown argument: {other}");
                usage();
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let mapped = match MappedShm::open(&shm_path) {
        Ok(m) => m,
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

    let timeout = Duration::from_millis(timeout_ms);

    match cmd {
        "status" => {
            print_status(shm);
            ExitCode::SUCCESS
        }
        "ping" => {
            if let Err(e) = wait_guest_ready(shm, timeout) {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
            shm.header
                .host_state
                .store(HostState::Ready as u32, Ordering::Release);
            print_status(shm);

            // Query unikernel build tag first.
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
        "shutdown" => {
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
                    return ExitCode::FAILURE;
                }
            }
        }
        _ => {
            usage();
            ExitCode::from(2)
        }
    }
}
