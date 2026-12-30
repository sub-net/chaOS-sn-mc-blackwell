#![no_std]
#![no_main]

//! `chaOS-sn-mc-blackwell` inference module compiled on top of `chaOS`.
//!
//! `chaOS` supplies UEFI boot, COM1 serial, ACPI MCFG, PCIe ECAM, physical DMA,
//! ESP file staging, `ivshmem-plain` IPC, and the optional `gpu-gb202` driver
//! (`ipv6` is disabled at compile time for a zero-network attack surface).

mod engine;
mod glimmer;
mod ipc;
mod minicpmo;
mod nemochonk;
mod qwen4;

use engine::ActiveEngine;
use inference::ipc::EngineKind;

use chaos::gb202::firmware::{Elf64View, FmcAuth};
use chaos::gb202::fsp;
use chaos::gb202::gpu::{self, ProbedGpu};
use chaos::gb202::gsp::{
    self, GspAbiVersion, GspSession, GspSystemInfo, StagedBootloader, StagedFirmware,
};
use chaos::gb202::runtime::BlackwellRuntime;
use chaos::ipc::{GspState, GuestState};
use chaos::pci::MmioRegion;
use chaos::pci::pci::{
    PCI_DEVICE_RTX_5090, PCI_DEVICE_RTX_PRO_6000_SERVER, PCI_DEVICE_RTX_PRO_6000_WS,
    PCI_DEVICE_RTX_PRO_6000_WS_ALT, PCI_DEVICE_RTX_PRO_6000D_MAXQ, PciDevice,
};
use chaos::{BootContext, Module, kprintln};

#[cfg(feature = "uefi")]
const FW_FMC_BIN: &str = "\\EFI\\NVIDIA\\fmc.bin";
#[cfg(feature = "uefi")]
const FW_FMC_AUTH: &str = "\\EFI\\NVIDIA\\fmc.auth";
#[cfg(feature = "uefi")]
const FW_GSP_BIN: &str = "\\EFI\\NVIDIA\\gsp.bin";

struct BlackwellModule;

/// Zero-copy POSIX `ustar` tar lookup for PVH `-initrd` multi-file firmware bundles
/// (`tar -cf blackwell-fw.tar fmc.bin fmc.auth gsp.bin`).
#[cfg(feature = "pvh")]
fn find_tar_entry<'a>(archive: &'a [u8], wanted: &str) -> Option<&'a [u8]> {
    let mut off = 0usize;
    while off + 512 <= archive.len() {
        let hdr = &archive[off..off + 512];
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        let name_end = hdr[..100].iter().position(|&b| b == 0).unwrap_or(100);
        let raw_name = core::str::from_utf8(&hdr[..name_end]).ok()?;
        let base_name = raw_name.rsplit('/').next().unwrap_or(raw_name);

        let mut size = 0usize;
        for &b in &hdr[124..136] {
            if b == 0 || b == b' ' {
                continue;
            }
            if !(b'0'..=b'7').contains(&b) {
                return None;
            }
            size = size.checked_mul(8)?.checked_add((b - b'0') as usize)?;
        }

        let data_start = off + 512;
        let data_end = data_start.checked_add(size)?;
        if data_end > archive.len() {
            return None;
        }
        if base_name == wanted {
            return Some(&archive[data_start..data_end]);
        }
        off = data_start + ((size + 511) & !511);
    }
    None
}

fn load_nvidia_firmware(
    ctx: &BootContext,
) -> Option<(&'static [u8], &'static [u8], &'static [u8])> {
    #[cfg(feature = "uefi")]
    if let (Some(fmc), Some(auth), Some(gsp)) = (
        ctx.staged_file(FW_FMC_BIN),
        ctx.staged_file(FW_FMC_AUTH),
        ctx.staged_file(FW_GSP_BIN),
    ) {
        return Some((fmc, auth, gsp));
    }
    #[cfg(feature = "pvh")]
    if let Some(archive) = ctx.initrd
        && let (Some(fmc), Some(auth), Some(gsp)) = (
            find_tar_entry(archive, "fmc.bin"),
            find_tar_entry(archive, "fmc.auth"),
            find_tar_entry(archive, "gsp.bin"),
        )
    {
        return Some((fmc, auth, gsp));
    }
    let _ = ctx;
    None
}

fn load_engine_kernels(ctx: &BootContext) -> Option<(EngineKind, &'static [u8])> {
    #[cfg(feature = "pvh")]
    if let Some(archive) = ctx.initrd {
        for kind in [
            EngineKind::MiniCpmO,
            EngineKind::Glimmer,
            EngineKind::NemoChonk,
            EngineKind::Qwen4,
        ] {
            if let Some(bundle) = find_tar_entry(archive, kind.kernel_tar_name()) {
                return Some((kind, bundle));
            }
        }
    }
    let _ = ctx;
    None
}

fn load_compute_shader(ctx: &BootContext) -> Option<&'static [u8]> {
    #[cfg(feature = "pvh")]
    if let Some(archive) = ctx.initrd
        && let Some(shader) = find_tar_entry(archive, "vecadd.bin")
    {
        return Some(shader);
    }
    let _ = ctx;
    None
}

impl Module for BlackwellModule {
    const NAME: &'static str = "chaOS-sn-mc-blackwell";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");
    #[cfg(feature = "uefi")]
    const STAGED_FILES: &'static [&'static str] = &[FW_FMC_BIN, FW_FMC_AUTH, FW_GSP_BIN];

    fn run(ctx: &mut BootContext) -> ! {
        let dma_mib = (ctx.dma.total_bytes() / (1024 * 1024)) as u32;
        if load_nvidia_firmware(ctx).is_none() {
            #[cfg(feature = "pvh")]
            kprintln!(
                "[fw]   no NVIDIA firmware bundle passed via -initrd (tar with fmc.bin/fmc.auth/gsp.bin)"
            );
            #[cfg(all(feature = "uefi", not(feature = "pvh")))]
            kprintln!("[fw]   no NVIDIA firmware staged on ESP (\\EFI\\NVIDIA\\)");
        }

        // Locate the first NVIDIA display controller on PCIe ECAM.
        let mut nvidia_dev: Option<PciDevice> = None;
        if let Some(ecam) = ctx.ecam {
            ecam.for_each_device(|dev| {
                if dev.is_nvidia_gpu() && nvidia_dev.is_none() {
                    nvidia_dev = Some(dev);
                }
            });
        }

        let mut gsp_state = GspState::Skipped;
        let mut gpu_vram_bytes = 0u64;
        let mut active_gsp: Option<(GspSession, MmioRegion, Option<MmioRegion>)> = None;
        let mut active_engine: Option<ActiveEngine> = None;

        let probed_gpu: Option<ProbedGpu> = if let (Some(ecam), Some(dev)) = (ctx.ecam, nvidia_dev)
        {
            kprintln!(
                "[gpu]  found {:04x}:{:04x} ({})",
                dev.vendor_id,
                dev.device_id,
                gpu::card_name(dev.device_id)
            );
            match unsafe { gpu::probe_nvidia_gpu(&ecam, dev) } {
                Ok(g) => {
                    kprintln!(
                        "[gpu]  BAR0={:#018x} ({} MiB)  BAR1={:#018x} ({} MiB)",
                        g.bar0.addr,
                        g.bar0.size / (1024 * 1024),
                        g.bar1.map_or(0, |b| b.addr),
                        g.bar1.map_or(0, |b| b.size / (1024 * 1024))
                    );
                    kprintln!(
                        "[gpu]  NV_PMC_BOOT_0={:#010x}  NV_PMC_BOOT_42={:#010x}",
                        g.chip.raw_boot_0,
                        g.chip.raw_boot_42
                    );
                    kprintln!(
                        "[gpu]  arch={:#04x} impl={:#04x} rev={:x}.{:x}  gb202={}",
                        g.chip.arch,
                        g.chip.implementation,
                        g.chip.major_rev,
                        g.chip.minor_rev,
                        g.chip.is_gb202()
                    );

                    let bar0 =
                        unsafe { MmioRegion::new(g.bar0.addr as usize, g.bar0.size as usize) };
                    let diag = fsp::read_diagnostics(&bar0);
                    kprintln!(
                        "[fsp]  status={:#010x} ucode=v{}.{} scratch2={:#x?}",
                        diag.boot_status,
                        diag.ucode_major,
                        diag.ucode_minor,
                        diag.scratch2
                    );

                    if g.chip.is_gb202() {
                        let (st, vram, sess) = try_boot_gsp(ctx, &bar0, &g);
                        gsp_state = st;
                        gpu_vram_bytes = vram;
                        if let Some(mut s) = sess {
                            let bar1_region = g.bar1.map(|b1| {
                                #[cfg(feature = "pvh")]
                                unsafe {
                                    let _ = chaos::paging::ensure_identity_mapped_mmio(
                                        b1.addr, 0x20_0000,
                                    );
                                }
                                unsafe { MmioRegion::new(b1.addr as usize, 0x20_0000) }
                            });
                            if let Some((kind, kb)) = load_engine_kernels(ctx) {
                                let mut rsink = ctx.log_writer();
                                match BlackwellRuntime::init(
                                    &bar0,
                                    bar1_region.as_ref(),
                                    &mut s,
                                    &mut ctx.dma,
                                    vram,
                                    &mut rsink,
                                ) {
                                    Ok(rt) => {
                                        match ActiveEngine::new(
                                            kind,
                                            rt,
                                            &bar0,
                                            bar1_region.as_ref(),
                                            kb,
                                        ) {
                                            Ok(eng) => active_engine = Some(eng),
                                            Err(err) => {
                                                let mut lsink = ctx.log_writer();
                                                s.log_rm.drain_to(&mut lsink);
                                                s.log_intr.drain_to(&mut lsink);
                                                kprintln!(
                                                    "[eng]  {} engine init failed: {:?}",
                                                    kind.as_str(),
                                                    err
                                                )
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        kprintln!("[rt]   BlackwellRuntime init failed: {:?}", err)
                                    }
                                }
                            } else {
                                let mut sink = ctx.log_writer();
                                match chaos::gb202::exec::run_ce_dma_smoke_test(
                                    &bar0,
                                    bar1_region.as_ref(),
                                    &mut s,
                                    &mut ctx.dma,
                                    &mut sink,
                                ) {
                                    Ok(rep) => kprintln!(
                                        "[ce]   hardware proof ok: engine={:#x} rl={} chid={} bytes={} dt={}ns",
                                        rep.engine_type,
                                        rep.runlist_id,
                                        rep.chid,
                                        rep.bytes_copied,
                                        rep.gpu_elapsed_ns
                                    ),
                                    Err(err) => kprintln!("[ce]   hardware proof failed: {:?}", err),
                                }
                                if let Some(shader) = load_compute_shader(ctx) {
                                    let mut csink = ctx.log_writer();
                                    match chaos::gb202::exec::run_compute_smoke_test(
                                        &bar0,
                                        bar1_region.as_ref(),
                                        &mut s,
                                        &mut ctx.dma,
                                        shader,
                                        &mut csink,
                                    ) {
                                        Ok(rep) => kprintln!(
                                            "[gr]   compute proof ok: rl={} chid={} elems={} dt={}ns",
                                            rep.runlist_id,
                                            rep.chid,
                                            rep.elements_verified,
                                            rep.gpu_elapsed_ns
                                        ),
                                        Err(err) => kprintln!("[gr]   compute proof failed: {:?}", err),
                                    }
                                }
                            }
                            active_gsp = Some((s, bar0, bar1_region));
                        }
                    }
                    Some(g)
                }
                Err(err) => {
                    kprintln!("[gpu]  probe failed: {:?}", err);
                    None
                }
            }
        } else {
            kprintln!("[gpu]  no NVIDIA GPU attached (local QEMU test mode)");
            None
        };

        let Some(shm) = ctx.ivshmem else {
            kprintln!("[ipc]  no ivshmem-plain device mapped; halting.");
            chaos::halt();
        };

        shm.init_guest();
        shm.record_dma_pool_mib(dma_mib);
        shm.record_gsp_state(gsp_state, gpu_vram_bytes);
        if let Some(g) = probed_gpu {
            shm.record_gpu_info(
                g.pci.vendor_id,
                g.pci.device_id,
                g.chip.raw_boot_0,
                g.chip.raw_boot_42,
                g.bar0.addr,
                g.bar1.map_or(0, |b| b.addr),
                g.bar1.map_or(0, |b| b.size),
            );
        }
        shm.set_guest_state(GuestState::Ready);
        kprintln!("[ipc]  ShmLayout initialized (READY). Entering poll loop.");

        ipc::ipc_poll_loop(shm, &mut ctx.dma, active_gsp, active_engine)
    }
}

fn detect_gsp_abi(elf: &Elf64View<'_>) -> GspAbiVersion {
    if let Ok(ver) = elf.section(".fwversion")
        && ver.starts_with(b"580.")
    {
        return GspAbiVersion::R580;
    }
    GspAbiVersion::R620
}

fn load_bootloader(ctx: &BootContext) -> Option<StagedBootloader<'static>> {
    #[cfg(feature = "pvh")]
    if let Some(archive) = ctx.initrd
        && let (Some(img), Some(desc)) = (
            find_tar_entry(archive, "bootloader.bin"),
            find_tar_entry(archive, "bootloader.desc"),
        )
        && desc.len() >= 0x34
    {
        let ver = u32::from_le_bytes(desc[0..4].try_into().ok()?);
        let (code_offset, data_offset, manifest_offset) = if ver >= 5 {
            (
                u32::from_le_bytes(desc[0x30..0x34].try_into().ok()?) as u64,
                u32::from_le_bytes(desc[0x28..0x2c].try_into().ok()?) as u64,
                u32::from_le_bytes(desc[0x20..0x24].try_into().ok()?) as u64,
            )
        } else {
            (0, 0, 0)
        };
        return Some(StagedBootloader {
            image: img,
            code_offset,
            data_offset,
            manifest_offset,
        });
    }
    let _ = ctx;
    None
}

fn try_boot_gsp(
    ctx: &mut BootContext,
    bar0: &MmioRegion,
    gpu: &ProbedGpu,
) -> (GspState, u64, Option<GspSession>) {
    let Some((fmc_image, fmc_auth_raw, gsp_bin)) = load_nvidia_firmware(ctx) else {
        kprintln!("[gsp]  skipping FSP->GSP-RM boot (provide NVIDIA firmware via ESP or -initrd tar)");
        return (GspState::Skipped, 0, None);
    };

    let Some(fmc_auth) = FmcAuth::from_bytes(fmc_auth_raw) else {
        kprintln!("[fw]   fmc.auth invalid length ({} bytes)", fmc_auth_raw.len());
        return (GspState::Failed, 0, None);
    };

    let elf = match Elf64View::parse(gsp_bin) {
        Ok(e) => e,
        Err(err) => {
            kprintln!("[fw]   invalid gsp.bin ELF64: {:?}", err);
            return (GspState::Failed, 0, None);
        }
    };

    let Ok(gsp_elf_image) = elf.section(".fwimage") else {
        kprintln!("[fw]   missing .fwimage section in gsp.bin");
        return (GspState::Failed, 0, None);
    };
    let Ok(gsp_signature) = elf
        .section(".fwsignature_gb20x")
        .or_else(|_| elf.section(".fwsignature_gb202"))
    else {
        kprintln!("[fw]   missing .fwsignature_gb20x section in gsp.bin");
        return (GspState::Failed, 0, None);
    };

    let abi = detect_gsp_abi(&elf);
    let fb_size_bytes = gpu::read_usable_vram_bytes(bar0).unwrap_or_else(|| infer_vram_bytes(gpu));
    let mut sys_info = GspSystemInfo::from_pci(
        gpu.bar0.addr,
        gpu.bar1.map_or(0, |b| b.addr),
        gpu.pci.addr.bus,
        gpu.pci.addr.dev,
        gpu.pci.addr.func,
        gpu.pci.vendor_id,
        gpu.pci.device_id,
        true,
    );
    sys_info.gpu_phys_inst_addr = gpu.bar2.map_or(0, |b| b.addr);
    sys_info.pci_sub_id = gpu.subsystem_id;
    if let Some(ecam) = ctx.ecam {
        sys_info.populate_host_bridge(&ecam);
    }
    kprintln!(
        "[gpu]  BAR2/INST={:#018x} ({} MiB)  subsys={:#010x}",
        sys_info.gpu_phys_inst_addr,
        gpu.bar2.map_or(0, |b| b.size / (1024 * 1024)),
        sys_info.pci_sub_id
    );
    let bootloader = load_bootloader(ctx);
    if let Some(bl) = bootloader {
        kprintln!(
            "[fw]   staged GB202 bootloader ({} B, code={:#x} data={:#x} manifest={:#x})",
            bl.image.len(),
            bl.code_offset,
            bl.data_offset,
            bl.manifest_offset
        );
    }
    #[cfg(feature = "pvh")]
    let external_bindata = ctx
        .initrd
        .and_then(|archive| find_tar_entry(archive, "ucodes.bin"));
    #[cfg(not(feature = "pvh"))]
    let external_bindata: Option<&[u8]> = None;

    let staged = StagedFirmware {
        fmc_image,
        fmc_auth,
        gsp_elf_image,
        gsp_signature,
        bootloader,
        external_bindata,
        fb_size_bytes,
        sys_info,
        abi,
    };
    let mut sink = ctx.log_writer();
    match gsp::boot_gsp_rm(bar0, &mut ctx.dma, &staged, &mut sink, 50_000_000) {
        Ok(session) => {
            let vram = session.fb_size_bytes;
            (GspState::Ready, vram, Some(session))
        }
        Err(err) => {
            kprintln!("[gsp]  boot failed: {:?}", err);
            (GspState::Failed, 0, None)
        }
    }
}

fn infer_vram_bytes(gpu: &ProbedGpu) -> u64 {
    if let Some(bar1) = gpu.bar1 {
        if bar1.size >= 16 * 1024 * 1024 * 1024 {
            return bar1.size;
        }
    }
    match gpu.pci.device_id {
        PCI_DEVICE_RTX_5090 => 32 * 1024 * 1024 * 1024,
        PCI_DEVICE_RTX_PRO_6000_WS
        | PCI_DEVICE_RTX_PRO_6000_WS_ALT
        | PCI_DEVICE_RTX_PRO_6000D_MAXQ
        | PCI_DEVICE_RTX_PRO_6000_SERVER => 96 * 1024 * 1024 * 1024,
        _ => 32 * 1024 * 1024 * 1024,
    }
}


chaos::entry!(BlackwellModule);
