#![no_std]
#![no_main]

//! `chaOS-sn-mc-ampere` inference module compiled on top of `chaOS`.
//!
//! `chaOS` supplies PVH/UEFI boot, COM1 serial, ACPI MCFG, PCIe ECAM, physical DMA,
//! ESP file staging, `ivshmem-plain` IPC, and the `gpu-ga102` bare-metal driver
//! (`ipv6` is disabled at compile time for a zero-network attack surface).

mod engine;
mod glimmer;

use engine::ActiveEngine;
use inference::ipc::EngineKind;

use chaos::ga102::firmware::Elf64View;
use chaos::ga102::gpu::{self, ProbedGpu};
use chaos::ga102::gsp::{
    self, GspAbiVersion, GspSession, GspSystemInfo, StagedBootloader, StagedFirmware,
};
use chaos::ga102::runtime::AmpereRuntime;
use chaos::ga102::speed_select;
use chaos::ga102::vbios_sec2::{self, VBIOS_MAX_BYTES};
use chaos::ipc::{
    BULK_OFFSET, GspState, GuestState, Message, MsgType, ShmGpuTelemetry, ShmLayout,
};
use chaos::pci::pci::{
    PCI_DEVICE_RTX_3080, PCI_DEVICE_RTX_3080_12G, PCI_DEVICE_RTX_3080_LHR, PCI_DEVICE_RTX_3080_TI,
    PCI_DEVICE_RTX_3090, PCI_DEVICE_RTX_3090_TI, PCI_DEVICE_RTX_A10, PCI_DEVICE_RTX_A40,
    PCI_DEVICE_RTX_A4500, PCI_DEVICE_RTX_A5000, PCI_DEVICE_RTX_A6000, PciDevice,
};
use chaos::pci::{Ecam, MmioRegion, PciAddr};
use chaos::{BootContext, Module, kprintln};

#[cfg(feature = "uefi")]
const FW_GSP_BIN: &str = "\\EFI\\NVIDIA\\gsp_ga10x.bin";
#[cfg(feature = "uefi")]
const FW_BOOTLOADER_BIN: &str = "\\EFI\\NVIDIA\\bootloader.bin";
#[cfg(feature = "uefi")]
const FW_BOOTLOADER_DESC: &str = "\\EFI\\NVIDIA\\bootloader.desc";
#[cfg(feature = "uefi")]
const FW_BOOTER_LOAD: &str = "\\EFI\\NVIDIA\\booter_load.bin";
#[cfg(feature = "uefi")]
const FW_UNLOCK_BOOTER_LOAD: &str = "\\EFI\\NVIDIA\\unlock_booter_load.bin";
#[cfg(feature = "uefi")]
const FW_BOOTER_UNLOAD: &str = "\\EFI\\NVIDIA\\booter_unload.bin";

struct AmpereModule;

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

/// Staged GA102 firmware blobs loaded from PVH `-initrd` tar or UEFI ESP.
struct Ga102FirmwareBlobs {
    gsp_bin: &'static [u8],
    bootloader: StagedBootloader<'static>,
    booter_load: &'static [u8],
    unlock_booter_load: Option<&'static [u8]>,
    booter_unload: Option<&'static [u8]>,
    external_bindata: Option<&'static [u8]>,
}

fn parse_bootloader_desc(img: &'static [u8], desc: Option<&'static [u8]>) -> StagedBootloader<'static> {
    // Support linux-firmware `bootloader-*.bin` wrapped in `nvfw_bin_hdr` (magic 0x10DE):
    // `[0x18..data_off]` holds `RM_RISCV_UCODE_DESC`, `[data_off..data_off+data_sz]` holds the raw image.
    let (img, desc) = if desc.is_none()
        && img.len() >= 0x24
        && u32::from_le_bytes(img[0..4].try_into().unwrap()) == 0x10DE
    {
        let hdr_off = u32::from_le_bytes(img[12..16].try_into().unwrap()) as usize;
        let data_off = u32::from_le_bytes(img[16..20].try_into().unwrap()) as usize;
        let data_sz = u32::from_le_bytes(img[20..24].try_into().unwrap()) as usize;
        if hdr_off < data_off && data_off.saturating_add(data_sz) <= img.len() {
            (&img[data_off..data_off + data_sz], Some(&img[hdr_off..data_off]))
        } else {
            (img, desc)
        }
    } else {
        (img, desc)
    };
    if let Some(d) = desc
        && d.len() >= 0x34
    {
        let ver = u32::from_le_bytes(d[0..4].try_into().unwrap());
        let (code_offset, data_offset, manifest_offset, app_version) = if ver >= 5 {
            (
                u32::from_le_bytes(d[0x30..0x34].try_into().unwrap()) as u64,
                u32::from_le_bytes(d[0x28..0x2C].try_into().unwrap()) as u64,
                u32::from_le_bytes(d[0x20..0x24].try_into().unwrap()) as u64,
                u32::from_le_bytes(d[0x08..0x0C].try_into().unwrap()),
            )
        } else {
            (0, 0, 0, 0)
        };
        StagedBootloader {
            image: img,
            code_offset,
            data_offset,
            manifest_offset,
            app_version,
        }
    } else {
        StagedBootloader {
            image: img,
            code_offset: 0,
            data_offset: 0,
            manifest_offset: 0,
            app_version: 0,
        }
    }
}

fn load_nvidia_firmware(ctx: &BootContext) -> Option<Ga102FirmwareBlobs> {
    #[cfg(feature = "uefi")]
    if let (Some(gsp_bin), Some(bl_img), Some(booter_load)) = (
        ctx.staged_file(FW_GSP_BIN),
        ctx.staged_file(FW_BOOTLOADER_BIN),
        ctx.staged_file(FW_BOOTER_LOAD),
    ) {
        return Some(Ga102FirmwareBlobs {
            gsp_bin,
            bootloader: parse_bootloader_desc(bl_img, ctx.staged_file(FW_BOOTLOADER_DESC)),
            booter_load,
            unlock_booter_load: ctx.staged_file(FW_UNLOCK_BOOTER_LOAD),
            booter_unload: ctx.staged_file(FW_BOOTER_UNLOAD),
            external_bindata: None,
        });
    }
    #[cfg(feature = "pvh")]
    if let Some(archive) = ctx.initrd
        && let Some(gsp_bin) =
            find_tar_entry(archive, "gsp_ga10x.bin").or_else(|| find_tar_entry(archive, "gsp.bin"))
        && let Some(bl_img) = find_tar_entry(archive, "bootloader.bin")
        && let Some(booter_load) = find_tar_entry(archive, "booter_load.bin")
    {
        return Some(Ga102FirmwareBlobs {
            gsp_bin,
            bootloader: parse_bootloader_desc(bl_img, find_tar_entry(archive, "bootloader.desc")),
            booter_load,
            unlock_booter_load: find_tar_entry(archive, "unlock_booter_load.bin"),
            booter_unload: find_tar_entry(archive, "booter_unload.bin"),
            external_bindata: find_tar_entry(archive, "ucodes.bin")
                .or_else(|| find_tar_entry(archive, "ucodes_ga10x.bin")),
        });
    }
    let _ = ctx;
    None
}

fn load_engine_kernels(ctx: &BootContext) -> Option<(EngineKind, &'static [u8])> {
    #[cfg(feature = "pvh")]
    if let Some(archive) = ctx.initrd {
        if let Some(bundle) = find_tar_entry(archive, "glimmer_sm86_kernels.bin")
            .or_else(|| find_tar_entry(archive, "glimmer_kernels.bin"))
        {
            return Some((EngineKind::Glimmer, bundle));
        }
    }
    let _ = ctx;
    None
}

impl Module for AmpereModule {
    const NAME: &'static str = "chaOS-sn-mc-ampere";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");
    #[cfg(feature = "uefi")]
    const STAGED_FILES: &'static [&'static str] = &[
        FW_GSP_BIN,
        FW_BOOTLOADER_BIN,
        FW_BOOTLOADER_DESC,
        FW_BOOTER_LOAD,
        FW_UNLOCK_BOOTER_LOAD,
        FW_BOOTER_UNLOAD,
    ];

    fn run(ctx: &mut BootContext) -> ! {
        let dma_mib = (ctx.dma.total_bytes() / (1024 * 1024)) as u32;
        let fw_blobs = load_nvidia_firmware(ctx);
        if fw_blobs.is_none() {
            #[cfg(feature = "pvh")]
            kprintln!(
                "[fw]   no NVIDIA GA102 firmware bundle in -initrd (tar with gsp_ga10x.bin, bootloader.bin, booter_load.bin)"
            );
            #[cfg(all(feature = "uefi", not(feature = "pvh")))]
            kprintln!("[fw]   no NVIDIA GA102 firmware staged on ESP (\\EFI\\NVIDIA\\)");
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
        let mut teardown_ctx: Option<(Ecam, PciAddr, &'static [u8])> = None;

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
                        "[gpu]  arch={:#04x} impl={:#04x} rev={:x}.{:x}  ga102={}",
                        g.chip.arch,
                        g.chip.implementation,
                        g.chip.major_rev,
                        g.chip.minor_rev,
                        g.chip.is_ga102()
                    );

                    let bar0 =
                        unsafe { MmioRegion::new(g.bar0.addr as usize, g.bar0.size as usize) };
                    let ss = speed_select::try_unlock(&bar0);
                    kprintln!("[gpu]  SM speed-select: {:?}", ss);

                    if g.chip.is_ga102() {
                        let (st, vram, sess) =
                            try_boot_gsp(ctx, &ecam, &bar0, &g, fw_blobs.as_ref());
                        gsp_state = st;
                        gpu_vram_bytes = vram;
                        if let Some(mut s) = sess {
                            let ss_post = speed_select::probe(&bar0);
                            kprintln!("[gpu]  SM speed-select (post-GSP): {:?}", ss_post);
                            if let Some(ul) = fw_blobs.as_ref().and_then(|b| b.booter_unload) {
                                teardown_ctx = Some((ecam, g.pci.addr, ul));
                            }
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
                                match AmpereRuntime::init(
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
                                        kprintln!("[rt]   AmpereRuntime init failed: {:?}", err)
                                    }
                                }
                            } else {
                                kprintln!("[eng]  no glimmer_sm86_kernels.bin in -initrd; GSP-RM ready without inference engine");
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

        ipc_poll_loop(shm, &mut ctx.dma, active_gsp, active_engine, teardown_ctx)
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

fn try_boot_gsp(
    ctx: &mut BootContext,
    ecam: &Ecam,
    bar0: &MmioRegion,
    gpu: &ProbedGpu,
    blobs: Option<&Ga102FirmwareBlobs>,
) -> (GspState, u64, Option<GspSession>) {
    let Some(blobs) = blobs else {
        kprintln!("[gsp]  skipping GA102 VBIOS/SEC2->GSP-RM boot (stage NVIDIA firmware via ESP or -initrd tar)");
        return (GspState::Skipped, 0, None);
    };

    let elf = match Elf64View::parse(blobs.gsp_bin) {
        Ok(e) => e,
        Err(err) => {
            kprintln!("[fw]   invalid gsp_ga10x.bin ELF64: {:?}", err);
            return (GspState::Failed, 0, None);
        }
    };

    let Ok(gsp_elf_image) = elf.section(".fwimage") else {
        kprintln!("[fw]   missing .fwimage section in gsp_ga10x.bin");
        return (GspState::Failed, 0, None);
    };
    let Ok(gsp_signature) = elf
        .section(".fwsignature_ga10x")
        .or_else(|_| elf.section(".fwsignature_ga102"))
    else {
        kprintln!("[fw]   missing .fwsignature_ga10x section in gsp_ga10x.bin");
        return (GspState::Failed, 0, None);
    };

    let abi = detect_gsp_abi(&elf);
    let fw_ver_str = elf
        .section(".fwversion")
        .ok()
        .and_then(|b| core::str::from_utf8(b).ok())
        .map(|s| s.trim_end_matches('\0').trim())
        .unwrap_or("unknown");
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
    sys_info.populate_host_bridge(ecam);
    kprintln!(
        "[gpu]  BAR2/INST={:#018x} ({} MiB)  subsys={:#010x}",
        sys_info.gpu_phys_inst_addr,
        gpu.bar2.map_or(0, |b| b.size / (1024 * 1024)),
        sys_info.pci_sub_id
    );
    kprintln!(
        "[fw]   abi={:?} ver={} bootloader={} B (code={:#x} data={:#x} manifest={:#x}) booter_load={} B unlock_booter={} B ucodes={} B",
        abi,
        fw_ver_str,
        blobs.bootloader.image.len(),
        blobs.bootloader.code_offset,
        blobs.bootloader.data_offset,
        blobs.bootloader.manifest_offset,
        blobs.booter_load.len(),
        blobs.unlock_booter_load.map_or(0, |b| b.len()),
        blobs.external_bindata.map_or(0, |b| b.len()),
    );

    let fw_version_major = fw_ver_str
        .split('.')
        .next()
        .and_then(|major| major.parse::<u16>().ok())
        .unwrap_or(0);
    let staged = StagedFirmware {
        gsp_elf_image,
        gsp_signature,
        bootloader: blobs.bootloader,
        booter_load: blobs.booter_load,
        booter_unload: blobs.booter_unload,
        external_bindata: blobs.external_bindata,
        vbios_override: None,
        fb_size_bytes,
        sys_info,
        abi,
        fw_version_major,
        fw_version: fw_ver_str,
    };
    let unlock_staged = StagedFirmware {
        gsp_elf_image,
        gsp_signature,
        bootloader: blobs.bootloader,
        booter_load: blobs.unlock_booter_load.unwrap_or(blobs.booter_load),
        booter_unload: blobs.booter_unload,
        external_bindata: blobs.external_bindata,
        vbios_override: None,
        fb_size_bytes,
        sys_info,
        abi,
        fw_version_major,
        fw_version: fw_ver_str,
    };
    let mut sink = ctx.log_writer();
    // Tensor-Core rate unlock: opens `FEAT_OVR_PLM`/`WPR_CFG_PLM` from the pinned
    // GA102 `610.43.03` SEC2 `booter_load` signature image (supplied either as a
    // dedicated `unlock_booter_load.bin` alongside a 615/620 `booter_load.bin`, or
    // as `booter_load.bin` itself), writes `SS0`/`SS1`, then PCIe-FLRs the function
    // back to the cold-boot state for the GSP boot below. Fails closed (zero MMIO
    // writes) unless the unlock booter matches the pinned `610.43.03` geometry.
    match chaos::ga102::tensor_unlock::unlock_ga102(
        ecam,
        gpu.pci.addr,
        bar0,
        &mut ctx.dma,
        &unlock_staged,
        chaos::time::now_us,
        &mut sink,
    ) {
        Ok(()) => kprintln!("[unlock] Tensor-Core full-rate unlock applied"),
        Err(err) => kprintln!("[unlock] not applied: {:?}", err),
    }
    match gsp::boot_gsp_rm(
        ecam,
        gpu.pci.addr,
        bar0,
        &mut ctx.dma,
        &staged,
        &mut sink,
        600_000_000,
    ) {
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
    if let Some(bar1) = gpu.bar1
        && bar1.size >= 8 * 1024 * 1024 * 1024
    {
        return bar1.size;
    }
    match gpu.pci.device_id {
        PCI_DEVICE_RTX_3090 | PCI_DEVICE_RTX_3090_TI | PCI_DEVICE_RTX_A5000 | PCI_DEVICE_RTX_A10 => {
            24 * 1024 * 1024 * 1024
        }
        PCI_DEVICE_RTX_3080 | PCI_DEVICE_RTX_3080_LHR => 10 * 1024 * 1024 * 1024,
        PCI_DEVICE_RTX_3080_12G | PCI_DEVICE_RTX_3080_TI => 12 * 1024 * 1024 * 1024,
        PCI_DEVICE_RTX_A4500 => 20 * 1024 * 1024 * 1024,
        PCI_DEVICE_RTX_A6000 | PCI_DEVICE_RTX_A40 => 48 * 1024 * 1024 * 1024,
        _ => 24 * 1024 * 1024 * 1024,
    }
}

fn push_reply(shm: &ShmLayout, msg: Message) {
    while shm.g2h.try_push(msg).is_err() {
        core::hint::spin_loop();
    }
}

fn send_error(shm: &ShmLayout, seq: u64, code: u32) {
    let reply = Message::new(MsgType::ErrorResponse, seq, &code.to_le_bytes());
    push_reply(shm, reply);
}

const BULK_MAX_BYTES: usize = 15 * 1024 * 1024;

fn shm_bulk_slice_at(shm: &ShmLayout, off: usize, len: usize) -> Option<&'static [u8]> {
    if off.checked_add(len).is_none_or(|end| end > BULK_MAX_BYTES) {
        return None;
    }
    let base = (shm as *const ShmLayout as *const u8).wrapping_add(BULK_OFFSET + off);
    // SAFETY: `ivshmem-plain` BAR2 is 16 MiB and identity-mapped at boot; `BULK_OFFSET` = 1 MiB.
    Some(unsafe { core::slice::from_raw_parts(base, len) })
}

fn shm_bulk_slice(shm: &ShmLayout, len: usize) -> Option<&'static [u8]> {
    shm_bulk_slice_at(shm, 0, len)
}

fn shm_bulk_slice_mut_at(shm: &ShmLayout, off: usize, len: usize) -> Option<&'static mut [u8]> {
    if off.checked_add(len).is_none_or(|end| end > BULK_MAX_BYTES) {
        return None;
    }
    let base = (shm as *const ShmLayout as *mut u8).wrapping_add(BULK_OFFSET + off);
    // SAFETY: SPSC RPC protocol gives guest exclusive access to the addressed slot until reply push.
    Some(unsafe { core::slice::from_raw_parts_mut(base, len) })
}

fn shm_bulk_slice_mut(shm: &ShmLayout, len: usize) -> Option<&'static mut [u8]> {
    shm_bulk_slice_mut_at(shm, 0, len)
}

fn refresh_gpu_telemetry(
    shm: &ShmLayout,
    active_gsp: &mut Option<(GspSession, MmioRegion, Option<MmioRegion>)>,
    active_engine: Option<&ActiveEngine>,
    log_reading: bool,
) {
    if let (Some(eng), Some((session, bar0, _))) = (active_engine, active_gsp.as_mut()) {
        let t = eng.runtime().query_telemetry(bar0, session);
        if t.is_fresh() {
            shm.record_gpu_telemetry(ShmGpuTelemetry {
                temp_mc: t.temp_mc,
                mem_temp_mc: t.mem_temp_mc,
                power_mw: t.power_mw,
                power_limit_mw: t.power_limit_mw,
                gpc_mhz: t.gpc_mhz,
                mclk_mhz: t.mclk_mhz,
                fan_rpm: t.fan_rpm,
                throttle_mask: t.throttle_mask,
                pstate: t.pstate,
                vram_used_mib: t.vram_used_mib,
                seq: 0,
            });
            if log_reading {
                kprintln!(
                    "[telem] temp={}.{}C mem={}.{}C pwr={}W/{}W clk={}/{}MHz fan={}rpm thr={:#x} pstate={:#x} vram={}MiB",
                    t.temp_mc / 1000,
                    (t.temp_mc % 1000) / 100,
                    t.mem_temp_mc / 1000,
                    (t.mem_temp_mc % 1000) / 100,
                    t.power_mw / 1000,
                    t.power_limit_mw / 1000,
                    t.gpc_mhz,
                    t.mclk_mhz,
                    t.fan_rpm,
                    t.throttle_mask,
                    t.pstate,
                    t.vram_used_mib,
                );
            }
        } else {
            shm.invalidate_gpu_telemetry(t.power_limit_mw, t.vram_used_mib);
            kprintln!(
                "[telem] STALE/BUS_LOST (bus_lost={} st={:#x})",
                t.bus_lost,
                t.temp_status,
            );
        }
    }
}

fn ipc_poll_loop(
    shm: &ShmLayout,
    dma: &mut chaos::dma::DmaAllocator,
    mut active_gsp: Option<(GspSession, MmioRegion, Option<MmioRegion>)>,
    mut active_engine: Option<ActiveEngine>,
    teardown_ctx: Option<(Ecam, PciAddr, &'static [u8])>,
) -> ! {
    const TELEM_INTERVAL_NS: u64 = 2_000_000_000;
    refresh_gpu_telemetry(shm, &mut active_gsp, active_engine.as_ref(), true);
    let mut last_telem_ns: u64 = chaos::time::now_ns();
    let mut idle_spins: u32 = 0;
    loop {
        if let Some(msg) = shm.h2g.try_pop() {
            idle_spins = 0;
            match msg.kind() {
                MsgType::Ping => {
                    kprintln!("[ipc]  rx Ping seq={} len={}", msg.seq, msg.flags);
                    push_reply(shm, Message::new(MsgType::Pong, msg.seq, msg.payload_slice()));
                }
                MsgType::InfoRequest => {
                    kprintln!("[ipc]  rx InfoRequest seq={}", msg.seq);
                    push_reply(
                        shm,
                        Message::new(MsgType::InfoResponse, msg.seq, b"chaOS-sn-mc-ampere"),
                    );
                }
                MsgType::ModelInit => {
                    let p = msg.payload_slice();
                    let hdr_len = if p.len() >= 4 {
                        u32::from_le_bytes(p[0..4].try_into().unwrap()) as usize
                    } else {
                        0
                    };
                    let max_seq = if p.len() >= 8 {
                        u32::from_le_bytes(p[4..8].try_into().unwrap())
                    } else {
                        engine::DEFAULT_MAX_SEQ_LEN
                    };
                    let loop_depth = if p.len() >= 12 {
                        u32::from_le_bytes(p[8..12].try_into().unwrap())
                    } else {
                        0
                    };
                    let want_vision = p.len() >= 16
                        && u32::from_le_bytes(p[12..16].try_into().unwrap()) != 0;
                    if let (Some(eng), Some((_, bar0, bar1)), Some(bulk)) = (
                        active_engine.as_mut(),
                        active_gsp.as_ref(),
                        shm_bulk_slice(shm, hdr_len),
                    ) {
                        match eng.init_model(bar0, bar1.as_ref(), dma, bulk, max_seq, loop_depth, want_vision) {
                            Ok(()) => {
                                push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &[]));
                            }
                            Err(err) => {
                                kprintln!("[q4]   ModelInit failed: {:?}", err);
                                send_error(shm, msg.seq, 1);
                            }
                        }
                    } else {
                        send_error(shm, msg.seq, 2);
                    }
                }
                MsgType::ModelChunk => {
                    let p = msg.payload_slice();
                    if p.len() >= 12
                        && let (Some(eng), Some((_, bar0, bar1))) =
                            (active_engine.as_mut(), active_gsp.as_ref())
                    {
                        let vram_off = u64::from_le_bytes(p[0..8].try_into().unwrap());
                        let len = u32::from_le_bytes(p[8..12].try_into().unwrap()) as usize;
                        let bulk_off = if p.len() >= 16 {
                            u32::from_le_bytes(p[12..16].try_into().unwrap()) as usize
                        } else {
                            0
                        };
                        let async_slot = if p.len() >= 20 {
                            Some(u32::from_le_bytes(p[16..20].try_into().unwrap()) as usize)
                        } else {
                            None
                        };
                        if let Some(bulk) = shm_bulk_slice_at(shm, bulk_off, len) {
                            let res = if let Some(slot) = async_slot {
                                eng.upload_weight_chunk_async(bar0, bar1.as_ref(), slot, vram_off, bulk)
                            } else {
                                eng.upload_weight_chunk(bar0, bar1.as_ref(), vram_off, bulk)
                            };
                            match res {
                                Ok(()) => {
                                    // In async mode `ce.bounce[slot]` already owns the chunk and CE DMA
                                    // is in flight, so releasing `ivshmem[slot]` immediately overlaps
                                    // host pread(chunk+1) with GPU CE DMA(chunk).
                                    push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &[]));
                                }
                                Err(err) => {
                                    kprintln!("[q4]   ModelChunk@{:#x} failed: {:?}", vram_off, err);
                                    send_error(shm, msg.seq, 3);
                                }
                            }
                        } else {
                            send_error(shm, msg.seq, 4);
                        }
                    } else {
                        send_error(shm, msg.seq, 5);
                    }
                }
                MsgType::ModelFinalize => {
                    let finalized = if let (Some(eng), Some((_, bar0, bar1))) =
                        (active_engine.as_mut(), active_gsp.as_ref())
                    {
                        match eng.finalize_graph(bar0, bar1.as_ref()) {
                            Ok(n_qmds) => {
                                push_reply(
                                    shm,
                                    Message::new(
                                        MsgType::ModelAck,
                                        msg.seq,
                                        &(n_qmds as u32).to_le_bytes(),
                                    ),
                                );
                                true
                            }
                            Err(err) => {
                                kprintln!("[q4]   ModelFinalize failed: {:?}", err);
                                send_error(shm, msg.seq, 6);
                                false
                            }
                        }
                    } else {
                        send_error(shm, msg.seq, 7);
                        false
                    };
                    if finalized {
                        refresh_gpu_telemetry(shm, &mut active_gsp, active_engine.as_ref(), true);
                        last_telem_ns = chaos::time::now_ns();
                    }
                }
                MsgType::SessionReset => {
                    let p = msg.payload_slice();
                    let temp = if p.len() >= 4 {
                        f32::from_le_bytes(p[0..4].try_into().unwrap())
                    } else {
                        0.0
                    };
                    let seed = if p.len() >= 12 {
                        u64::from_le_bytes(p[4..12].try_into().unwrap())
                    } else {
                        1
                    };
                    let req_loop_depth = if p.len() >= 16 {
                        u32::from_le_bytes(p[12..16].try_into().unwrap())
                    } else {
                        0
                    };
                    let sampling = inference::ipc::SamplingParams::decode(
                        temp,
                        if p.len() >= 16 { &p[16..] } else { &[] },
                    );
                    if let (Some(eng), Some((_, bar0, bar1))) =
                        (active_engine.as_mut(), active_gsp.as_ref())
                    {
                        match eng.reset_session(bar0, bar1.as_ref(), sampling, seed, req_loop_depth)
                        {
                            Ok(()) => {
                                push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &[]));
                            }
                            Err(err) => {
                                kprintln!("[q4]   SessionReset failed: {:?}", err);
                                send_error(shm, msg.seq, 8);
                            }
                        }
                    } else {
                        send_error(shm, msg.seq, 9);
                    }
                }
                MsgType::TokenStep => {
                    let p = msg.payload_slice();
                    if p.len() >= 8
                        && let (Some(eng), Some((session, bar0, bar1))) =
                            (active_engine.as_mut(), active_gsp.as_mut())
                    {
                        let arg0 = u32::from_le_bytes(p[0..4].try_into().unwrap());
                        let mode = u32::from_le_bytes(p[4..8].try_into().unwrap());
                        match mode {
                            inference::ipc::STEP_MODE_DF_MASK_INIT => {
                                let embed_bytes = eng.embed_bytes();
                                if let Some(bulk) = shm_bulk_slice(shm, embed_bytes) {
                                    match eng.set_df_mask(bar0, bar1.as_ref(), bulk) {
                                        Ok(()) => push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &[])),
                                        Err(_) => send_error(shm, msg.seq, 13),
                                    }
                                } else {
                                    send_error(shm, msg.seq, 14);
                                }
                            }
                            inference::ipc::STEP_MODE_DF_DRAFT => {
                                let embed_bytes = eng.embed_bytes();
                                if let Some(bulk) = shm_bulk_slice(shm, embed_bytes) {
                                    match eng.step_draft(bar0, bar1.as_ref(), arg0, bulk) {
                                        Ok((draft_ids, conf_u8, gpu_ns)) => {
                                            let mut out = [0u8; 44];
                                            for i in 0..7 {
                                                out[i * 4..i * 4 + 4].copy_from_slice(&draft_ids[i].to_le_bytes());
                                            }
                                            out[28..36].copy_from_slice(&gpu_ns.to_le_bytes());
                                            out[36..43].copy_from_slice(&conf_u8);
                                            out[43] = 0xDF;
                                            push_reply(shm, Message::new(MsgType::OutputToken, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            kprintln!("[q4]   DfDraft failed: {:?}", err);
                                            send_error(shm, msg.seq, 15);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 16);
                                }
                            }
                            inference::ipc::STEP_MODE_DF_VERIFY => {
                                let byte_len = (arg0 as usize).saturating_mul(eng.pair_bytes());
                                if let Some(bulk) = shm_bulk_slice(shm, byte_len.saturating_add(60)) {
                                    let mut draft_ids = [0u32; 15];
                                    for i in 0..15 {
                                        let o = byte_len + i * 4;
                                        draft_ids[i] = u32::from_le_bytes(bulk[o..o + 4].try_into().unwrap());
                                    }
                                    match eng.step_verify(bar0, bar1.as_ref(), &bulk[..byte_len], arg0, &draft_ids) {
                                        Ok((accept_len, toks, hidraft_sel, gpu_ns)) => {
                                            if let Some(out_bulk) = shm_bulk_slice_mut(shm, 64 + 26 * 4) {
                                                for i in 0..16 {
                                                    out_bulk[i * 4..i * 4 + 4].copy_from_slice(&toks[i].to_le_bytes());
                                                }
                                                for i in 0..26 {
                                                    let o = 64 + i * 4;
                                                    out_bulk[o..o + 4].copy_from_slice(&hidraft_sel[i].to_le_bytes());
                                                }
                                            }
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&accept_len.to_le_bytes());
                                            out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(shm, Message::new(MsgType::OutputToken, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            let (gg, gp, pb, qm) = eng.runtime().debug_gr_state(bar0);
                                            kprintln!(
                                                "[q4]   DfVerify failed: {:?} (GP_GET={} GP_PUT={} pb={}B qmds={})",
                                                err, gg, gp, pb, qm
                                            );
                                            let mut lsink = chaos::serial::LogWriter;
                                            session.log_rm.drain_to(&mut lsink);
                                            session.log_intr.drain_to(&mut lsink);
                                            send_error(shm, msg.seq, 17);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 18);
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_SAVE => {
                                let active_slot = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                match eng.save_prefix_slot_from_active(bar0, bar1.as_ref(), arg0, active_slot) {
                                    Ok((saved_pos, dma_ns)) => {
                                        let mut out = [0u8; 12];
                                        out[0..4].copy_from_slice(&saved_pos.to_le_bytes());
                                        out[4..12].copy_from_slice(&dma_ns.to_le_bytes());
                                        push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                    }
                                    Err(err) => {
                                        kprintln!("[q4]   CacheSave slot={} active={} failed: {:?}", arg0, active_slot, err);
                                        send_error(shm, msg.seq, 19);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_RESTORE => {
                                let temp = if p.len() >= 12 {
                                    f32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0.0
                                };
                                let seed = if p.len() >= 20 {
                                    u64::from_le_bytes(p[12..20].try_into().unwrap())
                                } else {
                                    1
                                };
                                let req_loop_depth = if p.len() >= 24 {
                                    u32::from_le_bytes(p[20..24].try_into().unwrap())
                                } else {
                                    0
                                };
                                let sampling = inference::ipc::SamplingParams::decode(
                                    temp,
                                    if p.len() >= 24 { &p[24..] } else { &[] },
                                );
                                match eng.restore_prefix_slot(
                                    bar0,
                                    bar1.as_ref(),
                                    arg0,
                                    sampling,
                                    seed,
                                    req_loop_depth,
                                ) {
                                    Ok((restored_pos, dma_ns)) => {
                                        let mut out = [0u8; 12];
                                        out[0..4].copy_from_slice(&restored_pos.to_le_bytes());
                                        out[4..12].copy_from_slice(&dma_ns.to_le_bytes());
                                        push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                    }
                                    Err(err) => {
                                        kprintln!("[q4]   CacheRestore slot={} failed: {:?}", arg0, err);
                                        send_error(shm, msg.seq, 20);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_INFO => {
                                let (slots, max_seq, kv_tok_bytes, prefix_max_seq, active_slots, pf_cap, aux_max_seq) =
                                    eng.cache_info();
                                let mut out = [0u8; 32];
                                out[0..4].copy_from_slice(&slots.to_le_bytes());
                                out[4..8].copy_from_slice(&max_seq.to_le_bytes());
                                out[8..12].copy_from_slice(&kv_tok_bytes.to_le_bytes());
                                out[12..16].copy_from_slice(&prefix_max_seq.to_le_bytes());
                                out[16..20].copy_from_slice(&active_slots.to_le_bytes());
                                out[20..24].copy_from_slice(&pf_cap.to_le_bytes());
                                out[24..28].copy_from_slice(&aux_max_seq.to_le_bytes());
                                out[28..32].copy_from_slice(&(eng.kind() as u32).to_le_bytes());
                                push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                            }
                            inference::ipc::STEP_MODE_CACHE_EXPORT_META => {
                                match eng.export_prefix_meta(arg0) {
                                    Ok((saved_pos, use_t1, total_bytes)) => {
                                        let mut out = [0u8; 16];
                                        out[0..4].copy_from_slice(&saved_pos.to_le_bytes());
                                        out[4..8].copy_from_slice(&u32::from(use_t1).to_le_bytes());
                                        out[8..16].copy_from_slice(&total_bytes.to_le_bytes());
                                        push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                    }
                                    Err(err) => {
                                        kprintln!("[q4]   CacheExportMeta slot={} failed: {:?}", arg0, err);
                                        send_error(shm, msg.seq, 33);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_EXPORT_CHUNK => {
                                if p.len() < 20 {
                                    send_error(shm, msg.seq, 34);
                                } else {
                                    let byte_offset = u64::from_le_bytes(p[8..16].try_into().unwrap());
                                    let chunk_len = u32::from_le_bytes(p[16..20].try_into().unwrap()) as usize;
                                    let bulk_off = if p.len() >= 24 {
                                        u32::from_le_bytes(p[20..24].try_into().unwrap()) as usize
                                    } else {
                                        0
                                    };
                                    let Some(dst_buf) = shm_bulk_slice_mut_at(shm, bulk_off, chunk_len) else {
                                        send_error(shm, msg.seq, 34);
                                        continue;
                                    };
                                    match eng.export_prefix_chunk(
                                        bar0,
                                        bar1.as_ref(),
                                        arg0,
                                        byte_offset,
                                        dst_buf,
                                    ) {
                                        Ok((written, dma_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&written.to_le_bytes());
                                            out[4..12].copy_from_slice(&dma_ns.to_le_bytes());
                                            push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   CacheExportChunk slot={} off={} len={} failed: {:?}",
                                                arg0,
                                                byte_offset,
                                                chunk_len,
                                                err
                                            );
                                            send_error(shm, msg.seq, 35);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_IMPORT_BEGIN => {
                                if p.len() < 16 {
                                    send_error(shm, msg.seq, 36);
                                } else {
                                    let saved_pos = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let use_t1 = u32::from_le_bytes(p[12..16].try_into().unwrap()) != 0;
                                    match eng.import_prefix_begin(arg0, saved_pos, use_t1) {
                                        Ok((total_bytes, evicted_mask)) => {
                                            let mut out = [0u8; 12];
                                            out[0..8].copy_from_slice(&total_bytes.to_le_bytes());
                                            out[8..12].copy_from_slice(&evicted_mask.to_le_bytes());
                                            push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   CacheImportBegin slot={} pos={} failed: {:?}",
                                                arg0,
                                                saved_pos,
                                                err
                                            );
                                            send_error(shm, msg.seq, 37);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_IMPORT_CHUNK => {
                                if p.len() < 24 {
                                    send_error(shm, msg.seq, 38);
                                } else {
                                    let byte_offset = u64::from_le_bytes(p[8..16].try_into().unwrap());
                                    let chunk_len = u32::from_le_bytes(p[16..20].try_into().unwrap()) as usize;
                                    let is_final = u32::from_le_bytes(p[20..24].try_into().unwrap()) != 0;
                                    let bulk_off = if p.len() >= 28 {
                                        u32::from_le_bytes(p[24..28].try_into().unwrap()) as usize
                                    } else {
                                        0
                                    };
                                    let Some(src_buf) = shm_bulk_slice_at(shm, bulk_off, chunk_len) else {
                                        send_error(shm, msg.seq, 38);
                                        continue;
                                    };
                                    match eng.import_prefix_chunk(
                                        bar0,
                                        bar1.as_ref(),
                                        arg0,
                                        byte_offset,
                                        src_buf,
                                        is_final,
                                    ) {
                                        Ok((written, dma_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&written.to_le_bytes());
                                            out[4..12].copy_from_slice(&dma_ns.to_le_bytes());
                                            push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   CacheImportChunk slot={} off={} len={} final={} failed: {:?}",
                                                arg0,
                                                byte_offset,
                                                chunk_len,
                                                is_final,
                                                err
                                            );
                                            send_error(shm, msg.seq, 39);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_EVICT => {
                                match eng.evict_prefix_slot(arg0) {
                                    Ok(freed) => {
                                        push_reply(
                                            shm,
                                            Message::new(MsgType::ModelAck, msg.seq, &freed.to_le_bytes()),
                                        );
                                    }
                                    Err(err) => {
                                        kprintln!("[q4]   CacheEvict slot={} failed: {:?}", arg0, err);
                                        send_error(shm, msg.seq, 40);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_SET_CLK_OFFSETS => {
                                let gpc_mhz = arg0 as i32;
                                let mem_eff_mhz = if p.len() >= 12 {
                                    i32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let probe_only = if p.len() >= 16 {
                                    u32::from_le_bytes(p[12..16].try_into().unwrap()) != 0
                                } else {
                                    true
                                };
                                let gpc_max_req = if p.len() >= 20 {
                                    u32::from_le_bytes(p[16..20].try_into().unwrap())
                                } else {
                                    0
                                };
                                let r = eng.runtime_mut().apply_clock_offsets(
                                    bar0,
                                    session,
                                    gpc_mhz,
                                    mem_eff_mhz,
                                    probe_only,
                                );
                                kprintln!(
                                    "[clk]  probe={} req=(gpc={}MHz, mclk_eff={}MHz) applied=({}kHz, {}kHz) vbios_gpc=[{},{}]kHz vbios_mclk=[{},{}]kHz mask={:#x} status={:#x}",
                                    probe_only,
                                    gpc_mhz,
                                    mem_eff_mhz,
                                    r.gpc_applied_khz,
                                    r.mclk_applied_khz,
                                    r.gpc_min_khz,
                                    r.gpc_max_khz,
                                    r.mclk_min_khz,
                                    r.mclk_max_khz,
                                    r.patched_mask,
                                    r.status
                                );
                                let (max_khz, max_st) = if gpc_max_req != 0 {
                                    // `u32::MAX` = explicit reset to unlocked (`0`), else clamp to [210, 5000] MHz.
                                    let target = if gpc_max_req == u32::MAX { 0 } else { gpc_max_req };
                                    static mut LARGE_CLK_SCRATCH: [u8; chaos::ga102::runtime::LARGE_RM_CTRL_SCRATCH_BYTES] =
                                        [0u8; chaos::ga102::runtime::LARGE_RM_CTRL_SCRATCH_BYTES];
                                    let scratch = unsafe {
                                        core::slice::from_raw_parts_mut(
                                            core::ptr::addr_of_mut!(LARGE_CLK_SCRATCH).cast::<u8>(),
                                            chaos::ga102::runtime::LARGE_RM_CTRL_SCRATCH_BYTES,
                                        )
                                    };
                                    let res = eng.runtime_mut().apply_gpc_clk_max(bar0, session, target, scratch);
                                    kprintln!(
                                        "[clk]  gpc_max req={}MHz applied={}kHz status={:#x}",
                                        target, res.0, res.1
                                    );
                                    res
                                } else {
                                    (0, 0)
                                };
                                let mut out = [0u8; 40];
                                out[0..4].copy_from_slice(&r.status.to_le_bytes());
                                out[4..8].copy_from_slice(&r.patched_mask.to_le_bytes());
                                out[8..12].copy_from_slice(&(r.gpc_applied_khz as u32).to_le_bytes());
                                out[12..16].copy_from_slice(&(r.mclk_applied_khz as u32).to_le_bytes());
                                out[16..20].copy_from_slice(&(r.gpc_min_khz as u32).to_le_bytes());
                                out[20..24].copy_from_slice(&(r.gpc_max_khz as u32).to_le_bytes());
                                out[24..28].copy_from_slice(&(r.mclk_min_khz as u32).to_le_bytes());
                                out[28..32].copy_from_slice(&(r.mclk_max_khz as u32).to_le_bytes());
                                out[32..36].copy_from_slice(&max_khz.to_le_bytes());
                                out[36..40].copy_from_slice(&max_st.to_le_bytes());
                                push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                            }
                            inference::ipc::STEP_MODE_SET_POWER_LIMIT => {
                                let mut lsink = chaos::serial::LogWriter;
                                let eff_mw = eng.runtime_mut().set_power_limit_mw(
                                    bar0,
                                    session,
                                    arg0,
                                    &mut lsink,
                                );
                                push_reply(
                                    shm,
                                    Message::new(MsgType::ModelAck, msg.seq, &eff_mw.to_le_bytes()),
                                );
                            }
                            inference::ipc::STEP_MODE_HIDRAFT_EXPORT => {
                                if p.len() < 16 {
                                    send_error(shm, msg.seq, 41);
                                } else {
                                    let start_page = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let num_pages = u32::from_le_bytes(p[12..16].try_into().unwrap());
                                    let need = (num_pages as usize).saturating_mul(eng.hidraft_page_bytes());
                                    let Some(dst_buf) = shm_bulk_slice_mut(shm, need) else {
                                        send_error(shm, msg.seq, 41);
                                        continue;
                                    };
                                    match eng.hidraft_export_pages(
                                        bar0,
                                        bar1.as_ref(),
                                        arg0,
                                        start_page,
                                        num_pages,
                                        dst_buf,
                                    ) {
                                        Ok((written, dma_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&written.to_le_bytes());
                                            out[4..12].copy_from_slice(&dma_ns.to_le_bytes());
                                            push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   HiDraftExport slot={} start={} n={} failed: {:?}",
                                                arg0, start_page, num_pages, err
                                            );
                                            send_error(shm, msg.seq, 42);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_HIDRAFT_INSTALL => {
                                if p.len() < 12 {
                                    send_error(shm, msg.seq, 43);
                                } else {
                                    let num_pages = u32::from_le_bytes(p[8..12].try_into().unwrap()) as usize;
                                    let hdr_bytes = num_pages.saturating_mul(16);
                                    let data_bytes = num_pages.saturating_mul(eng.hidraft_page_bytes());
                                    let tot = hdr_bytes.saturating_add(data_bytes);
                                    if num_pages == 0 || num_pages > 32 {
                                        send_error(shm, msg.seq, 43);
                                        continue;
                                    }
                                    let Some(src_buf) = shm_bulk_slice(shm, tot) else {
                                        send_error(shm, msg.seq, 43);
                                        continue;
                                    };
                                    let mut entries = [inference::qwen4::kernels::HiDraftXferEntry::default(); 32];
                                    for i in 0..num_pages {
                                        let o = i * 16;
                                        entries[i] = inference::qwen4::kernels::HiDraftXferEntry {
                                            orig_page: u32::from_le_bytes(src_buf[o..o + 4].try_into().unwrap()),
                                            dst_vpage: u32::from_le_bytes(src_buf[o + 4..o + 8].try_into().unwrap()),
                                            ring_page: u32::from_le_bytes(src_buf[o + 8..o + 12].try_into().unwrap()),
                                            _pad: 0,
                                        };
                                    }
                                    match eng.hidraft_install_pages(
                                        bar0,
                                        bar1.as_ref(),
                                        arg0,
                                        &entries[..num_pages],
                                        &src_buf[hdr_bytes..tot],
                                    ) {
                                        Ok(dma_ns) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &dma_ns.to_le_bytes()),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   HiDraftInstall slot={} n={} failed: {:?}",
                                                arg0, num_pages, err
                                            );
                                            send_error(shm, msg.seq, 44);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_SLOT_RESET => {
                                let temp = if p.len() >= 12 {
                                    f32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0.0
                                };
                                let seed = if p.len() >= 20 {
                                    u64::from_le_bytes(p[12..20].try_into().unwrap())
                                } else {
                                    1
                                };
                                let req_loop_depth = if p.len() >= 24 {
                                    u32::from_le_bytes(p[20..24].try_into().unwrap())
                                } else {
                                    0
                                };
                                let sampling = inference::ipc::SamplingParams::decode(
                                    temp,
                                    if p.len() >= 24 { &p[24..] } else { &[] },
                                );
                                match eng.reset_active_slot(
                                    bar0,
                                    bar1.as_ref(),
                                    arg0,
                                    sampling,
                                    seed,
                                    req_loop_depth,
                                ) {
                                    Ok(()) => push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &[])),
                                    Err(err) => {
                                        kprintln!("[q4]   SlotReset slot={} failed: {:?}", arg0, err);
                                        send_error(shm, msg.seq, 21);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_SLOT_CACHE_RESTORE => {
                                let cache_slot = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let temp = if p.len() >= 16 {
                                    f32::from_le_bytes(p[12..16].try_into().unwrap())
                                } else {
                                    0.0
                                };
                                let seed = if p.len() >= 24 {
                                    u64::from_le_bytes(p[16..24].try_into().unwrap())
                                } else {
                                    1
                                };
                                let req_loop_depth = if p.len() >= 28 {
                                    u32::from_le_bytes(p[24..28].try_into().unwrap())
                                } else {
                                    0
                                };
                                let sampling = inference::ipc::SamplingParams::decode(
                                    temp,
                                    if p.len() >= 28 { &p[28..] } else { &[] },
                                );
                                match eng.restore_prefix_to_slot(
                                    bar0,
                                    bar1.as_ref(),
                                    arg0,
                                    cache_slot,
                                    sampling,
                                    seed,
                                    req_loop_depth,
                                ) {
                                    Ok((restored_pos, dma_ns)) => {
                                        let mut out = [0u8; 12];
                                        out[0..4].copy_from_slice(&restored_pos.to_le_bytes());
                                        out[4..12].copy_from_slice(&dma_ns.to_le_bytes());
                                        push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                    }
                                    Err(err) => {
                                        kprintln!("[q4]   SlotCacheRestore active={} cache={} failed: {:?}", arg0, cache_slot, err);
                                        send_error(shm, msg.seq, 22);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_MB_STEP => {
                                let b = arg0 as usize;
                                let use_t1 = p.len() >= 12
                                    && u32::from_le_bytes(p[8..12].try_into().unwrap()) == 1;
                                if b >= 1
                                    && b <= inference::ipc::MAX_BATCH_SLOTS
                                    && p.len() >= 12 + b * 4
                                    && let Some(bulk) =
                                        shm_bulk_slice(shm, b.saturating_mul(eng.pair_bytes()))
                                {
                                    let mut slots = [0u32; inference::ipc::MAX_BATCH_SLOTS];
                                    for bi in 0..b {
                                        slots[bi] = u32::from_le_bytes(
                                            p[12 + bi * 4..16 + bi * 4].try_into().unwrap(),
                                        );
                                    }
                                    match eng.step_multi_batch(
                                        bar0,
                                        bar1.as_ref(),
                                        bulk,
                                        &slots[..b],
                                        use_t1,
                                    ) {
                                        Ok((toks, gpu_ns)) => {
                                            let mut out = [0u8; inference::ipc::MAX_BATCH_SLOTS * 4 + 8];
                                            for bi in 0..inference::ipc::MAX_BATCH_SLOTS {
                                                out[bi * 4..bi * 4 + 4]
                                                    .copy_from_slice(&toks[bi].to_le_bytes());
                                            }
                                            let g_off = inference::ipc::MAX_BATCH_SLOTS * 4;
                                            out[g_off..g_off + 8].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::OutputToken, msg.seq, &out),
                                            );
                                        }
                                        Err(err) => {
                                            let (gg, gp, pb, qm) = eng.runtime().debug_gr_state(bar0);
                                            kprintln!(
                                                "[q4]   MbStep b={} failed: {:?} (GP_GET={} GP_PUT={} pb={}B qmds={})",
                                                b, err, gg, gp, pb, qm
                                            );
                                            let mut lsink = chaos::serial::LogWriter;
                                            session.log_rm.drain_to(&mut lsink);
                                            session.log_intr.drain_to(&mut lsink);
                                            send_error(shm, msg.seq, 23);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 24);
                                }
                            }
                            inference::ipc::STEP_MODE_SLOT_PREFILL => {
                                let tok_count = arg0;
                                let slot_id = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let want_sample = p.len() >= 16
                                    && u32::from_le_bytes(p[12..16].try_into().unwrap()) != 0;
                                let byte_len =
                                    (tok_count as usize).saturating_mul(eng.pair_bytes());
                                if let Some(bulk) = shm_bulk_slice(shm, byte_len) {
                                    match eng.step_slot_prefill(
                                        bar0,
                                        bar1.as_ref(),
                                        slot_id,
                                        bulk,
                                        tok_count,
                                        want_sample,
                                    ) {
                                        Ok((tok_id, gpu_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&tok_id.to_le_bytes());
                                            out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(shm, Message::new(MsgType::OutputToken, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            kprintln!("[q4]   SlotPrefill slot={} n={} failed: {:?}", slot_id, tok_count, err);
                                            send_error(shm, msg.seq, 25);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 26);
                                }
                            }
                            inference::ipc::STEP_MODE_MB_DF_DRAFT => {
                                let l_cnt = arg0 as usize;
                                let emb_total = l_cnt.checked_mul(eng.embed_bytes());
                                let anc_bytes = inference::ipc::MAX_BATCH_SLOTS * 4;
                                if l_cnt >= 1
                                    && l_cnt <= inference::ipc::MAX_BATCH_SLOTS
                                    && p.len() >= 20
                                    && let Some(emb_len) = emb_total
                                    && let Some(in_len) = emb_len.checked_add(anc_bytes)
                                {
                                    let k_blk = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let packed_slots = u64::from_le_bytes(p[12..20].try_into().unwrap());
                                    let mut slots = [0u32; inference::ipc::MAX_BATCH_SLOTS];
                                    for li in 0..l_cnt {
                                        slots[li] = ((packed_slots >> (li * 8)) & 0xFF) as u32;
                                    }
                                    let step_res = if let Some(bulk) = shm_bulk_slice(shm, in_len) {
                                        let mut anchors = [0u32; inference::ipc::MAX_BATCH_SLOTS];
                                        for li in 0..l_cnt {
                                            let ao = emb_len + li * 4;
                                            anchors[li] = u32::from_le_bytes(
                                                bulk[ao..ao + 4].try_into().unwrap(),
                                            );
                                        }
                                        Some(eng.step_mb_df_draft(
                                            bar0,
                                            bar1.as_ref(),
                                            &slots[..l_cnt],
                                            &anchors[..l_cnt],
                                            &bulk[..emb_len],
                                            k_blk,
                                        ))
                                    } else {
                                        None
                                    };
                                    match step_res {
                                        Some(Ok((draft_ids, gpu_ns))) => {
                                            let obulk_len = inference::ipc::MAX_BATCH_SLOTS * 7 * 4;
                                            if let Some(obulk) = shm_bulk_slice_mut(shm, obulk_len) {
                                                for li in 0..inference::ipc::MAX_BATCH_SLOTS {
                                                    for d in 0..7 {
                                                        let o = (li * 7 + d) * 4;
                                                        obulk[o..o + 4].copy_from_slice(&draft_ids[li][d].to_le_bytes());
                                                    }
                                                }
                                                push_reply(
                                                    shm,
                                                    Message::new(MsgType::OutputToken, msg.seq, &gpu_ns.to_le_bytes()),
                                                );
                                            } else {
                                                send_error(shm, msg.seq, 27);
                                            }
                                        }
                                        Some(Err(err)) => {
                                            kprintln!("[q4]   MbDfDraft l={} k={} failed: {:?}", l_cnt, k_blk, err);
                                            send_error(shm, msg.seq, 28);
                                        }
                                        None => {
                                            send_error(shm, msg.seq, 29);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 29);
                                }
                            }
                            inference::ipc::STEP_MODE_MB_DF_VERIFY => {
                                let l_cnt = arg0 as usize;
                                if l_cnt >= 1
                                    && l_cnt <= inference::ipc::MAX_BATCH_SLOTS
                                    && p.len() >= 24
                                {
                                    let k_blk = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let packed_slots = u64::from_le_bytes(p[12..20].try_into().unwrap());
                                    let use_t1 = u32::from_le_bytes(p[20..24].try_into().unwrap()) == 1;
                                    let mut slots = [0u32; inference::ipc::MAX_BATCH_SLOTS];
                                    for li in 0..l_cnt {
                                        slots[li] = ((packed_slots >> (li * 8)) & 0xFF) as u32;
                                    }
                                    let dids_len = inference::ipc::MAX_BATCH_SLOTS * 7 * 4;
                                    let checked_lens = if (2..=8).contains(&k_blk) {
                                        l_cnt
                                            .checked_mul(k_blk as usize)
                                            .and_then(|t| t.checked_mul(eng.pair_bytes()))
                                            .and_then(|pl| pl.checked_add(dids_len).map(|tot| (pl, tot)))
                                    } else {
                                        None
                                    };
                                    let step_res = if let Some((pairs_len, tot_len)) = checked_lens
                                        && let Some(bulk) = shm_bulk_slice(shm, tot_len)
                                    {
                                        let mut draft_ids = [[0u32; 7]; inference::ipc::MAX_BATCH_SLOTS];
                                        for li in 0..inference::ipc::MAX_BATCH_SLOTS {
                                            for d in 0..7 {
                                                let o = pairs_len + (li * 7 + d) * 4;
                                                draft_ids[li][d] = u32::from_le_bytes(bulk[o..o + 4].try_into().unwrap());
                                            }
                                        }
                                        Some(eng.step_mb_df_verify(
                                            bar0,
                                            bar1.as_ref(),
                                            &slots[..l_cnt],
                                            &bulk[..pairs_len],
                                            &draft_ids,
                                            k_blk,
                                            use_t1,
                                        ))
                                    } else {
                                        None
                                    };
                                    match step_res {
                                        Some(Ok((acc_lens, out_toks, hidraft_sels, gpu_ns))) => {
                                            let toks_len = inference::ipc::MAX_BATCH_SLOTS * 8 * 4;
                                            let hd_len = inference::ipc::MAX_BATCH_SLOTS * 26 * 4;
                                            let obulk_len = toks_len + hd_len;
                                            if let Some(obulk) = shm_bulk_slice_mut(shm, obulk_len) {
                                                for li in 0..inference::ipc::MAX_BATCH_SLOTS {
                                                    for t in 0..8 {
                                                        let o = (li * 8 + t) * 4;
                                                        obulk[o..o + 4].copy_from_slice(&out_toks[li][t].to_le_bytes());
                                                    }
                                                    for i in 0..26 {
                                                        let o = toks_len + (li * 26 + i) * 4;
                                                        obulk[o..o + 4].copy_from_slice(&hidraft_sels[li][i].to_le_bytes());
                                                    }
                                                }
                                                let mut out = [0u8; inference::ipc::MAX_BATCH_SLOTS * 4 + 8];
                                                for li in 0..inference::ipc::MAX_BATCH_SLOTS {
                                                    out[li * 4..li * 4 + 4].copy_from_slice(&acc_lens[li].to_le_bytes());
                                                }
                                                let g_off = inference::ipc::MAX_BATCH_SLOTS * 4;
                                                out[g_off..g_off + 8].copy_from_slice(&gpu_ns.to_le_bytes());
                                                push_reply(shm, Message::new(MsgType::OutputToken, msg.seq, &out));
                                            } else {
                                                send_error(shm, msg.seq, 30);
                                            }
                                        }
                                        Some(Err(err)) => {
                                            let (gg, gp, pb, qm) = eng.runtime().debug_gr_state(bar0);
                                            kprintln!(
                                                "[q4]   MbDfVerify l={} k={} failed: {:?} (GP_GET={} GP_PUT={} pb={}B qmds={})",
                                                l_cnt, k_blk, err, gg, gp, pb, qm
                                            );
                                            send_error(shm, msg.seq, 31);
                                        }
                                        None => {
                                            send_error(shm, msg.seq, 32);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 33);
                                }
                            }
                            inference::ipc::STEP_MODE_PF_STAGE => {
                                let tok_count = arg0;
                                let tok_off = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let byte_len =
                                    (tok_count as usize).saturating_mul(eng.pair_bytes());
                                if let Some(bulk) = shm_bulk_slice(shm, byte_len) {
                                    match eng.stage_pf_pairs(
                                        bar0,
                                        bar1.as_ref(),
                                        tok_off,
                                        tok_count,
                                        bulk,
                                    ) {
                                        Ok(()) => {
                                            push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &[]));
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   PfStage off={} n={} failed: {:?}",
                                                tok_off, tok_count, err
                                            );
                                            send_error(shm, msg.seq, 34);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 35);
                                }
                            }
                            inference::ipc::STEP_MODE_PF_EXEC => {
                                let tok_count = arg0;
                                let skip_df = p.len() >= 12
                                    && (u32::from_le_bytes(p[8..12].try_into().unwrap()) & 1) != 0;
                                let slot_id = if p.len() >= 16 {
                                    u32::from_le_bytes(p[12..16].try_into().unwrap())
                                } else {
                                    0
                                };
                                match eng.exec_pf_large(bar0, bar1.as_ref(), tok_count, skip_df, slot_id) {
                                    Ok(gpu_ns) => {
                                        push_reply(
                                            shm,
                                            Message::new(MsgType::ModelAck, msg.seq, &gpu_ns.to_le_bytes()),
                                        );
                                    }
                                    Err(err) => {
                                        let (gg, gp, pb, qm) = eng.runtime().debug_gr_state(bar0);
                                        kprintln!(
                                            "[q4]   PfExec n={} failed: {:?} (GP_GET={} GP_PUT={} pb={}B qmds={})",
                                            tok_count, err, gg, gp, pb, qm
                                        );
                                        let mut lsink = chaos::serial::LogWriter;
                                        session.log_rm.drain_to(&mut lsink);
                                        session.log_intr.drain_to(&mut lsink);
                                        send_error(shm, msg.seq, 36);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_SET_MROPE => {
                                let count = arg0 as usize;
                                let rope_delta = if p.len() >= 12 {
                                    i32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let slot_id = if p.len() >= 16 {
                                    u32::from_le_bytes(p[12..16].try_into().unwrap())
                                } else {
                                    0
                                };
                                let byte_len = count.saturating_mul(12);
                                let slice_opt = if byte_len == 0 {
                                    Some(&[][..])
                                } else {
                                    shm_bulk_slice(shm, byte_len)
                                };
                                if let Some(bulk) = slice_opt {
                                    match eng.set_mrope(
                                        bar0,
                                        bar1.as_ref(),
                                        slot_id,
                                        rope_delta,
                                        bulk,
                                    ) {
                                        Ok(()) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &[]),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   SetMrope slot={} n={} delta={} failed: {:?}",
                                                slot_id, count, rope_delta, err
                                            );
                                            send_error(shm, msg.seq, 37);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 38);
                                }
                            }
                            inference::ipc::STEP_MODE_VIS_UPLOAD => {
                                let len = arg0 as usize;
                                let vram_off = if p.len() >= 16 {
                                    u64::from_le_bytes(p[8..16].try_into().unwrap())
                                } else {
                                    0
                                };
                                if let Some(bulk) = shm_bulk_slice(shm, len) {
                                    match eng.upload_vis_weight_chunk(
                                        bar0,
                                        bar1.as_ref(),
                                        vram_off,
                                        bulk,
                                    ) {
                                        Ok(()) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &[]),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   VisUpload@{:#x} failed: {:?}",
                                                vram_off, err
                                            );
                                            send_error(shm, msg.seq, 39);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 40);
                                }
                            }
                            inference::ipc::STEP_MODE_EMBED_UPLOAD => {
                                let len = arg0 as usize;
                                let vram_off = if p.len() >= 16 {
                                    u64::from_le_bytes(p[8..16].try_into().unwrap())
                                } else {
                                    0
                                };
                                if let Some(bulk) = shm_bulk_slice(shm, len) {
                                    match eng.upload_embed_chunk(
                                        bar0,
                                        bar1.as_ref(),
                                        vram_off,
                                        bulk,
                                    ) {
                                        Ok(()) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &[]),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[nc]   EmbedUpload@{:#x} failed: {:?}",
                                                vram_off, err
                                            );
                                            send_error(shm, msg.seq, 51);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 52);
                                }
                            }
                            inference::ipc::STEP_MODE_NC_SPEC4 => {
                                let has_depth = p.len() >= 12;
                                let depth = if has_depth {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    4
                                };
                                match eng.step_nc_spec(bar0, bar1.as_ref(), arg0, depth) {
                                    Ok((accept, toks, gpu_ns)) => {
                                        if has_depth {
                                            let mut out = [0u8; 44];
                                            out[0..4].copy_from_slice(&accept.to_le_bytes());
                                            for i in 0..8 {
                                                out[4 + i * 4..8 + i * 4]
                                                    .copy_from_slice(&toks[i].to_le_bytes());
                                            }
                                            out[36..44].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::OutputToken, msg.seq, &out),
                                            );
                                        } else {
                                            let mut out = [0u8; 28];
                                            out[0..4].copy_from_slice(&accept.to_le_bytes());
                                            for i in 0..4 {
                                                out[4 + i * 4..8 + i * 4]
                                                    .copy_from_slice(&toks[i].to_le_bytes());
                                            }
                                            out[20..28].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::OutputToken, msg.seq, &out),
                                            );
                                        }
                                    }
                                    Err(err) => {
                                        kprintln!("[nc]   NcSpec({}) failed: {:?}", depth, err);
                                        send_error(shm, msg.seq, 53);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_GL_DF16 => {
                                let suffix_len = if p.len() >= 12 {
                                    (u32::from_le_bytes(p[8..12].try_into().unwrap()) as usize)
                                        .min(24)
                                } else {
                                    0
                                };
                                let slot_id = if p.len() >= 16 {
                                    u32::from_le_bytes(p[12..16].try_into().unwrap())
                                } else {
                                    0
                                };
                                let mut suffix_buf = [0u32; 24];
                                if suffix_len > 0
                                    && let Some(in_bulk) = shm_bulk_slice(shm, suffix_len * 4)
                                {
                                    for i in 0..suffix_len {
                                        suffix_buf[i] = u32::from_le_bytes(
                                            in_bulk[i * 4..i * 4 + 4].try_into().unwrap(),
                                        );
                                    }
                                }
                                match eng.step_gl_df16_slot(
                                    bar0,
                                    bar1.as_ref(),
                                    slot_id,
                                    arg0,
                                    &suffix_buf[..suffix_len],
                                ) {
                                    Ok((accept, toks, gpu_ns)) => {
                                        if let Some(out_bulk) = shm_bulk_slice_mut(shm, 128) {
                                            for i in 0..32 {
                                                out_bulk[i * 4..i * 4 + 4]
                                                    .copy_from_slice(&toks[i].to_le_bytes());
                                            }
                                        }
                                        let mut out = [0u8; 12];
                                        out[0..4].copy_from_slice(&accept.to_le_bytes());
                                        out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                        push_reply(
                                            shm,
                                            Message::new(MsgType::OutputToken, msg.seq, &out),
                                        );
                                    }
                                    Err(err) => {
                                        kprintln!("[gl]   GlDf16 failed: {:?}", err);
                                        send_error(shm, msg.seq, 55);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_NC_DF16 => {
                                let verify_b = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    16
                                };
                                match eng.step_nc_df16(bar0, bar1.as_ref(), arg0, verify_b) {
                                    Ok((accept, toks, gpu_ns)) => {
                                        if let Some(out_bulk) = shm_bulk_slice_mut(shm, 64) {
                                            for i in 0..16 {
                                                out_bulk[i * 4..i * 4 + 4]
                                                    .copy_from_slice(&toks[i].to_le_bytes());
                                            }
                                        }
                                        let mut out = [0u8; 12];
                                        out[0..4].copy_from_slice(&accept.to_le_bytes());
                                        out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                        push_reply(
                                            shm,
                                            Message::new(MsgType::OutputToken, msg.seq, &out),
                                        );
                                    }
                                    Err(err) => {
                                        kprintln!("[nc]   NcDf16 failed: {:?}", err);
                                        send_error(shm, msg.seq, 56);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_GL_MB_DF16 => {
                                let l_cnt = (arg0 as usize).min(4);
                                if l_cnt >= 1 && p.len() >= 12 + l_cnt * 4 {
                                    let packed = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let mut lane_slots = [0u32; 4];
                                    let mut anchors = [0u32; 4];
                                    for li in 0..l_cnt {
                                        lane_slots[li] = (packed >> (li * 8)) & 0xFF;
                                        let off = 12 + li * 4;
                                        anchors[li] = u32::from_le_bytes(p[off..off + 4].try_into().unwrap());
                                    }
                                    let suffix_bytes = if p.len() >= 16 + l_cnt * 4 {
                                        let off = 12 + l_cnt * 4;
                                        u32::from_le_bytes(p[off..off + 4].try_into().unwrap()) as usize
                                    } else {
                                        0
                                    };
                                    let mut suf_buf = [0u8; 256];
                                    let suf_opt = if suffix_bytes == 256 {
                                        shm_bulk_slice(shm, 256).map(|b| {
                                            suf_buf.copy_from_slice(b);
                                            &suf_buf
                                        })
                                    } else {
                                        None
                                    };
                                    match eng.step_gl_mb_df16(
                                        bar0,
                                        bar1.as_ref(),
                                        &lane_slots[..l_cnt],
                                        &anchors[..l_cnt],
                                        suf_opt,
                                    ) {
                                        Ok((accepts, toks, gpu_ns)) => {
                                            if let Some(bulk) = shm_bulk_slice_mut(shm, 256) {
                                                for i in 0..64 {
                                                    bulk[i * 4..i * 4 + 4]
                                                        .copy_from_slice(&toks[i].to_le_bytes());
                                                }
                                                let mut out = [0u8; 12];
                                                out[0..4].copy_from_slice(&accepts);
                                                out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                                push_reply(
                                                    shm,
                                                    Message::new(MsgType::OutputToken, msg.seq, &out),
                                                );
                                            } else {
                                                send_error(shm, msg.seq, 57);
                                            }
                                        }
                                        Err(err) => {
                                            kprintln!("[gl]   GlMbDf16({}) failed: {:?}", l_cnt, err);
                                            send_error(shm, msg.seq, 58);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 59);
                                }
                            }
                            inference::ipc::STEP_MODE_GL_PMI_UPLOAD => {
                                // payload: [0..4] slot_id (arg0), [4..8] mode, [8..12] byte_len (0 = zero table, 32768 = bulk)
                                let byte_len = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap()) as usize
                                } else {
                                    0
                                };
                                let res = if byte_len == 0 {
                                    eng.upload_gl_pmi_table(bar0, bar1.as_ref(), arg0, &[])
                                } else if byte_len == inference::glimmer::DF_PMI_SLOT_BYTES {
                                    if let Some(bulk) = shm_bulk_slice(shm, byte_len) {
                                        eng.upload_gl_pmi_table(bar0, bar1.as_ref(), arg0, bulk)
                                    } else {
                                        Err(chaos::ga102::rm_client::ExecError::MissingStaticInfo)
                                    }
                                } else {
                                    Err(chaos::ga102::rm_client::ExecError::MissingStaticInfo)
                                };
                                match res {
                                    Ok(()) => push_reply(
                                        shm,
                                        Message::new(MsgType::OutputToken, msg.seq, &arg0.to_le_bytes()),
                                    ),
                                    Err(_) => send_error(shm, msg.seq, 65),
                                }
                            }
                            inference::ipc::STEP_MODE_NC_MB_SPEC4 => {
                                let l_cnt = (arg0 as usize).min(4);
                                if l_cnt >= 2 && p.len() >= 12 + l_cnt * 4 {
                                    let packed = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let mut lane_slots = [0u32; 4];
                                    let mut anchors = [0u32; 4];
                                    for li in 0..l_cnt {
                                        lane_slots[li] = (packed >> (li * 8)) & 0xFF;
                                        let off = 12 + li * 4;
                                        anchors[li] = u32::from_le_bytes(p[off..off + 4].try_into().unwrap());
                                    }
                                    match eng.step_nc_mb_spec4(
                                        bar0,
                                        bar1.as_ref(),
                                        &lane_slots[..l_cnt],
                                        &anchors[..l_cnt],
                                    ) {
                                        Ok((accepts, toks, gpu_ns)) => {
                                            if let Some(bulk) = shm_bulk_slice_mut(shm, 64) {
                                                for i in 0..16 {
                                                    bulk[i * 4..i * 4 + 4]
                                                        .copy_from_slice(&toks[i].to_le_bytes());
                                                }
                                                let mut out = [0u8; 12];
                                                out[0..4].copy_from_slice(&accepts);
                                                out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                                push_reply(
                                                    shm,
                                                    Message::new(MsgType::OutputToken, msg.seq, &out),
                                                );
                                            } else {
                                                send_error(shm, msg.seq, 54);
                                            }
                                        }
                                        Err(_) => {
                                            send_error(shm, msg.seq, 55);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 56);
                                }
                            }
                            inference::ipc::STEP_MODE_VIS_STAGE => {
                                let len = arg0 as usize;
                                let byte_off = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                if let Some(bulk) = shm_bulk_slice(shm, len) {
                                    match eng.stage_vis_patches(
                                        bar0,
                                        bar1.as_ref(),
                                        byte_off,
                                        bulk,
                                    ) {
                                        Ok(()) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &[]),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   VisStage@{:#x} failed: {:?}",
                                                byte_off, err
                                            );
                                            send_error(shm, msg.seq, 41);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 42);
                                }
                            }
                            inference::ipc::STEP_MODE_VIS_EXEC => {
                                let grid_h = arg0;
                                let grid_w = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let n_merged = (grid_h.saturating_mul(grid_w)) / 4;
                                let out_bytes =
                                    (n_merged as usize).saturating_mul(eng.vis_out_hidden() * 2);
                                if let Some(obulk) = shm_bulk_slice_mut(shm, out_bytes) {
                                    match eng.exec_vis_encode(
                                        bar0,
                                        bar1.as_ref(),
                                        grid_h,
                                        grid_w,
                                        obulk,
                                    ) {
                                        Ok((nm, gpu_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&nm.to_le_bytes());
                                            out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &out),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   VisExec {}x{} failed: {:?}",
                                                grid_h, grid_w, err
                                            );
                                            send_error(shm, msg.seq, 43);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 44);
                                }
                            }
                            inference::ipc::STEP_MODE_PREFILL
                            | inference::ipc::STEP_MODE_SAMPLE => {
                                let tok_count = arg0;
                                let want_sample = mode == inference::ipc::STEP_MODE_SAMPLE;
                                let byte_len =
                                    (tok_count as usize).saturating_mul(eng.pair_bytes());
                                if let Some(bulk) = shm_bulk_slice(shm, byte_len) {
                                    match eng.step_tokens(bar0, bar1.as_ref(), bulk, tok_count, want_sample) {
                                        Ok((tok_id, gpu_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&tok_id.to_le_bytes());
                                            out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                            let kind = if want_sample {
                                                MsgType::OutputToken
                                            } else {
                                                MsgType::ModelAck
                                            };
                                            push_reply(shm, Message::new(kind, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            let (gg, gp, pb, qm) = eng.runtime().debug_gr_state(bar0);
                                            kprintln!(
                                                "[q4]   TokenStep failed: {:?} (GP_GET={} GP_PUT={} pb={}B qmds={})",
                                                err, gg, gp, pb, qm
                                            );
                                            let mut lsink = chaos::serial::LogWriter;
                                            session.log_rm.drain_to(&mut lsink);
                                            session.log_intr.drain_to(&mut lsink);
                                            send_error(shm, msg.seq, 10);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 11);
                                }
                            }
                            _ => {
                                kprintln!("[q4]   unknown TokenStep mode={}", mode);
                                send_error(shm, msg.seq, 45);
                            }
                        }
                    } else {
                        send_error(shm, msg.seq, 12);
                    }
                }
                MsgType::Shutdown => {
                    kprintln!("[ipc]  rx Shutdown seq={} -> halting guest", msg.seq);
                    if let Some((ref mut session, ref bar0, _)) = active_gsp {
                        if let Some(eng) = active_engine.take() {
                            kprintln!("[rt]   freeing AmpereRuntime channels...");
                            eng.shutdown(bar0, session);
                        }
                        if let Some((ecam, pci_addr, booter_unload)) = teardown_ctx {
                            kprintln!("[gsp]  unloading GSP-RM + FWSEC-SB + SEC2 booter_unload (WPR2 clean teardown)...");
                            if let Ok(mut rom_buf) =
                                dma.alloc_zeroed(VBIOS_MAX_BYTES, chaos::dma::PAGE_SIZE)
                            {
                                vbios_sec2::read_vbios_prom(&ecam, pci_addr, bar0, rom_buf.as_mut_slice());
                                let _ = session.unload_driver_clean(
                                    bar0,
                                    dma,
                                    rom_buf.as_slice(),
                                    booter_unload,
                                    5_000_000,
                                );
                            } else {
                                let _ = session.unload_driver(bar0, 5_000_000);
                            }
                        } else {
                            kprintln!("[gsp]  unloading GSP-RM driver...");
                            let _ = session.unload_driver(bar0, 5_000_000);
                        }
                    }
                    let reply = Message::new(MsgType::Pong, msg.seq, b"bye");
                    let _ = shm.g2h.try_push(reply);
                    shm.set_guest_state(GuestState::Offline);
                    chaos::halt();
                }
                other => {
                    kprintln!("[ipc]  rx unhandled msg {:?} seq={}", other, msg.seq);
                }
            }
        } else {
            // Avoid interrupting active draft<->verify cycles with synchronous GSP-RM telemetry RPCs:
            // poll every 2 s when idle (`idle_spins >= 50_000`), or fallback every 10 s under continuous load.
            let elapsed_ns = chaos::time::now_ns().saturating_sub(last_telem_ns);
            if (idle_spins >= 50_000 && elapsed_ns >= TELEM_INTERVAL_NS)
                || elapsed_ns >= 10_000_000_000
            {
                refresh_gpu_telemetry(shm, &mut active_gsp, active_engine.as_ref(), false);
                last_telem_ns = chaos::time::now_ns();
            }
            if idle_spins < 2_000_000 {
                idle_spins += 1;
                core::hint::spin_loop();
            } else {
                // Sleep in Ring-0 HLT via LAPIC one-shot timer (10 ms) for sub-1% idle host CPU.
                let _ = chaos::idle_us(10_000);
            }
        }
    }
}

chaos::entry!(AmpereModule);
