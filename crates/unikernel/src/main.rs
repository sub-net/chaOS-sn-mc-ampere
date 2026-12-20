#![no_std]
#![no_main]

//! Bare-metal `chaOS` Ring-0 bring-up unikernel for NVIDIA Ampere (`GA102`).
//!
//! Stage 0 probe path: enumerates PCIe ECAM for an NVIDIA GPU, verifies
//! `GA102` silicon (`NV_PMC_BOOT_0` / `NV_PMC_BOOT_42`), reads usable GDDR6X
//! capacity (`NV_USABLE_FB_SIZE_IN_MB`), and probes SM Speed-Select FP32-acc
//! Tensor Core rate without mutating PLM-locked fuses.

use chaos::ga102::{gpu, speed_select};
use chaos::pci::MmioRegion;
use chaos::{BootContext, Module, kprintln};

struct AmpereModule;

impl Module for AmpereModule {
    const NAME: &'static str = "chaOS-sn-mc-ampere";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    fn run(ctx: &mut BootContext) -> ! {
        kprintln!(
            "[ampere] {} v{} ({})",
            Self::NAME,
            Self::VERSION,
            chaos::features::Summary
        );

        let Some(ecam) = ctx.ecam else {
            kprintln!("[ampere] PCIe ECAM unavailable; halting.");
            chaos::halt();
        };

        let mut found = 0usize;
        ecam.for_each_device(|dev| {
            if !dev.is_nvidia_gpu() {
                return;
            }
            found += 1;
            match unsafe { gpu::probe_nvidia_gpu(&ecam, dev) } {
                Ok(probed) => {
                    let bar0 = unsafe {
                        MmioRegion::new(probed.bar0.addr as usize, probed.bar0.size as usize)
                    };
                    let vram_bytes = gpu::read_usable_vram_bytes(&bar0).unwrap_or(0);
                    let vram_mib = vram_bytes >> 20;
                    let budget = inference::Ga102VramBudget::estimate_muse_glimmer(
                        1,
                        inference::DEFAULT_GL_MAX_SEQ_24G,
                        true,
                        true,
                    );
                    let ss = speed_select::probe(&bar0);
                    kprintln!(
                        "[ampere] {:02x}:{:02x}.{} {} dev={:#06x} arch={:#04x} impl={:#04x} rev={:x}{:x} vram={}MiB glimmer52l_fit={} tensor_fp32={:?}",
                        dev.addr.bus,
                        dev.addr.dev,
                        dev.addr.func,
                        gpu::card_name(dev.device_id),
                        dev.device_id,
                        probed.chip.arch,
                        probed.chip.implementation,
                        probed.chip.major_rev,
                        probed.chip.minor_rev,
                        vram_mib,
                        budget.fits_in(vram_bytes),
                        ss
                    );
                    if !probed.chip.is_ga102() {
                        kprintln!("[ampere] warning: non-GA102 NVIDIA GPU detected");
                    }
                }
                Err(e) => {
                    kprintln!(
                        "[ampere] {:02x}:{:02x}.{} probe failed: {:?}",
                        dev.addr.bus,
                        dev.addr.dev,
                        dev.addr.func,
                        e
                    );
                }
            }
        });

        if found == 0 {
            kprintln!("[ampere] no VFIO NVIDIA GPU attached (QEMU smoke mode).");
        }
        chaos::halt();
    }
}

chaos::entry!(AmpereModule);
