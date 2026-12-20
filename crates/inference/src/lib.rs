#![no_std]

//! `no_std` binary format definitions (`CHGL4NV4`) and Ampere `GA102` VRAM budget
//! calculator for Meta Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (`block_size=16`).
//!
//! Reuses the exact `CHGL4NV4` v1 NVFP4 weight image produced by
//! `chaOS-sn-mc-blackwell/tools/pack_glimmer_nvfp4.py`, paired with `sm_86`
//! W4A16 `HMMA.16816` kernels and BF16 DFlash-2 KV rings.

pub mod bundle;
pub mod glimmer;
pub mod ipc;
pub mod nemochonk;
pub mod qwen4;

pub const MODEL_MAGIC: [u8; 8] = *b"CHGL4NV4";
pub const MODEL_VERSION: u32 = 1;

pub const HIDDEN_SIZE: usize = 6_656;
pub const INTERMEDIATE_SIZE: usize = 19_968;
pub const VOCAB_SIZE: usize = 202_048;
pub const NUM_LAYERS: usize = 52;
pub const NUM_SWA_LAYERS: usize = 39;
pub const NUM_GLOBAL_LAYERS: usize = 13;
pub const Q_HEADS: usize = 32;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const SWA_WINDOW: usize = 2_048;

pub const DF_NUM_LAYERS: usize = 5;
pub const DF_BLOCK_SIZE: usize = 16;
pub const DF_KV_HEADS: usize = 8;
pub const DF_KV_DIM: usize = DF_KV_HEADS * HEAD_DIM;
pub const DF_SWA_WINDOW: usize = 2_048;

/// Per-token BF16 KV row bytes for one target layer (`K[256] + V[256]` BF16 = `1,024 B`).
pub const KV_ROW_BYTES: u64 = (2 * KV_HEADS * HEAD_DIM * 2) as u64;
/// Per-slot SWA-2048 KV bytes across all 39 SWA layers (`78.0 MiB`).
pub const SWA_SLOT_KV_BYTES: u64 = (NUM_SWA_LAYERS as u64) * (SWA_WINDOW as u64) * KV_ROW_BYTES;
/// Per-token global KV bytes across all 13 global layers (`13.0 KiB/tok`).
pub const GLOBAL_TOK_KV_BYTES: u64 = (NUM_GLOBAL_LAYERS as u64) * KV_ROW_BYTES;
/// Per-slot DFlash-2 BF16 KV ring bytes across all 5 layers (`40.0 MiB`, avoids `sm_86` FP8 pack).
pub const DF_RING_SLOT_BF16_BYTES: u64 =
    (DF_NUM_LAYERS as u64) * (DF_SWA_WINDOW as u64) * (2 * DF_KV_DIM as u64 * 2);

/// Default max context on a 24 GiB RTX 3090 (`GA102`).
pub const DEFAULT_GL_MAX_SEQ_24G: u32 = 131_072;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga102VramBudget {
    pub weights_bytes: u64,
    pub vit_bytes: u64,
    pub q2_head_bytes: u64,
    pub scratch_bytes: u64,
    pub kv_bytes: u64,
    pub gsp_overhead_bytes: u64,
}

impl Ga102VramBudget {
    /// Compute the static + KV VRAM footprint for `slots` active/prefix slots at `max_seq`.
    pub const fn estimate_muse_glimmer(
        slots: u32,
        max_seq: u32,
        with_vit: bool,
        with_q2_head: bool,
    ) -> Self {
        let weights_bytes = 17_544_940_000; // 16.34 GiB text + DFlash-2 NVFP4
        let vit_bytes = if with_vit { 1_739_461_754 } else { 0 }; // 1.62 GiB 50L ViT
        let q2_head_bytes = if with_q2_head { 420_478_976 } else { 0 }; // 401 MiB Basalt Q2
        let scratch_bytes = 384 * 1024 * 1024;
        let per_slot_kv =
            SWA_SLOT_KV_BYTES + (max_seq as u64) * GLOBAL_TOK_KV_BYTES + DF_RING_SLOT_BF16_BYTES;
        let kv_bytes = (slots as u64) * per_slot_kv;
        let gsp_overhead_bytes = 800 * 1024 * 1024;
        Self {
            weights_bytes,
            vit_bytes,
            q2_head_bytes,
            scratch_bytes,
            kv_bytes,
            gsp_overhead_bytes,
        }
    }

    pub const fn total_bytes(&self) -> u64 {
        self.weights_bytes
            + self.vit_bytes
            + self.q2_head_bytes
            + self.scratch_bytes
            + self.kv_bytes
            + self.gsp_overhead_bytes
    }

    pub const fn fits_in(&self, vram_bytes: u64) -> bool {
        self.total_bytes() <= vram_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muse_glimmer_128k_fits_rtx_3090_24g() {
        let vram_24g = 24u64 * 1024 * 1024 * 1024;
        let full_1slot = Ga102VramBudget::estimate_muse_glimmer(1, DEFAULT_GL_MAX_SEQ_24G, true, true);
        assert!(full_1slot.fits_in(vram_24g));

        let text_2slot =
            Ga102VramBudget::estimate_muse_glimmer(2, DEFAULT_GL_MAX_SEQ_24G, false, true);
        assert!(text_2slot.fits_in(vram_24g));
    }

    #[test]
    fn full_52l_model_does_not_fit_rtx_3080_10g() {
        let vram_10g = 10u64 * 1024 * 1024 * 1024;
        let b = Ga102VramBudget::estimate_muse_glimmer(1, 4096, false, false);
        assert!(!b.fits_in(vram_10g));
    }
}
