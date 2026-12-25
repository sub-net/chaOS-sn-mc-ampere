//! Bare-metal Ring-0 Meta Muse Glimmer 1.5 30B NVFP4 + DFlash-2 (`CHGL4NV4` v1) inference engine
//! on `AmpereRuntime` (`GA102`, `sm_86`).
//!
//! Features:
//! - 52-layer dense transformer: 39 SWA-2048 NeoX-RoPE (`theta=500,000`) + 13 Global NoPE layers.
//! - Native QAD NVFP4 weights (bit-exact raw ModelOpt E2M1 + FP8 E4M3FN block-16 scales):
//!   - Exact W4A16 on `B=1` decode, `B<=16` `Verify16`/`MultiBatch` projections (`w_qkvg`, `w_o`,
//!     `w_gu`, `w_down` via `sm_86` BF16 `HMMA.16816`, `1.94x` faster than emulated W4A4 on GA102),
//!     `embed_tokens`, `lm_head`, and all 5 DFlash-2 drafter layers.
//!   - L2-swizzled prefill (`BM=64, BN=128`) on `B > 16`.
//! - Single-RPC, single-GPU-submit fused DFlash-2 (`block_size=16`, 15 draft tokens/step) with
//!   dynamic 2-tap group-16 convolutions, bidirectional window GQA, full-vocab W4A16 top-16,
//!   bilinear `CandidateSelector`, on-GPU accept check, and chained DFlash-2 KV ring commit.

use core::mem::size_of;

use chaos::dma::DmaAllocator;
use chaos::ga102::rm_client::ExecError;
use chaos::ga102::runtime::{AmpereRuntime, GraphSlice};
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::glimmer::{
    DF_BLOCK_SIZE, DF_CONV_GROUPS, DF_KV_DIM, DF_NUM_DRAFTS, DF_NUM_LAYERS,
    DF_Q_DIM, DF_Q_HEADS, DF_QKV_DIM, DF_RING_SLOT_BYTES, DF_SEL_RANK, DF_SWA_WINDOW, GATE_UP_DIM,
    GL_MAX_ACTIVE_SLOTS, GL_MAX_BATCH, GL_Q2_DATA_BYTES, GL_Q2_SCALE_BYTES, GL_Q2_TILES,
    GLOBAL_KV_ROW_BYTES, GLOBAL_TOK_KV_BYTES, GlKernelId, GlimmerHeader, HEAD_DIM, HIDDEN_SIZE,
    INTERMEDIATE_SIZE, KERNEL_VERSION, KV_HEADS, KV_ROW_BYTES, KernelMeta, LAYER_KIND_GLOBAL,
    LAYER_KIND_SWA, LM_HEAD_GRID, LOGIT_SOFTCAP, MbDvlLayout, NUM_GLOBAL_LAYERS, NUM_KERNELS,
    NUM_LAYERS,
    OUTPUT_MULTIPLIER, PEN_SLOT_STRIDE, PGlBf16ToF32Norm, PGlDfCheckAccept, PGlDfConv2Apply,
    PGlDfConv2PostAddNorm, PGlDfConv2ProjPre, PGlDfHiddenProjBf16, PGlDfInitBlock, PGlDfPairScores,
    PGlDfQkRopeRing, PGlDfSelectWalk, PGlDfTop16Stage1, PGlDfTop16Stage2, PGlDfTreeAccept,
    PGlDfTreeBuild, PGlDfWindowGqa, PGlEmbedLookupNvfp4, PGlGqaDecodeSplitk, PGlGqaPrefill,
    PGlGqaReduceGate, PGlGqaVerSplitk, PGlKvCopy, PGlLmHeadRescoreNvfp4, PGlLmHeadSample1,
    PGlLmHeadSample2, PGlLmHeadScreen1Q2, PGlMbDfAcceptPack, PGlMbGqaDecode, PGlMbLmHeadSample1,
    PGlMbQkNormRopeCache, PGlNvfp4Gemm, PGlNvfp4Matvec, PGlNvfp4W4a16GemmB16, PGlPenUpdate,
    PGlPostNormAddPreNorm, PGlQ2QuantX, PGlQkNormRopeCache, PGlQuantNvfp4, PGlQuantNvfp4ToQ2,
    PGlRmsNorm, PGlSwigluQuantNvfp4, PGlTapCopy, PGlTreeKvCompact, PGlVisBf16Gemm, PGlVisInitMeta,
    PGlVisLayerNormQuant, PGlVisMha, PGlVisMxfp8Gemm, PGlVisPosLnPrePerm, PGlVisPostOps,
    PGlVisQuantMxfp8, PGlVisRope2d, PGlVisW4a16Gemm, POST_NORM_EPS, Q_DIM, Q_HEADS, QK_ATTN_SCALE,
    QKVG_DIM, RMS_NORM_EPS, ROPE_THETA, SWA_SLOT_KV_BYTES, SWA_WINDOW, VOCAB_SIZE, gl_vis,
    pack_gl_rescore_flags, parse_kernel_bundle, scratch, update_df_acc_ema,
};
use inference::ipc::{MAX_BATCH_SLOTS, SamplingParams};

const DEFAULT_GL_MAX_SEQ_32G: u32 = 131_072;
const DEFAULT_GL_MAX_SEQ_96G: u32 = 262_144;
const MAX_GL_MAX_SEQ: u32 = 1_048_576;
const MAX_GL_PREFIX_SLOTS: usize = 16;
const GL_MB_DF16_MAX_LANES: usize = 4;
const GQA_SPLITS_DECODE: u32 = 16;

/// `ln(500_000.0) / 128.0` for NeoX RoPE inv_freq (`exp(-2 * half * rope_inv_step)`).
const ROPE_INV_STEP_500K: f32 = 0.102_519_28;

#[inline]
const fn sm_aligned_matvec_grid(n_out: u32) -> u32 {
    // RTX 3090 (GA102) has 82 SMs x 2 resident CTAs/SM = 164 persistent CTAs:
    // loads x into s_xh2 ONCE per persistent CTA (4.15x fewer L2 reads on w_qkvg/w_o -> +25% faster!).
    let raw = n_out.div_ceil(8);
    if raw <= 82 {
        raw
    } else {
        164
    }
}

#[repr(C, align(8))]
struct GlHeaderBuf([u8; GlimmerHeader::SIZE]);
static mut GL_HEADER_BUF: GlHeaderBuf = GlHeaderBuf([0u8; GlimmerHeader::SIZE]);

#[inline]
fn param_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((v as *const T) as *const u8, size_of::<T>()) }
}

#[derive(Clone, Copy, Default)]
struct GlPrefixSlot {
    swa_va: u64,
    global_va: u64,
    df_ring_va: u64,
    saved_pos: u32,
    valid: bool,
    has_df_ring: bool,
}

#[derive(Clone, Copy)]
struct GlActiveSlot {
    pos: u32,
    inv_temp: f32,
    rng_seed: u64,
    df_synced: bool,
    df_acc_ema: f32,
    sampling: SamplingParams,
}

impl Default for GlActiveSlot {
    fn default() -> Self {
        Self {
            pos: 0,
            inv_temp: 0.0,
            rng_seed: 1,
            df_synced: false,
            df_acc_ema: 8.0,
            sampling: SamplingParams::default(),
        }
    }
}

impl GlActiveSlot {
    #[inline]
    fn encode_samp_cfg(&self, pen_counts_va: u64, sid: usize) -> [u8; 32] {
        let mut b = [0u8; 32];
        b[0..4].copy_from_slice(&self.sampling.top_p.to_le_bytes());
        b[4..8].copy_from_slice(&self.sampling.min_p.to_le_bytes());
        b[8..12].copy_from_slice(&self.sampling.top_k.to_le_bytes());
        b[12..16].copy_from_slice(&self.sampling.presence_penalty.to_le_bytes());
        b[16..20].copy_from_slice(&self.sampling.frequency_penalty.to_le_bytes());
        let pen_va = if pen_counts_va != 0 && self.sampling.has_penalty() {
            pen_counts_va + (sid as u64) * (PEN_SLOT_STRIDE as u64)
        } else {
            0u64
        };
        b[24..32].copy_from_slice(&pen_va.to_le_bytes());
        b
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BodyKind {
    Decode1,
    Verify16,
    Verify16Tree,
    MbVerify16B32,
    MbVerify16,
    HybridPfDec,
    PrefillB128,
    PrefillB256,
    Prefill,
    MultiBatch,
}

pub struct GlimmerEngine {
    pub rt: AmpereRuntime,
    kernels_meta: [KernelMeta; NUM_KERNELS],
    kernel_vas: [u64; NUM_KERNELS],
    header: Option<&'static GlimmerHeader>,
    max_seq_len: u32,
    prefix_max_seq: u32,
    weights_va: u64,
    weights_bytes: u64,
    scratch_va: u64,
    // Active KV slots:
    //   swa_slots_va:    [num_active_slots][39 SWA layers][2048][1024 B]
    //   global_slots_va: [num_active_slots][13 Global layers][max_seq_len][1024 B]
    swa_slots_va: u64,
    global_slots_va: u64,
    global_layer_bytes: u64,
    global_slot_bytes: u64,
    prefix_layer_bytes: u64,
    prefix_slot_bytes: u64,
    // DFlash-2 FP8 E4M3FN context KV ring (slot 0): [5 layers][2048][2112 B] = ~20.6 MiB
    df_ring_va: u64,
    df_ring_layer_bytes: u64,
    df_enabled: bool,
    // Dedicated B=32 Bilinear Lattice Draft Tree scratch KV (1.40 MiB total, single 2 MiB alloc):
    //   swa_tree_kv_va: [39 SWA layers][32][1024 B] = 1,277,952 B
    //   glb_tree_kv_va: [13 Global layers][32][448 B] = 186,368 B
    swa_tree_kv_va: u64,
    glb_tree_kv_va: u64,
    // Basalt 2-bit LM-head proxy (400.8 MiB total: 320.6 MiB packed u2 + 80.2 MiB FP16 scales)
    lm_head_q2_va: u64,
    lm_head_q2_sc_va: u64,
    // Ring-0 Muse-Glimmer 50-layer ViT weights (~1.62 GiB, allocated only when want_vision == true;
    // reuses `scratch_va` above 0x0001_0000 for 0 B extra scratch VRAM!)
    vis_weights_va: u64,
    // Per-slot generated-token u8 frequency table (`num_active_slots * PEN_SLOT_STRIDE` ~0.8-1.5 MiB)
    pen_counts_va: u64,
    num_active_slots: usize,
    active_slots: [GlActiveSlot; GL_MAX_ACTIVE_SLOTS],
    prefix_slots: [GlPrefixSlot; MAX_GL_PREFIX_SLOTS],
    num_prefix_slots: usize,
    // Precompiled QMD graphs
    g_decode1: GraphSlice,
    g_decode1_nosample: GraphSlice,
    g_verify16: GraphSlice,
    g_prefill_b128_nosample: GraphSlice,
    g_prefill_b128_sample: GraphSlice,
    g_prefill_b256_nosample: GraphSlice,
    g_prefill_b256_sample: GraphSlice,
    g_prefill_nosample: GraphSlice,
    g_prefill_sample: GraphSlice,
    g_mb_decode: GraphSlice,
    g_df_commit_b16: GraphSlice,
    g_df_commit_pf: GraphSlice,
    g_df16_spec: GraphSlice,
    g_df16_draft_only: GraphSlice,
    g_mb_verify16_b32: GraphSlice,
    g_mb_verify16: GraphSlice,
    g_hybrid_pf_dec: GraphSlice,
    g_df16_tail_commit: GraphSlice,
    g_mb_lane_copy: [GraphSlice; 3],
    g_mb_lm_all: GraphSlice,
    g_mb_df_commit: [GraphSlice; GL_MB_DF16_MAX_LANES],
    g_mb_df_commit_all: GraphSlice,
    g_mb_df_body_b32: GraphSlice,
    g_mb_df_body_b64: GraphSlice,
    g_mb_df_q2_all: GraphSlice,
    g_mb_df_sel: [GraphSlice; GL_MB_DF16_MAX_LANES],
    g_vis_encode: GraphSlice,
    g_pen_update: GraphSlice,
    // ReAnchor slot ownership tracking (zero SCALAR_RA_LEN on any slot switch / prefill / reset)
    last_df16_slot: Option<usize>,
    // PDL recording state
    pdl_active: bool,
    pdl_prev_slot: Option<usize>,
    pdl_next_latch: u32,
    recorded_qmds: usize,
}

impl GlimmerEngine {
    #[inline]
    pub fn embed_bytes(&self) -> usize {
        self.header.map_or(HIDDEN_SIZE * 2, |h| h.embed_bytes())
    }

    #[inline]
    pub fn pair_bytes(&self) -> usize {
        self.embed_bytes()
    }

    #[inline]
    pub fn vis_out_hidden(&self) -> usize {
        if self.vis_weights_va != 0 {
            gl_vis::OUT_HIDDEN
        } else {
            0
        }
    }

    #[inline]
    fn swa_layer_va(&self, slot: usize, swa_idx: u32) -> u64 {
        self.swa_slots_va
            + (slot as u64) * SWA_SLOT_KV_BYTES
            + (swa_idx as u64) * ((SWA_WINDOW * KV_ROW_BYTES) as u64)
    }

    #[inline]
    fn global_layer_va(&self, slot: usize, global_idx: u32) -> u64 {
        self.global_slots_va
            + (slot as u64) * self.global_slot_bytes
            + (global_idx as u64) * self.global_layer_bytes
    }

    pub fn new(
        mut rt: AmpereRuntime,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        kernel_bundle_bytes: &[u8],
    ) -> Result<Self, ExecError> {
        let bundle = parse_kernel_bundle(kernel_bundle_bytes).ok_or(ExecError::MissingStaticInfo)?;
        let code_alloc_sz = (((kernel_bundle_bytes.len() as u64) + 0xFFF) & !0xFFF) + 0x1000;
        let (_code_pa, code_va) = rt.alloc_vram_mapped_deferred(bar0, code_alloc_sz, 0x1000)?;
        let (_scr_pa, scratch_va) =
            rt.alloc_vram_mapped_deferred(bar0, scratch::ARENA_BYTES, 2 * 1024 * 1024)?;
        rt.flush_mmu(bar0)?;

        rt.upload_vram_dma(bar0, bar1, code_va, kernel_bundle_bytes)?;
        rt.memset_vram_dma(bar0, bar1, scratch_va, scratch::ARENA_BYTES, 0)?;

        let mut kernel_vas = [0u64; NUM_KERNELS];
        for (i, entry) in bundle.entries.iter().enumerate() {
            kernel_vas[i] = code_va + (entry.code_offset as u64);
        }

        kprintln!(
            "[gl]   loaded {} sm_86 v{} kernels ({} B) @ {:#018x}, scratch @ {:#018x}",
            NUM_KERNELS,
            KERNEL_VERSION,
            kernel_bundle_bytes.len(),
            code_va,
            scratch_va
        );

        let eng = Self {
            rt,
            kernels_meta: bundle.entries,
            kernel_vas,
            header: None,
            max_seq_len: DEFAULT_GL_MAX_SEQ_32G,
            prefix_max_seq: DEFAULT_GL_MAX_SEQ_32G,
            weights_va: 0,
            weights_bytes: 0,
            scratch_va,
            swa_slots_va: 0,
            global_slots_va: 0,
            global_layer_bytes: 0,
            global_slot_bytes: 0,
            prefix_layer_bytes: 0,
            prefix_slot_bytes: 0,
            df_ring_va: 0,
            df_ring_layer_bytes: (DF_SWA_WINDOW * inference::glimmer::DF_KV_ROW_BYTES) as u64,
            df_enabled: false,
            swa_tree_kv_va: 0,
            glb_tree_kv_va: 0,
            lm_head_q2_va: 0,
            lm_head_q2_sc_va: 0,
            vis_weights_va: 0,
            pen_counts_va: 0,
            num_active_slots: 1,
            active_slots: [GlActiveSlot::default(); GL_MAX_ACTIVE_SLOTS],
            prefix_slots: [GlPrefixSlot::default(); MAX_GL_PREFIX_SLOTS],
            num_prefix_slots: 0,
            g_decode1: GraphSlice::default(),
            g_decode1_nosample: GraphSlice::default(),
            g_verify16: GraphSlice::default(),
            g_prefill_b128_nosample: GraphSlice::default(),
            g_prefill_b128_sample: GraphSlice::default(),
            g_prefill_b256_nosample: GraphSlice::default(),
            g_prefill_b256_sample: GraphSlice::default(),
            g_prefill_nosample: GraphSlice::default(),
            g_prefill_sample: GraphSlice::default(),
            g_mb_decode: GraphSlice::default(),
            g_df_commit_b16: GraphSlice::default(),
            g_df_commit_pf: GraphSlice::default(),
            g_df16_spec: GraphSlice::default(),
            g_df16_draft_only: GraphSlice::default(),
            g_mb_verify16_b32: GraphSlice::default(),
            g_mb_verify16: GraphSlice::default(),
            g_hybrid_pf_dec: GraphSlice::default(),
            g_df16_tail_commit: GraphSlice::default(),
            g_mb_lane_copy: [GraphSlice::default(); 3],
            g_mb_lm_all: GraphSlice::default(),
            g_mb_df_commit: [GraphSlice::default(); GL_MB_DF16_MAX_LANES],
            g_mb_df_commit_all: GraphSlice::default(),
            g_mb_df_body_b32: GraphSlice::default(),
            g_mb_df_body_b64: GraphSlice::default(),
            g_mb_df_q2_all: GraphSlice::default(),
            g_mb_df_sel: [GraphSlice::default(); GL_MB_DF16_MAX_LANES],
            g_vis_encode: GraphSlice::default(),
            g_pen_update: GraphSlice::default(),
            last_df16_slot: None,
            pdl_active: false,
            pdl_prev_slot: None,
            pdl_next_latch: 1,
            recorded_qmds: 0,
        };
        Ok(eng)
    }

    #[inline]
    fn begin_pdl_slice(&mut self) -> usize {
        self.pdl_prev_slot = None;
        self.pdl_active = true;
        self.rt.begin_chained_graph_slice()
    }

    #[inline]
    fn end_pdl_slice(&mut self, start: usize) -> Result<GraphSlice, ExecError> {
        self.pdl_prev_slot = None;
        self.pdl_active = false;
        self.rt.end_chained_graph_slice(start)
    }

    #[inline]
    fn push_k<T: Copy>(
        &mut self,
        id: GlKernelId,
        grid: [u32; 3],
        block: [u16; 3],
        params: &T,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let idx = id as usize;
        let meta = self.kernels_meta[idx];
        let wave_was_open = self.rt.is_wave_open();
        let slot = self.rt.push_kernel(
            self.kernel_vas[idx],
            grid,
            block,
            meta.regs,
            meta.smem_bytes,
            meta.barriers,
            param_bytes(params),
            wait_after,
        )?;
        self.rt.set_slot_program_prefetch(slot, self.kernel_vas[idx], meta.code_size);
        if self.pdl_active {
            if !wave_was_open && wait_after {
                if let Some(prev) = self.pdl_prev_slot
                    && id.is_pdl_consumer()
                {
                    let latch_id = self.pdl_next_latch;
                    self.pdl_next_latch = self.pdl_next_latch.wrapping_add(1).max(1);
                    self.rt.set_pdl_edge(prev, slot, latch_id, true);
                }
                self.pdl_prev_slot = Some(slot);
            } else {
                self.pdl_prev_slot = None;
            }
        }
        self.recorded_qmds += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_model(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        _dma: &mut DmaAllocator,
        hdr_bytes: &[u8],
        requested_max_seq: u32,
        _requested_loop_depth: u32,
        want_vision: bool,
    ) -> Result<(), ExecError> {
        if hdr_bytes.len() < GlimmerHeader::SIZE {
            return Err(ExecError::MissingStaticInfo);
        }
        let hdr: &'static GlimmerHeader = unsafe {
            let ptr = (&raw mut GL_HEADER_BUF) as *mut u8;
            core::ptr::copy_nonoverlapping(hdr_bytes.as_ptr(), ptr, GlimmerHeader::SIZE);
            let slice = core::slice::from_raw_parts(ptr as *const u8, GlimmerHeader::SIZE);
            GlimmerHeader::from_bytes(slice).ok_or(ExecError::MissingStaticInfo)?
        };
        self.header = Some(hdr);
        self.weights_bytes = hdr.vram_total_bytes;
        self.df_enabled = hdr.has_dflash2();

        let free_before = self.rt.free_vram_bytes();
        let default_max_seq = if free_before >= 48 * (1u64 << 30) {
            DEFAULT_GL_MAX_SEQ_96G
        } else {
            DEFAULT_GL_MAX_SEQ_32G
        };
        let req_seq = if requested_max_seq == 0 {
            default_max_seq
        } else {
            requested_max_seq.clamp(4096, MAX_GL_MAX_SEQ)
        };
        let max_seq = (req_seq + 255) & !255;
        self.max_seq_len = max_seq;

        let (_w_pa, weights_va) =
            self.rt.alloc_vram_mapped_deferred(bar0, hdr.vram_total_bytes, 2 * 1024 * 1024)?;
        self.weights_va = weights_va;

        // MpFA QK4V8 + BitDecoding-FP4 WHT-16 Global-NoPE KV: 448 B/row (2.29x smaller than BF16).
        self.global_layer_bytes = (max_seq as u64) * (GLOBAL_KV_ROW_BYTES as u64);
        self.global_slot_bytes = (NUM_GLOBAL_LAYERS as u64) * self.global_layer_bytes;
        let per_slot_kv_bytes = SWA_SLOT_KV_BYTES + self.global_slot_bytes;

        // Allocate DFlash-2 rings for active slots (4 on 24G RTX 3090 with QK4V8 even with ViT
        // enabled, letting remaining VRAM auto-budget prefix slots; 4 on 32G; 8 on 96G).
        let target_active = if free_before >= 48 * (1u64 << 30) {
            8usize
        } else {
            4usize
        };
        if self.df_enabled {
            let (_df_pa, df_va) = self.rt.alloc_vram_mapped_deferred(
                bar0,
                (target_active as u64) * DF_RING_SLOT_BYTES,
                2 * 1024 * 1024,
            )?;
            self.df_ring_va = df_va;

            let swa_tree_bytes = (inference::glimmer::NUM_SWA_LAYERS * 32 * KV_ROW_BYTES) as u64;
            let glb_tree_bytes = (NUM_GLOBAL_LAYERS * 32 * GLOBAL_KV_ROW_BYTES) as u64;
            let (_tkv_pa, tkv_va) = self.rt.alloc_vram_mapped_deferred(
                bar0,
                swa_tree_bytes + glb_tree_bytes,
                2 * 1024 * 1024,
            )?;
            self.swa_tree_kv_va = tkv_va;
            self.glb_tree_kv_va = tkv_va + swa_tree_bytes;
        }

        // Allocate optional Ring-0 Muse-Glimmer 50-layer ViT weights (~1.62 GiB)
        if want_vision {
            let (_vw_pa, vw_va) = self.rt.alloc_vram_mapped_deferred(
                bar0,
                gl_vis::WEIGHTS_TOTAL_BYTES,
                2 * 1024 * 1024,
            )?;
            self.vis_weights_va = vw_va;
        } else {
            self.vis_weights_va = 0;
        }

        // Reserve Basalt 2-bit LM-head proxy (~400.8 MiB) ahead of prefix slots so decode speed
        // never regresses when vision is enabled.
        let q2_need = GL_Q2_DATA_BYTES + GL_Q2_SCALE_BYTES;
        let head_margin = if free_before < 25 * (1u64 << 30) {
            160 * 1024 * 1024
        } else {
            512 * 1024 * 1024
        };
        if self.rt.free_vram_bytes() >= q2_need + per_slot_kv_bytes + head_margin {
            let (_q2d_pa, q2d_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, GL_Q2_DATA_BYTES, 2 * 1024 * 1024)?;
            let (_q2s_pa, q2s_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, GL_Q2_SCALE_BYTES, 2 * 1024 * 1024)?;
            self.lm_head_q2_va = q2d_va;
            self.lm_head_q2_sc_va = q2s_va;
        } else {
            self.lm_head_q2_va = 0;
            self.lm_head_q2_sc_va = 0;
        }

        // Budget remaining VRAM for active continuous-batch slots + prefix cache slots
        let free_now = self.rt.free_vram_bytes();
        let reserve = if free_before < 25 * (1u64 << 30) {
            128 * 1024 * 1024u64
        } else {
            384 * 1024 * 1024u64
        };
        let usable = free_now.saturating_sub(reserve);

        let max_active_fit = (usable / per_slot_kv_bytes).max(1) as usize;
        let num_active = target_active.min(max_active_fit).min(GL_MAX_ACTIVE_SLOTS);
        self.num_active_slots = num_active;

        let swa_total = (num_active as u64) * SWA_SLOT_KV_BYTES;
        let global_total = (num_active as u64) * self.global_slot_bytes;
        let (_swa_pa, swa_va) =
            self.rt.alloc_vram_mapped_deferred(bar0, swa_total, 2 * 1024 * 1024)?;
        let (_glb_pa, glb_va) =
            self.rt.alloc_vram_mapped_deferred(bar0, global_total, 2 * 1024 * 1024)?;
        self.swa_slots_va = swa_va;
        self.global_slots_va = glb_va;

        // Allocate prefix cache slots from remaining VRAM.
        // On 24 GiB cards (e.g. RTX 3090), if `n_full + 1` prefix slots can fit with
        // `prefix_max_seq >= 98_304` (96k+ tokens), auto-size prefix global KV to unlock the extra
        // VRAM prefix slot (e.g. 4 x ~114k instead of 3 x 128k) while keeping active slots at full `max_seq`.
        let fixed_prefix_bytes = SWA_SLOT_KV_BYTES + if self.df_enabled { DF_RING_SLOT_BYTES } else { 0 };
        let per_prefix_full = fixed_prefix_bytes + self.global_slot_bytes;
        let rem_for_prefix = self.rt.free_vram_bytes().saturating_sub(reserve);
        let n_full = ((rem_for_prefix / per_prefix_full) as usize).min(MAX_GL_PREFIX_SLOTS);
        let (n_prefix, prefix_max_seq) = if n_full > 0 && n_full < MAX_GL_PREFIX_SLOTS {
            let n_plus = n_full + 1;
            let per_slot_budget = rem_for_prefix / (n_plus as u64);
            let glb_budget = per_slot_budget.saturating_sub(fixed_prefix_bytes);
            let tok_stride = (NUM_GLOBAL_LAYERS as u64) * (GLOBAL_KV_ROW_BYTES as u64);
            let cand_seq = (((glb_budget / tok_stride) as u32) & !255).min(max_seq);
            if cand_seq >= 98_304 && cand_seq < max_seq {
                (n_plus, cand_seq)
            } else {
                (n_full, max_seq)
            }
        } else {
            (n_full, max_seq)
        };
        self.prefix_max_seq = prefix_max_seq;
        self.prefix_layer_bytes = (prefix_max_seq as u64) * (GLOBAL_KV_ROW_BYTES as u64);
        self.prefix_slot_bytes = (NUM_GLOBAL_LAYERS as u64) * self.prefix_layer_bytes;
        self.num_prefix_slots = n_prefix;
        for slot in self.prefix_slots.iter_mut().take(n_prefix) {
            let (_p1, swa_p) =
                self.rt.alloc_vram_mapped_deferred(bar0, SWA_SLOT_KV_BYTES, 2 * 1024 * 1024)?;
            let (_p2, glb_p) =
                self.rt.alloc_vram_mapped_deferred(bar0, self.prefix_slot_bytes, 2 * 1024 * 1024)?;
            let df_p = if self.df_enabled {
                let (_p3, dv) =
                    self.rt.alloc_vram_mapped_deferred(bar0, DF_RING_SLOT_BYTES, 2 * 1024 * 1024)?;
                dv
            } else {
                0
            };
            *slot = GlPrefixSlot {
                swa_va: swa_p,
                global_va: glb_p,
                df_ring_va: df_p,
                saved_pos: 0,
                valid: false,
                has_df_ring: false,
            };
        }

        if self.vis_weights_va != 0 {
            kprintln!(
                "[gl]   Muse-Glimmer 50L ViT mapped: weights={} MiB (0 MiB extra scratch, {} MiB free)",
                gl_vis::WEIGHTS_TOTAL_BYTES / (1024 * 1024),
                self.rt.free_vram_bytes() / (1024 * 1024),
            );
        }

        // Allocate compact per-slot u8[VOCAB_SIZE] penalty count buffers (~0.8-1.5 MiB)
        // from the remaining headroom without reducing active or prefix slot counts.
        let pen_bytes = ((num_active as u64) * (PEN_SLOT_STRIDE as u64) + 0xFFFF) & !0xFFFF;
        if self.rt.free_vram_bytes() >= pen_bytes + 4 * 1024 * 1024 {
            let (_pen_pa, pen_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, pen_bytes, 64 * 1024)?;
            self.pen_counts_va = pen_va;
        } else {
            self.pen_counts_va = 0;
        }

        self.rt.flush_mmu(bar0)?;
        if self.pen_counts_va != 0 {
            self.rt
                .memset_vram_dma(bar0, bar1, self.pen_counts_va, pen_bytes, 0)?;
        }
        // Initialize constant batch scalars (16 and 15) in scratch
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_DF_BATCH_16,
            &(DF_BLOCK_SIZE as u32).to_le_bytes(),
        )?;
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_DF_BATCH_15,
            &(DF_NUM_DRAFTS as u32).to_le_bytes(),
        )?;
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_DF_BATCH_32,
            &32u32.to_le_bytes(),
        )?;
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_DF_BATCH_31,
            &31u32.to_le_bytes(),
        )?;

        kprintln!(
            "[gl]   init_model OK: weights={} MiB, max_seq={}, active_slots={}, prefix_slots={}, dflash2={}, lm_head_q2={}, vram_free={} MiB",
            hdr.vram_total_bytes >> 20,
            self.max_seq_len,
            self.num_active_slots,
            self.num_prefix_slots,
            self.df_enabled,
            self.lm_head_q2_va != 0,
            self.rt.free_vram_bytes() >> 20
        );
        Ok(())
    }

    pub fn upload_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        self.rt.upload_vram_dma(bar0, bar1, self.weights_va + vram_off, bytes)
    }

    pub fn upload_weight_chunk_async(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot: usize,
        vram_off: u64,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        let _ = self.rt.submit_upload_vram_dma_async(
            bar0,
            bar1,
            slot,
            self.weights_va + vram_off,
            bytes,
        )?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Graph recording helpers
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn record_target_layers(
        &mut self,
        hdr: &GlimmerHeader,
        kind: BodyKind,
        max_b: u32,
        batch_ptr: u64,
        pos_ptr: u64,
        capture_taps: bool,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;

        // Initial layer-0 input_layernorm (pre-centered +1.0)
        self.push_k(
            GlKernelId::RmsNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlRmsNorm {
                out_f32: sb + scratch::NORM_OUT,
                x_f32: sb + scratch::RES,
                w_f32: wb + hdr.layers[0].in_norm,
                batch_ptr,
                hidden_size: HIDDEN_SIZE as u32,
                eps: RMS_NORM_EPS,
                split_k_cnt: 1,
                split_k_stride: 0,
            },
            true,
        )?;
        // All GA102 body kinds run W4A16 (pre-scaled FP16 x*0.25f) — no layer-0 QuantNvfp4 needed!
        let needs_nvfp4_act = false;
        const X_F16_FLAG: u32 = 0x8000_0000;
        let use_f16_act = true;
        let n_layers = (hdr.num_layers as usize).min(NUM_LAYERS);
        for li in 0..n_layers {
            let l = &hdr.layers[li];
            let is_swa = u32::from(l.layer_kind == LAYER_KIND_SWA);
            let (kv_va, slot_kv_stride) = if l.layer_kind == LAYER_KIND_SWA {
                (self.swa_layer_va(0, l.kv_layer_idx), SWA_SLOT_KV_BYTES)
            } else {
                debug_assert_eq!(l.layer_kind, LAYER_KIND_GLOBAL);
                (self.global_layer_va(0, l.kv_layer_idx), self.global_slot_bytes)
            };

            // 1. Attention QKVG projection [8704, 6656]
            let qkvg_is_f16 = use_f16_act && li > 0;
            let qkvg_x_va = if qkvg_is_f16 { sb + scratch::ACT_NVFP4_DATA } else { sb + scratch::NORM_OUT };
            let qkvg_stride = (QKVG_DIM as u32) | if qkvg_is_f16 { X_F16_FLAG } else { 0 };
            match kind {
                BodyKind::Decode1 => {
                    self.push_k(
                        GlKernelId::Nvfp4Matvec,
                        [sm_aligned_matvec_grid(QKVG_DIM as u32), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4Matvec {
                            out_f32: sb + scratch::QKVG_OUT,
                            x_f32: qkvg_x_va,
                            w_data: wb + l.w_qkvg_data,
                            w_scales: wb + l.w_qkvg_scale,
                            batch_ptr,
                            n_out: QKVG_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_qkvg_s2,
                            out_stride: qkvg_stride,
                        },
                        true,
                    )?;
                }
                BodyKind::Verify16
                | BodyKind::Verify16Tree
                | BodyKind::MbVerify16B32
                | BodyKind::MultiBatch => {
                    // GA102 sm_86: 2-stage cp.async W4A16 HMMA.16816 (supports B<=32 via is_b32!)
                    self.push_k(
                        GlKernelId::Nvfp4W4a16GemmB16,
                        [(QKVG_DIM as u32).div_ceil(64), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4W4a16GemmB16 {
                            out_f32: sb + scratch::QKVG_OUT,
                            x_f32: qkvg_x_va,
                            w_data: wb + l.w_qkvg_data,
                            w_scales: wb + l.w_qkvg_scale,
                            batch_ptr,
                            n_out: QKVG_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_qkvg_s2,
                            out_stride: qkvg_stride,
                        },
                        true,
                    )?;
                }
                BodyKind::MbVerify16 => {
                    // GA102 sm_86: BM=64xBN=64 4-CTA/SM W4A16 GEMM (136 CTAs on 82 SMs, 0% wasted warps!)
                    self.push_k(
                        GlKernelId::Nvfp4GemmMb64,
                        [(QKVG_DIM as u32).div_ceil(64), max_b.div_ceil(64), 1],
                        [128, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::QKVG_OUT,
                            x_data: qkvg_x_va,
                            x_scales: 0,
                            x_s2: 0,
                            w_data: wb + l.w_qkvg_data,
                            w_scales: wb + l.w_qkvg_scale,
                            batch_ptr,
                            n_out: QKVG_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_qkvg_s2,
                            out_stride: qkvg_stride,
                        },
                        true,
                    )?;
                }
                BodyKind::HybridPfDec
                | BodyKind::PrefillB128
                | BodyKind::PrefillB256
                | BodyKind::Prefill => {
                    self.push_k(
                        GlKernelId::Nvfp4GemmPf,
                        [(QKVG_DIM as u32).div_ceil(128), max_b.div_ceil(128), 1],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::QKVG_OUT,
                            x_data: qkvg_x_va,
                            x_scales: 0,
                            x_s2: 0,
                            w_data: wb + l.w_qkvg_data,
                            w_scales: wb + l.w_qkvg_scale,
                            batch_ptr,
                            n_out: QKVG_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_qkvg_s2,
                            out_stride: qkvg_stride,
                        },
                        true,
                    )?;
                }
            }

            // 2. QK RMSNorm + optional RoPE (SWA only) + BF16 KV store + GQA + sigmoid(Gate)
            match kind {
                BodyKind::Decode1 => {
                    let splits = GQA_SPLITS_DECODE;
                    self.push_k(
                        GlKernelId::QkNormRopeCache,
                        [34, max_b, 1],
                        [128, 1, 1],
                        &PGlQkNormRopeCache {
                            q_rot_out: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            pos_ptr,
                            batch_ptr,
                            active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                            slot_kv_stride,
                            tree_depth_ptr: 0,
                            is_swa,
                            swa_window: SWA_WINDOW as u32,
                            rope_inv_step: ROPE_INV_STEP_500K,
                            eps: RMS_NORM_EPS,
                        },
                        true,
                    )?;
                    if l.layer_kind == LAYER_KIND_GLOBAL {
                        // GA102: Q_TILE=8 Shared-KV Split-K reads MpFA QK4V8 Global KV ONCE across all 16 Q heads!
                        self.push_k(
                            GlKernelId::GqaVerSplitk,
                            [KV_HEADS as u32, max_b.div_ceil(8), splits],
                            [256, 1, 1],
                            &PGlGqaVerSplitk {
                                partial_out: sb + scratch::SPLITK_PARTIAL,
                                q_rot: sb + scratch::Q_ROT,
                                kv_cache_layer: kv_va,
                                pos_ptr,
                                batch_ptr,
                                active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                                slot_kv_stride,
                                tree_kv_layer: 0,
                                tree_anc_ptr: 0,
                                num_splits: splits,
                                is_swa,
                                swa_window: SWA_WINDOW as u32,
                                attn_scale: QK_ATTN_SCALE,
                            },
                            true,
                        )?;
                    } else {
                        self.push_k(
                            GlKernelId::GqaDecodeSplitk,
                            [Q_HEADS as u32, splits, max_b],
                            [128, 1, 1],
                            &PGlGqaDecodeSplitk {
                                partial_out: sb + scratch::SPLITK_PARTIAL,
                                q_rot: sb + scratch::Q_ROT,
                                kv_cache_layer: kv_va,
                                pos_ptr,
                                batch_ptr,
                                active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                                slot_kv_stride,
                                is_swa,
                                swa_window: SWA_WINDOW as u32,
                                num_splits: splits,
                                attn_scale: QK_ATTN_SCALE,
                            },
                            true,
                        )?;
                    }
                    self.push_k(
                        GlKernelId::GqaReduceGate,
                        [Q_HEADS as u32, max_b, 1],
                        [128, 1, 1],
                        &PGlGqaReduceGate {
                            attn_out: sb + scratch::ACT_NVFP4_DATA,
                            partial_in: sb + scratch::SPLITK_PARTIAL,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            batch_ptr,
                            num_splits: splits,
                            _pad: 1, // emit pre-scaled FP16 directly for zero-convert matvec w_o!
                        },
                        true,
                    )?;
                }
                BodyKind::Verify16
                | BodyKind::Verify16Tree
                | BodyKind::PrefillB128
                | BodyKind::PrefillB256
                | BodyKind::Prefill => {
                    let tree_mode = kind == BodyKind::Verify16Tree;
                    let tree_kv_va = if tree_mode {
                        if l.layer_kind == LAYER_KIND_SWA {
                            self.swa_tree_kv_va + (l.kv_layer_idx as u64) * ((32 * KV_ROW_BYTES) as u64)
                        } else {
                            self.glb_tree_kv_va + (l.kv_layer_idx as u64) * ((32 * GLOBAL_KV_ROW_BYTES) as u64)
                        }
                    } else {
                        0
                    };
                    self.push_k(
                        GlKernelId::QkNormRopeCache,
                        [34, max_b, 1],
                        [128, 1, 1],
                        &PGlQkNormRopeCache {
                            q_rot_out: sb + scratch::Q_ROT,
                            kv_cache_layer: if tree_mode { tree_kv_va } else { kv_va },
                            qkvg_in: sb + scratch::QKVG_OUT,
                            pos_ptr,
                            batch_ptr,
                            active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                            slot_kv_stride: if tree_mode { 0 } else { slot_kv_stride },
                            tree_depth_ptr: if tree_mode { sb + scratch::SCALAR_TREE_DEPTH } else { 0 },
                            is_swa,
                            swa_window: SWA_WINDOW as u32,
                            rope_inv_step: ROPE_INV_STEP_500K,
                            eps: RMS_NORM_EPS,
                        },
                        true,
                    )?;
                    if matches!(kind, BodyKind::Verify16 | BodyKind::Verify16Tree) {
                        // Q_TILE=8 Shared-KV FlashDecoding Split-K for ALL 52 Verify16/Verify16Tree layers:
                        // SWA (window <= 2048): 8 splits (halves GqaReduceGate traffic across 39 SWA layers!).
                        // Global-NoPE QK4V8: 32 splits (128 CTAs for long-context bandwidth saturation).
                        let ver_splits: u32 = if is_swa != 0 { 8 } else { 32 };
                        self.push_k(
                            GlKernelId::GqaVerSplitk,
                            [KV_HEADS as u32, max_b.div_ceil(8), ver_splits],
                            [256, 1, 1],
                            &PGlGqaVerSplitk {
                                partial_out: sb + scratch::SPLITK_PARTIAL,
                                q_rot: sb + scratch::Q_ROT,
                                kv_cache_layer: kv_va,
                                pos_ptr,
                                batch_ptr,
                                active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                                slot_kv_stride,
                                tree_kv_layer: tree_kv_va,
                                tree_anc_ptr: if tree_mode { sb + scratch::SCALAR_TREE_ANC_MASK } else { 0 },
                                num_splits: ver_splits,
                                is_swa,
                                swa_window: SWA_WINDOW as u32,
                                attn_scale: QK_ATTN_SCALE,
                            },
                            true,
                        )?;
                        self.push_k(
                            GlKernelId::GqaReduceGate,
                            [Q_HEADS as u32, max_b, 1],
                            [128, 1, 1],
                            &PGlGqaReduceGate {
                                attn_out: sb + scratch::ACT_NVFP4_DATA,
                                partial_in: sb + scratch::SPLITK_PARTIAL,
                                qkvg_in: sb + scratch::QKVG_OUT,
                                batch_ptr,
                                num_splits: ver_splits,
                                _pad: 1, // emit pre-scaled FP16 directly into ACT_NVFP4_DATA for w_o!
                            },
                            true,
                        )?;
                    } else {
                        // Prefill: Q_TILE=8 Shared-KV FlashAttention-2 (8x less KV reads + fused F16 epilogue!)
                        self.push_k(
                            GlKernelId::GqaPrefill,
                            [KV_HEADS as u32, max_b.div_ceil(8), 1],
                            [256, 1, 1],
                            &PGlGqaPrefill {
                                attn_out: sb + scratch::ATTN_OUT,
                                q_rot: sb + scratch::Q_ROT,
                                kv_cache_layer: kv_va,
                                qkvg_in: sb + scratch::QKVG_OUT,
                                pos_ptr,
                                batch_ptr,
                                active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                                slot_kv_stride,
                                out_data: sb + scratch::ACT_NVFP4_DATA,
                                out_scales: 0,
                                out_s2: 0,
                                is_swa,
                                swa_window: SWA_WINDOW as u32,
                                attn_scale: QK_ATTN_SCALE,
                                _pad: 0,
                            },
                            true,
                        )?;
                    }
                }
                BodyKind::MbVerify16 | BodyKind::MbVerify16B32 => {
                    self.push_k(
                        GlKernelId::MbQkNormRopeCache,
                        [34, max_b, 1],
                        [128, 1, 1],
                        &PGlMbQkNormRopeCache {
                            q_rot_out: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            slot_ids_ptr: sb + scratch::SCALAR_MB_VER_SLOTS,
                            slot_pos_ptr: sb + scratch::SCALAR_MB_VER_POS,
                            batch_ptr,
                            slot_kv_stride,
                            is_swa,
                            swa_window: SWA_WINDOW as u32,
                            rope_inv_step: ROPE_INV_STEP_500K,
                            eps: RMS_NORM_EPS,
                        },
                        true,
                    )?;
                    // Fused multi-lane Q_TILE=8 Shared-KV FlashDecoding Split-K (replaces 4x sequential lane loops):
                    // collapses 416 -> 104 attention launches/step (-312 WFI barriers) while fitting inside
                    // the existing 16 MiB SPLITK_PARTIAL (L=2: 30 Global splits = 15.23 MiB; L=3..4: 15 splits = 15.23 MiB).
                    let ver_splits: u32 = if kind == BodyKind::MbVerify16B32 {
                        if is_swa != 0 { 16 } else { 30 }
                    } else {
                        if is_swa != 0 { 12 } else { 15 }
                    };
                    self.push_k(
                        GlKernelId::GqaVerSplitk,
                        [KV_HEADS as u32, max_b.div_ceil(8), ver_splits],
                        [256, 1, 1],
                        &PGlGqaVerSplitk {
                            partial_out: sb + scratch::SPLITK_PARTIAL,
                            q_rot: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            pos_ptr: sb + scratch::SCALAR_MB_DF_POS,
                            batch_ptr,
                            active_slot_ptr: sb + scratch::SCALAR_MB_DF_SLOT,
                            slot_kv_stride,
                            tree_kv_layer: 0,
                            tree_anc_ptr: sb + scratch::SCALAR_MB_TILE_MAP,
                            num_splits: ver_splits,
                            is_swa: is_swa | 2,
                            swa_window: SWA_WINDOW as u32,
                            attn_scale: QK_ATTN_SCALE,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::GqaReduceGate,
                        [Q_HEADS as u32, max_b, 1],
                        [128, 1, 1],
                        &PGlGqaReduceGate {
                            attn_out: sb + scratch::ACT_NVFP4_DATA,
                            partial_in: sb + scratch::SPLITK_PARTIAL,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            batch_ptr,
                            num_splits: ver_splits,
                            _pad: 1, // emit pre-scaled FP16 directly into ACT_NVFP4_DATA for w_o!
                        },
                        true,
                    )?;
                }
                BodyKind::HybridPfDec => {
                    // Hybrid Prefill + Multi-Batch DFlash-2 (v0.18.0):
                    //   rows 0..D   = L=1..3 active decode slots (D <= 32, Q_TILE=8 DVL-packed)
                    //   rows D..D+P = prefill chunk (D+P <= 384, 0 extra GEMM M-tiles across all 52L!)
                    let dvl_b_ptr = sb + scratch::SCALAR_MB_DVL_HDR;
                    let pf_hdr_ptr = sb + scratch::SCALAR_HYB_PF_HDR;
                    let ver_splits: u32 = if is_swa != 0 { 16 } else { 30 };
                    self.push_k(
                        GlKernelId::MbQkNormRopeCache,
                        [34, 32, 1],
                        [128, 1, 1],
                        &PGlMbQkNormRopeCache {
                            q_rot_out: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            slot_ids_ptr: sb + scratch::SCALAR_MB_VER_SLOTS,
                            slot_pos_ptr: sb + scratch::SCALAR_MB_VER_POS,
                            batch_ptr: dvl_b_ptr,
                            slot_kv_stride,
                            is_swa,
                            swa_window: SWA_WINDOW as u32,
                            rope_inv_step: ROPE_INV_STEP_500K,
                            eps: RMS_NORM_EPS,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::GqaVerSplitk,
                        [KV_HEADS as u32, 4, ver_splits],
                        [256, 1, 1],
                        &PGlGqaVerSplitk {
                            partial_out: sb + scratch::SPLITK_PARTIAL,
                            q_rot: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            pos_ptr: sb + scratch::SCALAR_MB_DF_POS,
                            batch_ptr: dvl_b_ptr,
                            active_slot_ptr: sb + scratch::SCALAR_MB_DF_SLOT,
                            slot_kv_stride,
                            tree_kv_layer: 0,
                            tree_anc_ptr: sb + scratch::SCALAR_MB_TILE_MAP,
                            num_splits: ver_splits,
                            is_swa: is_swa | 2,
                            swa_window: SWA_WINDOW as u32,
                            attn_scale: QK_ATTN_SCALE,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::GqaReduceGate,
                        [Q_HEADS as u32, 32, 1],
                        [128, 1, 1],
                        &PGlGqaReduceGate {
                            attn_out: sb + scratch::ACT_NVFP4_DATA,
                            partial_in: sb + scratch::SPLITK_PARTIAL,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            batch_ptr: dvl_b_ptr,
                            num_splits: ver_splits,
                            _pad: 1,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::QkNormRopeCache,
                        [34, max_b, 1],
                        [128, 1, 1],
                        &PGlQkNormRopeCache {
                            q_rot_out: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            pos_ptr,
                            batch_ptr: pf_hdr_ptr,
                            active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                            slot_kv_stride,
                            tree_depth_ptr: 0,
                            is_swa: is_swa | 4,
                            swa_window: SWA_WINDOW as u32,
                            rope_inv_step: ROPE_INV_STEP_500K,
                            eps: RMS_NORM_EPS,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::GqaPrefill,
                        [KV_HEADS as u32, max_b.div_ceil(8), 1],
                        [256, 1, 1],
                        &PGlGqaPrefill {
                            attn_out: sb + scratch::ATTN_OUT,
                            q_rot: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            pos_ptr,
                            batch_ptr: pf_hdr_ptr,
                            active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                            slot_kv_stride,
                            out_data: sb + scratch::ACT_NVFP4_DATA,
                            out_scales: 0,
                            out_s2: 0,
                            is_swa: is_swa | 4,
                            swa_window: SWA_WINDOW as u32,
                            attn_scale: QK_ATTN_SCALE,
                            _pad: 0,
                        },
                        true,
                    )?;
                }
                BodyKind::MultiBatch => {
                    self.push_k(
                        GlKernelId::MbQkNormRopeCache,
                        [34, max_b, 1],
                        [128, 1, 1],
                        &PGlMbQkNormRopeCache {
                            q_rot_out: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            slot_ids_ptr: sb + scratch::SCALAR_SLOT_IDS,
                            slot_pos_ptr: sb + scratch::SCALAR_SLOT_POS,
                            batch_ptr,
                            slot_kv_stride,
                            is_swa,
                            swa_window: SWA_WINDOW as u32,
                            rope_inv_step: ROPE_INV_STEP_500K,
                            eps: RMS_NORM_EPS,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::MbGqaDecode,
                        [Q_HEADS as u32, max_b, 1],
                        [128, 1, 1],
                        &PGlMbGqaDecode {
                            attn_out: sb + scratch::ACT_NVFP4_DATA,
                            q_rot: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            slot_ids_ptr: sb + scratch::SCALAR_SLOT_IDS,
                            slot_pos_ptr: sb + scratch::SCALAR_SLOT_POS,
                            batch_ptr,
                            slot_kv_stride,
                            is_swa,
                            swa_window: SWA_WINDOW as u32,
                            attn_scale: QK_ATTN_SCALE,
                            _pad: 1, // emit pre-scaled FP16 directly into ACT_NVFP4_DATA for w_o!
                        },
                        true,
                    )?;
                }
            }

            // 3. o_proj [6656, 4096]
            match kind {
                BodyKind::Decode1 => {
                    self.push_k(
                        GlKernelId::Nvfp4Matvec,
                        [sm_aligned_matvec_grid(HIDDEN_SIZE as u32), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4Matvec {
                            out_f32: sb + scratch::DELTA,
                            x_f32: sb + scratch::ACT_NVFP4_DATA,
                            w_data: wb + l.w_o_data,
                            w_scales: wb + l.w_o_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: Q_DIM as u32,
                            w_s2: l.w_o_s2,
                            out_stride: (HIDDEN_SIZE as u32) | X_F16_FLAG,
                        },
                        true,
                    )?;
                }
                BodyKind::Verify16
                | BodyKind::Verify16Tree
                | BodyKind::MbVerify16B32
                | BodyKind::MultiBatch => {
                    let o_f16 = true;
                    let o_sk = 3u32; // 312 CTAs = 1.90 waves on RTX 3090 (82 SMs x 2)!
                    self.push_k(
                        GlKernelId::Nvfp4W4a16GemmB16,
                        [(HIDDEN_SIZE as u32).div_ceil(64), o_sk, 1],
                        [256, 1, 1],
                        &PGlNvfp4W4a16GemmB16 {
                            out_f32: sb + scratch::DELTA,
                            x_f32: if o_f16 { sb + scratch::ACT_NVFP4_DATA } else { sb + scratch::ATTN_OUT },
                            w_data: wb + l.w_o_data,
                            w_scales: wb + l.w_o_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: Q_DIM as u32,
                            w_s2: l.w_o_s2,
                            out_stride: (HIDDEN_SIZE as u32) | if o_f16 { X_F16_FLAG } else { 0 },
                        },
                        true,
                    )?;
                }
                BodyKind::MbVerify16 => {
                    // BM=64xBN=64 with Split-K=3 -> 312 CTAs (4 CTAs/SM), split_k_stride = 64 * HIDDEN_SIZE.
                    self.push_k(
                        GlKernelId::Nvfp4GemmMb64,
                        [(HIDDEN_SIZE as u32).div_ceil(64), max_b.div_ceil(64), 3],
                        [128, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::DELTA,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: 0,
                            x_s2: 0,
                            w_data: wb + l.w_o_data,
                            w_scales: wb + l.w_o_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: Q_DIM as u32,
                            w_s2: l.w_o_s2,
                            out_stride: (HIDDEN_SIZE as u32) | X_F16_FLAG,
                        },
                        true,
                    )?;
                }
                BodyKind::HybridPfDec
                | BodyKind::PrefillB128
                | BodyKind::PrefillB256
                | BodyKind::Prefill => {
                    // Pre-scaled FP16 (x*0.25f) fused directly inside GqaPrefill / GqaReduceGate epilogue!
                    // Split-K=3 for B<=128 (156 CTAs -> 1.70x faster w_o!) and Split-K=2 for B<=256.
                    let pf_sk = match kind {
                        BodyKind::PrefillB128 => 3u32,
                        BodyKind::PrefillB256 => 2u32,
                        _ => 1u32,
                    };
                    self.push_k(
                        GlKernelId::Nvfp4GemmPf,
                        [(HIDDEN_SIZE as u32).div_ceil(128), max_b.div_ceil(128), pf_sk],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::DELTA,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: 0,
                            x_s2: 0,
                            w_data: wb + l.w_o_data,
                            w_scales: wb + l.w_o_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: Q_DIM as u32,
                            w_s2: l.w_o_s2,
                            out_stride: (HIDDEN_SIZE as u32) | X_F16_FLAG,
                        },
                        true,
                    )?;
                }
            }

            // 4. Fused post_attention_layernorm (eps=1e-8) + residual add + pre_feedforward_layernorm (eps=1e-5)
            //    (fused NVFP4 quantization for Prefill/MbVerify16; FP32 NORM_OUT for Decode1/Verify16/MultiBatch on GA102)
            let fuse_ffn_quant = needs_nvfp4_act;
            self.push_k(
                GlKernelId::PostNormAddPreNorm,
                [max_b, 1, 1],
                [1024, 1, 1],
                &PGlPostNormAddPreNorm {
                    res_inout: sb + scratch::RES,
                    h_out: sb + scratch::NORM_OUT,
                    delta_in: sb + scratch::DELTA,
                    w_post: wb + l.post_attn_norm,
                    w_pre: wb + l.pre_ffn_norm,
                    batch_ptr,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    hidden_size: HIDDEN_SIZE as u32,
                    eps_post: POST_NORM_EPS,
                    eps_pre: RMS_NORM_EPS,
                    write_h_out: if fuse_ffn_quant { 2 } else if use_f16_act { 3 } else { 1 },
                    split_k_cnt: match kind {
                        BodyKind::Verify16
                        | BodyKind::Verify16Tree
                        | BodyKind::MbVerify16B32
                        | BodyKind::MultiBatch
                        | BodyKind::PrefillB128
                        | BodyKind::MbVerify16 => 3,
                        BodyKind::PrefillB256 => 2,
                        _ => 1,
                    },
                    split_k_stride: match kind {
                        BodyKind::Verify16 | BodyKind::Verify16Tree | BodyKind::MultiBatch => {
                            (16 * HIDDEN_SIZE) as u32
                        }
                        BodyKind::MbVerify16B32 => (32 * HIDDEN_SIZE) as u32,
                        BodyKind::MbVerify16 => (64 * HIDDEN_SIZE) as u32,
                        BodyKind::PrefillB128 => (128 * HIDDEN_SIZE) as u32,
                        BodyKind::PrefillB256 => (256 * HIDDEN_SIZE) as u32,
                        _ => 0,
                    },
                    _pad: 0,
                },
                true,
            )?;

            // 5. MLP gate_up [39936, 6656] + SwiGLU + down [6656, 19968]
            match kind {
                BodyKind::Decode1 => {
                    self.push_k(
                        GlKernelId::Nvfp4Matvec,
                        [sm_aligned_matvec_grid(GATE_UP_DIM as u32), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4Matvec {
                            out_f32: sb + scratch::GATE_UP_OUT,
                            x_f32: sb + scratch::ACT_NVFP4_DATA,
                            w_data: wb + l.w_gu_data,
                            w_scales: wb + l.w_gu_scale,
                            batch_ptr,
                            n_out: GATE_UP_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_gu_s2,
                            out_stride: (GATE_UP_DIM as u32) | X_F16_FLAG,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::SwigluQuantNvfp4,
                        [1, 32, 1],
                        [256, 1, 1],
                        &PGlSwigluQuantNvfp4 {
                            out_f32: sb + scratch::FFN_ACT,
                            out_data: sb + scratch::ACT_NVFP4_DATA,
                            out_scales: sb + scratch::ACT_NVFP4_SC,
                            out_s2: sb + scratch::ACT_NVFP4_S2,
                            gate_up_f32: sb + scratch::GATE_UP_OUT,
                            batch_ptr,
                            inter_size: INTERMEDIATE_SIZE as u32,
                            write_nvfp4: 2, // fused pre-scaled FP16 -> ACT_NVFP4_DATA for 638 GB/s w_down!
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::Nvfp4Matvec,
                        [sm_aligned_matvec_grid(HIDDEN_SIZE as u32), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4Matvec {
                            out_f32: sb + scratch::DELTA,
                            x_f32: sb + scratch::ACT_NVFP4_DATA,
                            w_data: wb + l.w_down_data,
                            w_scales: wb + l.w_down_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: INTERMEDIATE_SIZE as u32,
                            w_s2: l.w_down_s2,
                            out_stride: (HIDDEN_SIZE as u32) | X_F16_FLAG,
                        },
                        true,
                    )?;
                }
                BodyKind::Verify16
                | BodyKind::Verify16Tree
                | BodyKind::MbVerify16B32
                | BodyKind::MultiBatch => {
                    let mlp_f16 = true;
                    let down_sk = 3u32; // 312 CTAs = 1.90 waves on RTX 3090 (82 SMs x 2), exact 78/3=26 blk/CTA!
                    let ffn_f16_va = if kind == BodyKind::MbVerify16B32 {
                        sb + scratch::FFN_ACT
                    } else {
                        sb + scratch::ACT_NVFP4_DATA
                    };
                    self.push_k(
                        GlKernelId::Nvfp4W4a16GemmB16,
                        [(GATE_UP_DIM as u32).div_ceil(64), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4W4a16GemmB16 {
                            out_f32: sb + scratch::GATE_UP_OUT,
                            x_f32: if mlp_f16 { sb + scratch::ACT_NVFP4_DATA } else { sb + scratch::NORM_OUT },
                            w_data: wb + l.w_gu_data,
                            w_scales: wb + l.w_gu_scale,
                            batch_ptr,
                            n_out: GATE_UP_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_gu_s2,
                            out_stride: (GATE_UP_DIM as u32) | if mlp_f16 { X_F16_FLAG } else { 0 },
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::SwigluQuantNvfp4,
                        [max_b, if mlp_f16 { 4 } else { 13 }, 1],
                        [256, 1, 1],
                        &PGlSwigluQuantNvfp4 {
                            out_f32: sb + scratch::FFN_ACT,
                            out_data: ffn_f16_va,
                            out_scales: sb + scratch::ACT_NVFP4_SC,
                            out_s2: sb + scratch::ACT_NVFP4_S2,
                            gate_up_f32: sb + scratch::GATE_UP_OUT,
                            batch_ptr,
                            inter_size: INTERMEDIATE_SIZE as u32,
                            write_nvfp4: if mlp_f16 { 2 } else { 0 },
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::Nvfp4W4a16GemmB16,
                        [(HIDDEN_SIZE as u32).div_ceil(64), down_sk, 1],
                        [256, 1, 1],
                        &PGlNvfp4W4a16GemmB16 {
                            out_f32: sb + scratch::DELTA,
                            x_f32: if mlp_f16 { ffn_f16_va } else { sb + scratch::FFN_ACT },
                            w_data: wb + l.w_down_data,
                            w_scales: wb + l.w_down_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: INTERMEDIATE_SIZE as u32,
                            w_s2: l.w_down_s2,
                            out_stride: (HIDDEN_SIZE as u32) | if mlp_f16 { X_F16_FLAG } else { 0 },
                        },
                        true,
                    )?;
                }
                BodyKind::MbVerify16 => {
                    self.push_k(
                        GlKernelId::Nvfp4GemmMb64,
                        [(GATE_UP_DIM as u32).div_ceil(64), max_b.div_ceil(64), 1],
                        [128, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::GATE_UP_OUT,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: 0,
                            x_s2: 0,
                            w_data: wb + l.w_gu_data,
                            w_scales: wb + l.w_gu_scale,
                            batch_ptr,
                            n_out: GATE_UP_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_gu_s2,
                            out_stride: (GATE_UP_DIM as u32) | X_F16_FLAG,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::SwigluQuantNvfp4,
                        [max_b, 4, 1],
                        [256, 1, 1],
                        &PGlSwigluQuantNvfp4 {
                            out_f32: sb + scratch::FFN_ACT,
                            out_data: sb + scratch::FFN_ACT,
                            out_scales: 0,
                            out_s2: 0,
                            gate_up_f32: sb + scratch::GATE_UP_OUT,
                            batch_ptr,
                            inter_size: INTERMEDIATE_SIZE as u32,
                            write_nvfp4: 2,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::Nvfp4GemmMb64,
                        [(HIDDEN_SIZE as u32).div_ceil(64), max_b.div_ceil(64), 3],
                        [128, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::DELTA,
                            x_data: sb + scratch::FFN_ACT,
                            x_scales: 0,
                            x_s2: 0,
                            w_data: wb + l.w_down_data,
                            w_scales: wb + l.w_down_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: INTERMEDIATE_SIZE as u32,
                            w_s2: l.w_down_s2,
                            out_stride: (HIDDEN_SIZE as u32) | X_F16_FLAG,
                        },
                        true,
                    )?;
                }
                BodyKind::HybridPfDec
                | BodyKind::PrefillB128
                | BodyKind::PrefillB256
                | BodyKind::Prefill => {
                    let pf_sk = match kind {
                        BodyKind::PrefillB128 => 3u32,
                        BodyKind::PrefillB256 => 2u32,
                        _ => 1u32,
                    };
                    self.push_k(
                        GlKernelId::Nvfp4GemmPf,
                        [(GATE_UP_DIM as u32).div_ceil(128), max_b.div_ceil(128), 1],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::GATE_UP_OUT,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: 0,
                            x_s2: 0,
                            w_data: wb + l.w_gu_data,
                            w_scales: wb + l.w_gu_scale,
                            batch_ptr,
                            n_out: GATE_UP_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_gu_s2,
                            out_stride: (GATE_UP_DIM as u32) | X_F16_FLAG,
                        },
                        true,
                    )?;
                    // Fused SwiGLU -> pre-scaled FP16 (19.5 MiB for B=512, fits inside 39 MiB FFN_ACT!)
                    self.push_k(
                        GlKernelId::SwigluQuantNvfp4,
                        [max_b, 4, 1],
                        [256, 1, 1],
                        &PGlSwigluQuantNvfp4 {
                            out_f32: sb + scratch::FFN_ACT,
                            out_data: sb + scratch::FFN_ACT,
                            out_scales: 0,
                            out_s2: 0,
                            gate_up_f32: sb + scratch::GATE_UP_OUT,
                            batch_ptr,
                            inter_size: INTERMEDIATE_SIZE as u32,
                            write_nvfp4: 2,
                        },
                        true,
                    )?;
                    // Split-K=3 for B<=128 (156 CTAs -> 2.09x faster w_down!) and Split-K=2 for B<=256.
                    self.push_k(
                        GlKernelId::Nvfp4GemmPf,
                        [(HIDDEN_SIZE as u32).div_ceil(128), max_b.div_ceil(128), pf_sk],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::DELTA,
                            x_data: sb + scratch::FFN_ACT,
                            x_scales: 0,
                            x_s2: 0,
                            w_data: wb + l.w_down_data,
                            w_scales: wb + l.w_down_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: INTERMEDIATE_SIZE as u32,
                            w_s2: l.w_down_s2,
                            out_stride: (HIDDEN_SIZE as u32) | X_F16_FLAG,
                        },
                        true,
                    )?;
                }
            }

            // 6. Fused post_feedforward_layernorm (eps=1e-8) + residual add + next input_layernorm (or final norm!)
            //    (+ fused NVFP4 quant for next layer's w_qkvg!)
            let next_norm_va = if li + 1 < n_layers {
                wb + hdr.layers[li + 1].in_norm
            } else {
                wb + hdr.final_norm_off
            };
            let fuse_next_qkv_quant = needs_nvfp4_act && (li + 1 < n_layers);
            self.push_k(
                GlKernelId::PostNormAddPreNorm,
                [max_b, 1, 1],
                [1024, 1, 1],
                &PGlPostNormAddPreNorm {
                    res_inout: sb + scratch::RES,
                    h_out: sb + scratch::NORM_OUT,
                    delta_in: sb + scratch::DELTA,
                    w_post: wb + l.post_ffn_norm,
                    w_pre: next_norm_va,
                    batch_ptr,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    hidden_size: HIDDEN_SIZE as u32,
                    eps_post: POST_NORM_EPS,
                    eps_pre: RMS_NORM_EPS,
                    write_h_out: if fuse_next_qkv_quant {
                        2
                    } else if use_f16_act && (li + 1 < n_layers) {
                        3
                    } else {
                        1
                    },
                    split_k_cnt: match kind {
                        BodyKind::Verify16
                        | BodyKind::Verify16Tree
                        | BodyKind::MbVerify16B32
                        | BodyKind::MultiBatch
                        | BodyKind::PrefillB128
                        | BodyKind::MbVerify16 => 3,
                        BodyKind::PrefillB256 => 2,
                        _ => 1,
                    },
                    split_k_stride: match kind {
                        BodyKind::Verify16 | BodyKind::Verify16Tree | BodyKind::MultiBatch => {
                            (16 * HIDDEN_SIZE) as u32
                        }
                        BodyKind::MbVerify16B32 => (32 * HIDDEN_SIZE) as u32,
                        BodyKind::MbVerify16 => (64 * HIDDEN_SIZE) as u32,
                        BodyKind::PrefillB128 => (128 * HIDDEN_SIZE) as u32,
                        BodyKind::PrefillB256 => (256 * HIDDEN_SIZE) as u32,
                        _ => 0,
                    },
                    _pad: 0,
                },
                true,
            )?;

            // 7. Capture DFlash-2 tap right after completed target layer `li in [1, 13, 25, 37, 49]`
            //    In Verify16Tree mode, stage all 16 node taps at DF_TAPS[16..31] so TreeKvCompact
            //    can copy the accepted path (acc <= 16) into DF_TAPS[0..15] with zero aliasing!
            if capture_taps && self.df_enabled {
                let taps_dst = if kind == BodyKind::Verify16Tree {
                    sb + scratch::DF_TAPS + (16 * 5 * HIDDEN_SIZE * 4) as u64
                } else {
                    sb + scratch::DF_TAPS
                };
                for (slot_idx, &tl) in hdr.dflash2.target_layers.iter().enumerate() {
                    if li as u32 == tl {
                        self.push_k(
                            GlKernelId::TapCopy,
                            [max_b, 1, 1],
                            [256, 1, 1],
                            &PGlTapCopy {
                                taps_out: taps_dst,
                                res_in: sb + scratch::RES,
                                batch_ptr,
                                slot_idx: slot_idx as u32,
                                hidden_size: HIDDEN_SIZE as u32,
                            },
                            true,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn record_lm_head_sample(
        &mut self,
        hdr: &GlimmerHeader,
        batch_ptr: u64,
        max_sample_cnt: u32,
        is_mb: bool,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        if self.lm_head_q2_va != 0 {
            let mode = if is_mb { 1u32 } else { 0u32 };
            let is_tail = if is_mb { 0u32 } else { 1u32 };
            let sample_cnt_ptr = if is_mb { batch_ptr } else { sb + scratch::SCALAR_SAMPLE_CNT };
            let inv_temp_ptr = if is_mb {
                sb + scratch::SCALAR_SLOT_INV_TEMP
            } else {
                sb + scratch::SCALAR_INV_TEMP
            };
            let seed_ptr = if is_mb {
                sb + scratch::SCALAR_SLOT_SEED
            } else {
                sb + scratch::SCALAR_SEED
            };
            self.push_k(
                GlKernelId::Q2QuantX,
                [max_sample_cnt, 1, 1],
                [256, 1, 1],
                &PGlQ2QuantX {
                    q2_xi: sb + scratch::Q2_X_I8,
                    q2_xd: sb + scratch::Q2_X_D,
                    q2_xs: sb + scratch::Q2_X_SUM,
                    q2_bad: sb + scratch::Q2_X_BAD,
                    x_f32: sb + scratch::NORM_OUT,
                    batch_ptr,
                    sample_cnt_ptr,
                    fixed_cnt: 0,
                    is_tail,
                    hidden_size: HIDDEN_SIZE as u32,
                    _pad: 0,
                },
                true,
            )?;
            let samp_cfg_ptr = sb
                + if is_mb {
                    scratch::SCALAR_SLOT_SAMP_CFG
                } else {
                    scratch::SCALAR_SAMP_CFG
                };
            self.push_k(
                GlKernelId::LmHeadScreen1Q2,
                [LM_HEAD_GRID, 1, 1],
                [128, 1, 1],
                &PGlLmHeadScreen1Q2 {
                    cand_vals: sb + scratch::Q2_CAND_VAL,
                    cand_ids: sb + scratch::Q2_CAND_ID,
                    q2_xi: sb + scratch::Q2_X_I8,
                    q2_xd: sb + scratch::Q2_X_D,
                    q2_xs: sb + scratch::Q2_X_SUM,
                    wq: self.lm_head_q2_va,
                    sc: self.lm_head_q2_sc_va,
                    sample_cnt_ptr,
                    inv_temp_ptr,
                    seed_ptr,
                    out_mult: OUTPUT_MULTIPLIER,
                    softcap: LOGIT_SOFTCAP,
                    fixed_cnt: 0,
                    mode,
                    num_tiles: GL_Q2_TILES as u32,
                    grid_x: LM_HEAD_GRID,
                    samp_cfg_ptr,
                },
                true,
            )?;
            return self.push_k(
                GlKernelId::LmHeadRescoreNvfp4,
                [max_sample_cnt, 1, 1],
                [512, 1, 1],
                &PGlLmHeadRescoreNvfp4 {
                    out_a: sb + scratch::SCALAR_OUT_TOK,
                    out_b: 0,
                    cand_vals: sb + scratch::Q2_CAND_VAL,
                    cand_ids: sb + scratch::Q2_CAND_ID,
                    x_f32: sb + scratch::NORM_OUT,
                    w_data: wb + hdr.lm_head_data_off,
                    w_scales: wb + hdr.lm_head_scale_off,
                    q2_bad: sb + scratch::Q2_X_BAD,
                    batch_ptr,
                    sample_cnt_ptr,
                    inv_temp_ptr,
                    seed_ptr,
                    w_s2: hdr.lm_head_s2,
                    out_mult: OUTPUT_MULTIPLIER,
                    softcap: LOGIT_SOFTCAP,
                    flags_grid: pack_gl_rescore_flags(0, is_tail, mode, LM_HEAD_GRID),
                    vocab_size: VOCAB_SIZE as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    samp_cfg_ptr,
                },
                true,
            );
        }
        if is_mb {
            self.push_k(
                GlKernelId::MbLmHeadSample1Nvfp4,
                [LM_HEAD_GRID, 1, 1],
                [256, 1, 1],
                &PGlMbLmHeadSample1 {
                    out_vals: sb + scratch::SAMPLE_VALS,
                    out_ids: sb + scratch::SAMPLE_IDS,
                    x_f32: sb + scratch::NORM_OUT,
                    w_data: wb + hdr.lm_head_data_off,
                    w_scales: wb + hdr.lm_head_scale_off,
                    batch_ptr,
                    inv_temp_arr: sb + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_arr: sb + scratch::SCALAR_SLOT_SEED,
                    w_s2: hdr.lm_head_s2,
                    out_mult: OUTPUT_MULTIPLIER,
                    softcap: LOGIT_SOFTCAP,
                    vocab_size: VOCAB_SIZE as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    grid_x: LM_HEAD_GRID,
                    samp_cfg_ptr: sb + scratch::SCALAR_SLOT_SAMP_CFG,
                },
                true,
            )?;
        } else {
            self.push_k(
                GlKernelId::LmHeadSample1Nvfp4,
                [LM_HEAD_GRID, 1, 1],
                [256, 1, 1],
                &PGlLmHeadSample1 {
                    out_vals: sb + scratch::SAMPLE_VALS,
                    out_ids: sb + scratch::SAMPLE_IDS,
                    x_f32: sb + scratch::NORM_OUT,
                    w_data: wb + hdr.lm_head_data_off,
                    w_scales: wb + hdr.lm_head_scale_off,
                    batch_ptr,
                    sample_cnt_ptr: sb + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    w_s2: hdr.lm_head_s2,
                    out_mult: OUTPUT_MULTIPLIER,
                    softcap: LOGIT_SOFTCAP,
                    vocab_size: VOCAB_SIZE as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    grid_x: LM_HEAD_GRID,
                    samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
                },
                true,
            )?;
        }
        self.push_k(
            GlKernelId::LmHeadSample2,
            [max_sample_cnt, 1, 1],
            [256, 1, 1],
            &PGlLmHeadSample2 {
                out_tok: sb + scratch::SCALAR_OUT_TOK,
                in_vals: sb + scratch::SAMPLE_VALS,
                in_ids: sb + scratch::SAMPLE_IDS,
                sample_cnt_ptr: if is_mb { batch_ptr } else { sb + scratch::SCALAR_SAMPLE_CNT },
                grid_x: LM_HEAD_GRID,
                _pad: 0,
            },
            true,
        )
    }

    /// Basalt Q2 16-node LM-head sampling + exact NVFP4 rescore for GA102-native B=16 Adaptive Tree.
    /// Reads the 400.8 MiB Q2 proxy ONCE for all 16 tree nodes using per-node ZE seeds (`SCALAR_TREE_SEED`)
    /// and writes exact target tokens to `SCALAR_TREE_OUT_TOK[0..15]`.
    fn record_lm_head_sample_tree16(&mut self, hdr: &GlimmerHeader) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let b16_ptr = sb + scratch::SCALAR_DF_BATCH_16;
        self.push_k(
            GlKernelId::Q2QuantX,
            [16, 1, 1],
            [256, 1, 1],
            &PGlQ2QuantX {
                q2_xi: sb + scratch::Q2_X_I8,
                q2_xd: sb + scratch::Q2_X_D,
                q2_xs: sb + scratch::Q2_X_SUM,
                q2_bad: sb + scratch::Q2_X_BAD,
                x_f32: sb + scratch::NORM_OUT,
                batch_ptr: b16_ptr,
                sample_cnt_ptr: b16_ptr,
                fixed_cnt: 16,
                is_tail: 0,
                hidden_size: HIDDEN_SIZE as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadScreen1Q2,
            [LM_HEAD_GRID, 1, 1],
            [128, 1, 1],
            &PGlLmHeadScreen1Q2 {
                cand_vals: sb + scratch::Q2_CAND_VAL,
                cand_ids: sb + scratch::Q2_CAND_ID,
                q2_xi: sb + scratch::Q2_X_I8,
                q2_xd: sb + scratch::Q2_X_D,
                q2_xs: sb + scratch::Q2_X_SUM,
                wq: self.lm_head_q2_va,
                sc: self.lm_head_q2_sc_va,
                sample_cnt_ptr: b16_ptr,
                inv_temp_ptr: sb + scratch::SCALAR_TREE_INV_TEMP,
                seed_ptr: sb + scratch::SCALAR_TREE_SEED,
                out_mult: OUTPUT_MULTIPLIER,
                softcap: LOGIT_SOFTCAP,
                fixed_cnt: 16,
                mode: 3,
                num_tiles: GL_Q2_TILES as u32,
                grid_x: LM_HEAD_GRID,
                samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadRescoreNvfp4,
            [16, 1, 1],
            [512, 1, 1],
            &PGlLmHeadRescoreNvfp4 {
                out_a: sb + scratch::SCALAR_TREE_OUT_TOK,
                out_b: 0,
                cand_vals: sb + scratch::Q2_CAND_VAL,
                cand_ids: sb + scratch::Q2_CAND_ID,
                x_f32: sb + scratch::NORM_OUT,
                w_data: wb + hdr.lm_head_data_off,
                w_scales: wb + hdr.lm_head_scale_off,
                q2_bad: sb + scratch::Q2_X_BAD,
                batch_ptr: b16_ptr,
                sample_cnt_ptr: b16_ptr,
                inv_temp_ptr: sb + scratch::SCALAR_TREE_INV_TEMP,
                seed_ptr: sb + scratch::SCALAR_TREE_SEED,
                w_s2: hdr.lm_head_s2,
                out_mult: OUTPUT_MULTIPLIER,
                softcap: LOGIT_SOFTCAP,
                flags_grid: pack_gl_rescore_flags(16, 0, 3, LM_HEAD_GRID),
                vocab_size: VOCAB_SIZE as u32,
                hidden_size: HIDDEN_SIZE as u32,
                samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
            },
            true,
        )
    }

    /// Record DFlash-2 context projection (`DF_TAPS -> fc -> hidden_norm -> 5L k/v -> FP8 ring`).
    /// Always uses dynamic per-token `x_s2` + FP32 outer scale accumulate (`QuantNvfp4` + `Nvfp4GemmN64`)
    /// so un-normed layer-49 residual outliers in `DF_TAPS` NEVER overflow FP16 accumulators!
    fn record_df_commit_ops(
        &mut self,
        hdr: &GlimmerHeader,
        batch_ptr: u64,
        pos_ptr: u64,
        max_b: u32,
        use_pf_gemm: bool,
    ) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.record_df_commit_ops_at(
            hdr,
            sb + scratch::DF_TAPS,
            sb + scratch::SCALAR_ACTIVE_SLOT,
            batch_ptr,
            pos_ptr,
            max_b,
            use_pf_gemm,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_df_commit_ops_at(
        &mut self,
        hdr: &GlimmerHeader,
        taps_va: u64,
        active_slot_ptr: u64,
        batch_ptr: u64,
        pos_ptr: u64,
        max_b: u32,
        use_pf_gemm: bool,
        first_pdl_wait: bool,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let dfh = &hdr.dflash2;
        let taps_k = (HIDDEN_SIZE * 5) as u32;

        self.push_k(
            GlKernelId::QuantNvfp4,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlQuantNvfp4 {
                out_data: sb + scratch::ACT_NVFP4_DATA,
                out_scales: sb + scratch::ACT_NVFP4_SC,
                out_s2: sb + scratch::ACT_NVFP4_S2,
                x_f32: taps_va,
                batch_ptr,
                k_in: taps_k,
                x_stride: taps_k,
                src_idx_ptr: 0,
            },
            first_pdl_wait,
        )?;
        let (fc_sk, fc_gz) = if use_pf_gemm {
            (1u32, max_b.div_ceil(16))
        } else {
            // Split-K=5 (`104 * 5 = 520` CTAs, exact 13 BK=512 blocks/CTA -> ~0.25 ms!)
            (5u32, 1u32)
        };
        self.push_k(
            GlKernelId::Nvfp4GemmN64,
            [(HIDDEN_SIZE as u32).div_ceil(64), fc_sk, fc_gz],
            [256, 1, 1],
            &PGlNvfp4Gemm {
                out_f32: sb + scratch::DF_CTX,
                x_data: sb + scratch::ACT_NVFP4_DATA,
                x_scales: sb + scratch::ACT_NVFP4_SC,
                x_s2: sb + scratch::ACT_NVFP4_S2,
                w_data: wb + dfh.fc_data,
                w_scales: wb + dfh.fc_scale,
                batch_ptr,
                n_out: HIDDEN_SIZE as u32,
                k_in: taps_k,
                w_s2: dfh.fc_s2,
                out_stride: HIDDEN_SIZE as u32,
            },
            true,
        )?;

        // In-place hidden_norm on DF_CTX (+ fused Split-K=5 reduction in decode!)
        self.push_k(
            GlKernelId::RmsNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlRmsNorm {
                out_f32: sb + scratch::DF_CTX,
                x_f32: sb + scratch::DF_CTX,
                w_f32: wb + dfh.hidden_norm,
                batch_ptr,
                hidden_size: HIDDEN_SIZE as u32,
                eps: RMS_NORM_EPS,
                split_k_cnt: fc_sk,
                split_k_stride: if fc_sk > 1 { (16 * HIDDEN_SIZE) as u32 } else { 0 },
            },
            true,
        )?;

        // For each of 5 DFlash-2 layers: project K|V (rows 4096..6144 of w_qkv) and commit to FP8 ring
        let kv_row_data_off = (DF_Q_DIM as u64) * ((HIDDEN_SIZE / 2) as u64);
        let kv_row_scale_off = (DF_Q_DIM as u64) * ((HIDDEN_SIZE / 16) as u64);
        let kv_out = (2 * DF_KV_DIM) as u32; // 2048

        for dl in 0..DF_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let ring_va = self.df_ring_va + (dl as u64) * self.df_ring_layer_bytes;
            if use_pf_gemm {
                self.push_k(
                    GlKernelId::Nvfp4GemmPf,
                    [kv_out.div_ceil(128), max_b.div_ceil(128), 1],
                    [256, 1, 1],
                    &PGlNvfp4Gemm {
                        out_f32: sb + scratch::DF_QKV,
                        x_data: sb + scratch::DF_CTX,
                        x_scales: 0,
                        x_s2: 0,
                        w_data: wb + dlo.w_qkv_data + kv_row_data_off,
                        w_scales: wb + dlo.w_qkv_scale + kv_row_scale_off,
                        batch_ptr,
                        n_out: kv_out,
                        k_in: HIDDEN_SIZE as u32,
                        w_s2: dlo.w_qkv_s2,
                        out_stride: kv_out,
                    },
                    true,
                )?;
            } else {
                // Keep DFlash-2 KV ring commit exact W4A16 for maximum acceptance length!
                self.push_k(
                    GlKernelId::Nvfp4W4a16GemmB16,
                    [kv_out.div_ceil(64), 1, 1],
                    [256, 1, 1],
                    &PGlNvfp4W4a16GemmB16 {
                        out_f32: sb + scratch::DF_QKV,
                        x_f32: sb + scratch::DF_CTX,
                        w_data: wb + dlo.w_qkv_data + kv_row_data_off,
                        w_scales: wb + dlo.w_qkv_scale + kv_row_scale_off,
                        batch_ptr,
                        n_out: kv_out,
                        k_in: HIDDEN_SIZE as u32,
                        w_s2: dlo.w_qkv_s2,
                        out_stride: kv_out,
                    },
                    true,
                )?;
            }
            self.push_k(
                GlKernelId::DfQkRopeRing,
                [40, max_b, 1],
                [128, 1, 1],
                &PGlDfQkRopeRing {
                    q_rot_out: sb + scratch::DF_Q_ROT,
                    k_blk_out: sb + scratch::DF_K_BLK,
                    v_blk_out: sb + scratch::DF_V_BLK,
                    ring_layer: ring_va,
                    qkv_in: sb + scratch::DF_QKV,
                    q_norm_w: wb + dlo.q_norm,
                    k_norm_w: wb + dlo.k_norm,
                    pos_ptr,
                    batch_ptr,
                    active_slot_ptr,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    ra_len_ptr: 0,
                    commit_only: 1,
                    qkv_stride: kv_out,
                    rope_inv_step: ROPE_INV_STEP_500K,
                    eps: RMS_NORM_EPS,
                },
                true,
            )?;
        }
        Ok(())
    }

    /// Record the 5-layer DFlash-2 draft body (`DF_X` -> `DF_XN[0..16]`) using caller-supplied
    /// per-lane scalar pointers so multi-batch Phase 1 can chain all lanes in one GPU submit.
    #[allow(clippy::too_many_arguments)]
    fn record_df16_body_ops_at(
        &mut self,
        hdr: &GlimmerHeader,
        anchor_ptr: u64,
        pos_ptr: u64,
        ctx_len_ptr: u64,
        active_slot_ptr: u64,
        first_pdl_wait: bool,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let dfh = &hdr.dflash2;
        let b_df: u32 = DF_BLOCK_SIZE as u32;
        let b_df_ptr = sb + scratch::SCALAR_DF_BATCH_16;

        // 1. Initialize DF_X[0..15] from raw un-normed GPU NVFP4 embed_tokens
        self.push_k(
            GlKernelId::DfInitBlock,
            [b_df, 1, 1],
            [256, 1, 1],
            &PGlDfInitBlock {
                x_out: sb + scratch::DF_X,
                anchor_ptr,
                ra_meta_ptr: 0,
                embed_data: wb + hdr.embed_data_off,
                embed_scales: wb + hdr.embed_scale_off,
                embed_s2: hdr.embed_s2,
                mask_token_id: dfh.mask_token_id,
                hidden_size: HIDDEN_SIZE as u32,
                block_size: b_df,
            },
            first_pdl_wait,
        )?;

        // Initial layer-0 RMSNorm
        self.push_k(
            GlKernelId::RmsNorm,
            [b_df, 1, 1],
            [256, 1, 1],
            &PGlRmsNorm {
                out_f32: sb + scratch::DF_XN,
                x_f32: sb + scratch::DF_X,
                w_f32: wb + dfh.layers[0].in_norm,
                batch_ptr: b_df_ptr,
                hidden_size: HIDDEN_SIZE as u32,
                eps: RMS_NORM_EPS,
                split_k_cnt: 1,
                split_k_stride: 0,
            },
            true,
        )?;

        // 2. Five DFlash-2 layers (BF16 HMMA dynamic convs + W4A16 HMMA + bidirectional window GQA)
        for dl in 0..DF_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let ring_va = self.df_ring_va + (dl as u64) * self.df_ring_layer_bytes;

            // Attention sublayer (keep DFlash-2 attention W4A16 for maximum acceptance length!)
            self.push_k(
                GlKernelId::DfConv2ProjPre,
                [(DF_CONV_GROUPS as u32 * 4).div_ceil(16), 2, 1],
                [256, 1, 1],
                &PGlDfConv2ProjPre {
                    coeff_part: sb + scratch::DF_CONV_PART,
                    x_in: sb + scratch::DF_XN,
                    proj_bf16: wb + dlo.attn_conv_proj,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: b_df,
                },
                true,
            )?;
            const DF_X_F16_FLAG: u32 = 0x8000_0000;
            self.push_k(
                GlKernelId::DfConv2Apply,
                [b_df, 1, 1],
                [512, 1, 1],
                &PGlDfConv2Apply {
                    conv_out: sb + scratch::DF_CONV_OUT,
                    coeff_out: sb + scratch::DF_CONV_COEFF,
                    coeff_part: sb + scratch::DF_CONV_PART,
                    x_in: sb + scratch::DF_XN,
                    base_bf16: wb + dlo.attn_conv_base,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: 0,
                    out_s2: 0,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: b_df,
                    split_k_cnt: 2,
                    write_nvfp4: 2, // fused pre-scaled FP16 -> ACT_NVFP4_DATA for df_qkv!
                },
                true,
            )?;
            self.push_k(
                GlKernelId::Nvfp4W4a16GemmB16,
                [(DF_QKV_DIM as u32).div_ceil(64), 1, 1],
                [256, 1, 1],
                &PGlNvfp4W4a16GemmB16 {
                    out_f32: sb + scratch::DF_QKV,
                    x_f32: sb + scratch::ACT_NVFP4_DATA,
                    w_data: wb + dlo.w_qkv_data,
                    w_scales: wb + dlo.w_qkv_scale,
                    batch_ptr: b_df_ptr,
                    n_out: DF_QKV_DIM as u32,
                    k_in: HIDDEN_SIZE as u32,
                    w_s2: dlo.w_qkv_s2,
                    out_stride: (DF_QKV_DIM as u32) | DF_X_F16_FLAG,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfQkRopeRing,
                [40, b_df, 1],
                [128, 1, 1],
                &PGlDfQkRopeRing {
                    q_rot_out: sb + scratch::DF_Q_ROT,
                    k_blk_out: sb + scratch::DF_K_BLK,
                    v_blk_out: sb + scratch::DF_V_BLK,
                    ring_layer: ring_va,
                    qkv_in: sb + scratch::DF_QKV,
                    q_norm_w: wb + dlo.q_norm,
                    k_norm_w: wb + dlo.k_norm,
                    pos_ptr,
                    batch_ptr: b_df_ptr,
                    active_slot_ptr,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    ra_len_ptr: 0,
                    commit_only: 0,
                    qkv_stride: DF_QKV_DIM as u32,
                    rope_inv_step: ROPE_INV_STEP_500K,
                    eps: RMS_NORM_EPS,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfWindowGqa,
                [DF_Q_HEADS as u32, 1, 1],
                [256, 1, 1],
                &PGlDfWindowGqa {
                    attn_out: sb + scratch::DF_ATTN_OUT,
                    q_rot: sb + scratch::DF_Q_ROT,
                    k_blk: sb + scratch::DF_K_BLK,
                    v_blk: sb + scratch::DF_V_BLK,
                    ring_layer: ring_va,
                    ctx_len_ptr,
                    active_slot_ptr,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    ra_kv_layer: 0,
                    ra_len_ptr: 0,
                    block_size: b_df,
                    _pad: 1, // emit pre-scaled FP16 directly into DF_ATTN_OUT for df_o!
                },
                true,
            )?;
            self.push_k(
                GlKernelId::Nvfp4W4a16GemmB16,
                [(HIDDEN_SIZE as u32).div_ceil(64), 3, 1],
                [256, 1, 1],
                &PGlNvfp4W4a16GemmB16 {
                    out_f32: sb + scratch::DELTA,
                    x_f32: sb + scratch::DF_ATTN_OUT,
                    w_data: wb + dlo.w_o_data,
                    w_scales: wb + dlo.w_o_scale,
                    batch_ptr: b_df_ptr,
                    n_out: HIDDEN_SIZE as u32,
                    k_in: DF_Q_DIM as u32,
                    w_s2: dlo.w_o_s2,
                    out_stride: (HIDDEN_SIZE as u32) | DF_X_F16_FLAG,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfConv2PostAddNorm,
                [b_df, 1, 1],
                [512, 1, 1],
                &PGlDfConv2PostAddNorm {
                    res_inout: sb + scratch::DF_X,
                    h_out: sb + scratch::DF_XN,
                    sub_in: sb + scratch::DELTA,
                    coeff_in: sb + scratch::DF_CONV_COEFF,
                    base_bf16: wb + dlo.attn_conv_base,
                    norm_w: wb + dlo.post_attn_norm,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: b_df,
                    eps: RMS_NORM_EPS,
                    write_h_out: 1,
                    split_k_cnt: 3,
                    split_k_stride: b_df * (HIDDEN_SIZE as u32),
                },
                true,
            )?;

            // MLP sublayer
            self.push_k(
                GlKernelId::DfConv2ProjPre,
                [(DF_CONV_GROUPS as u32 * 4).div_ceil(16), 2, 1],
                [256, 1, 1],
                &PGlDfConv2ProjPre {
                    coeff_part: sb + scratch::DF_CONV_PART,
                    x_in: sb + scratch::DF_XN,
                    proj_bf16: wb + dlo.mlp_conv_proj,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: b_df,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfConv2Apply,
                [b_df, 1, 1],
                [512, 1, 1],
                &PGlDfConv2Apply {
                    conv_out: sb + scratch::DF_CONV_OUT,
                    coeff_out: sb + scratch::DF_CONV_COEFF,
                    coeff_part: sb + scratch::DF_CONV_PART,
                    x_in: sb + scratch::DF_XN,
                    base_bf16: wb + dlo.mlp_conv_base,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: b_df,
                    split_k_cnt: 2,
                    write_nvfp4: 2, // fused pre-scaled FP16 -> ACT_NVFP4_DATA for df_gu!
                },
                true,
            )?;
            // GA102 sm_86: DFlash-2 MLP via fused x_f16 W4A16 HMMA.16816!
            self.push_k(
                GlKernelId::Nvfp4W4a16GemmB16,
                [(GATE_UP_DIM as u32).div_ceil(64), 1, 1],
                [256, 1, 1],
                &PGlNvfp4W4a16GemmB16 {
                    out_f32: sb + scratch::DF_GATE_UP,
                    x_f32: sb + scratch::ACT_NVFP4_DATA,
                    w_data: wb + dlo.w_gu_data,
                    w_scales: wb + dlo.w_gu_scale,
                    batch_ptr: b_df_ptr,
                    n_out: GATE_UP_DIM as u32,
                    k_in: HIDDEN_SIZE as u32,
                    w_s2: dlo.w_gu_s2,
                    out_stride: (GATE_UP_DIM as u32) | DF_X_F16_FLAG,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::SwigluQuantNvfp4,
                [b_df, 4, 1],
                [256, 1, 1],
                &PGlSwigluQuantNvfp4 {
                    out_f32: sb + scratch::DF_FFN_ACT,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    gate_up_f32: sb + scratch::DF_GATE_UP,
                    batch_ptr: b_df_ptr,
                    inter_size: INTERMEDIATE_SIZE as u32,
                    write_nvfp4: 2, // fused pre-scaled FP16 -> ACT_NVFP4_DATA for df_down!
                },
                true,
            )?;
            self.push_k(
                GlKernelId::Nvfp4W4a16GemmB16,
                [(HIDDEN_SIZE as u32).div_ceil(64), 3, 1],
                [256, 1, 1],
                &PGlNvfp4W4a16GemmB16 {
                    out_f32: sb + scratch::DELTA,
                    x_f32: sb + scratch::ACT_NVFP4_DATA,
                    w_data: wb + dlo.w_down_data,
                    w_scales: wb + dlo.w_down_scale,
                    batch_ptr: b_df_ptr,
                    n_out: HIDDEN_SIZE as u32,
                    k_in: INTERMEDIATE_SIZE as u32,
                    w_s2: dlo.w_down_s2,
                    out_stride: (HIDDEN_SIZE as u32) | DF_X_F16_FLAG,
                },
                true,
            )?;
            let next_norm = if dl + 1 < DF_NUM_LAYERS {
                wb + dfh.layers[dl + 1].in_norm
            } else {
                wb + dfh.final_norm
            };
            self.push_k(
                GlKernelId::DfConv2PostAddNorm,
                [b_df, 1, 1],
                [512, 1, 1],
                &PGlDfConv2PostAddNorm {
                    res_inout: sb + scratch::DF_X,
                    h_out: sb + scratch::DF_XN,
                    sub_in: sb + scratch::DELTA,
                    coeff_in: sb + scratch::DF_CONV_COEFF,
                    base_bf16: wb + dlo.mlp_conv_base,
                    norm_w: next_norm,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: b_df,
                    eps: RMS_NORM_EPS,
                    write_h_out: 1,
                    split_k_cnt: 3,
                    split_k_stride: b_df * (HIDDEN_SIZE as u32),
                },
                true,
            )?;
        }
        Ok(())
    }

    /// Record the 5-layer DFlash-2 draft (`B_df = 16`, exact GA102 ridge point!) + Q2 top-16
    /// + CandidateSelector Bayes-Optimal `B=16` Adaptive Tree (with Host Suffix Grafting) or linear walk.
    fn record_df16_draft_ops(&mut self, hdr: &GlimmerHeader, use_tree: bool) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let dfh = &hdr.dflash2;
        self.record_df16_body_ops_at(
            hdr,
            sb + scratch::SCALAR_DF_ANCHOR,
            sb + scratch::SCALAR_POS,
            sb + scratch::SCALAR_DF_CTX_LEN,
            sb + scratch::SCALAR_ACTIVE_SLOT,
            true,
        )?;

        // 3. Full-vocab top-16 (Basalt Q2 proxy + 100% exact NVFP4 rescore) + CandidateSelector
        let df_xn_slots = sb + scratch::DF_XN + (HIDDEN_SIZE as u64) * 4;
        if self.lm_head_q2_va != 0 {
            self.push_k(
                GlKernelId::Q2QuantX,
                [DF_NUM_DRAFTS as u32, 1, 1],
                [256, 1, 1],
                &PGlQ2QuantX {
                    q2_xi: sb + scratch::Q2_X_I8,
                    q2_xd: sb + scratch::Q2_X_D,
                    q2_xs: sb + scratch::Q2_X_SUM,
                    q2_bad: sb + scratch::Q2_X_BAD,
                    x_f32: df_xn_slots,
                    batch_ptr: 0,
                    sample_cnt_ptr: 0,
                    fixed_cnt: DF_NUM_DRAFTS as u32,
                    is_tail: 0,
                    hidden_size: HIDDEN_SIZE as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::LmHeadScreen1Q2,
                [LM_HEAD_GRID, 1, 1],
                [128, 1, 1],
                &PGlLmHeadScreen1Q2 {
                    cand_vals: sb + scratch::Q2_CAND_VAL,
                    cand_ids: sb + scratch::Q2_CAND_ID,
                    q2_xi: sb + scratch::Q2_X_I8,
                    q2_xd: sb + scratch::Q2_X_D,
                    q2_xs: sb + scratch::Q2_X_SUM,
                    wq: self.lm_head_q2_va,
                    sc: self.lm_head_q2_sc_va,
                    sample_cnt_ptr: 0,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    // DFlash-2 norm.weight (rms=0.50) already folds target OUTPUT_MULTIPLIER (3.04*0.196=0.60).
                    out_mult: 1.0,
                    softcap: 0.0,
                    fixed_cnt: DF_NUM_DRAFTS as u32,
                    mode: 2,
                    num_tiles: GL_Q2_TILES as u32,
                    grid_x: LM_HEAD_GRID,
                    samp_cfg_ptr: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::LmHeadRescoreNvfp4,
                [DF_NUM_DRAFTS as u32, 1, 1],
                [512, 1, 1],
                &PGlLmHeadRescoreNvfp4 {
                    out_a: sb + scratch::DF_CAND_VAL,
                    out_b: sb + scratch::DF_CAND_ID,
                    cand_vals: sb + scratch::Q2_CAND_VAL,
                    cand_ids: sb + scratch::Q2_CAND_ID,
                    x_f32: df_xn_slots,
                    w_data: wb + hdr.lm_head_data_off,
                    w_scales: wb + hdr.lm_head_scale_off,
                    q2_bad: sb + scratch::Q2_X_BAD,
                    batch_ptr: 0,
                    sample_cnt_ptr: 0,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    w_s2: hdr.lm_head_s2,
                    out_mult: 1.0,
                    softcap: 0.0,
                    flags_grid: pack_gl_rescore_flags(DF_NUM_DRAFTS as u32, 0, 2, LM_HEAD_GRID),
                    vocab_size: VOCAB_SIZE as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    samp_cfg_ptr: 0,
                },
                true,
            )?;
        } else {
            self.push_k(
                GlKernelId::DfTop16Stage1Nvfp4,
                [LM_HEAD_GRID, 1, 1],
                [256, 1, 1],
                &PGlDfTop16Stage1 {
                    out_vals: sb + scratch::DF_TOP16_STAGE1_VAL,
                    out_ids: sb + scratch::DF_TOP16_STAGE1_ID,
                    x_f32: df_xn_slots,
                    w_data: wb + hdr.lm_head_data_off,
                    w_scales: wb + hdr.lm_head_scale_off,
                    w_s2: hdr.lm_head_s2,
                    out_mult: 1.0,
                    softcap: 0.0,
                    vocab_size: VOCAB_SIZE as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    num_slots: DF_NUM_DRAFTS as u32,
                    grid_x: LM_HEAD_GRID,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfTop16Stage2,
                [DF_NUM_DRAFTS as u32, 1, 1],
                [256, 1, 1],
                &PGlDfTop16Stage2 {
                    out_vals: sb + scratch::DF_CAND_VAL,
                    out_ids: sb + scratch::DF_CAND_ID,
                    in_vals: sb + scratch::DF_TOP16_STAGE1_VAL,
                    in_ids: sb + scratch::DF_TOP16_STAGE1_ID,
                    num_slots: DF_NUM_DRAFTS as u32,
                    grid_x: LM_HEAD_GRID,
                },
                true,
            )?;
        }
        // Baseline CandidateSelector (slots 0..14)
        self.push_k(
            GlKernelId::DfHiddenProjBf16,
            [(DF_SEL_RANK as u32).div_ceil(8), 1, 1],
            [256, 1, 1],
            &PGlDfHiddenProjBf16 {
                out_f32: sb + scratch::DF_SEL_H,
                x_f32: df_xn_slots,
                w_bf16: wb + dfh.sel_hidden_proj,
                num_slots: DF_NUM_DRAFTS as u32,
                hidden_size: HIDDEN_SIZE as u32,
                rank: DF_SEL_RANK as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::DfPairScores,
            [DF_NUM_DRAFTS as u32, 16, 1],
            [256, 1, 1],
            &PGlDfPairScores {
                scores_out: sb + scratch::DF_PAIR_SCORES,
                cand_vals: sb + scratch::DF_CAND_VAL,
                cand_ids: sb + scratch::DF_CAND_ID,
                sel_h: sb + scratch::DF_SEL_H,
                pred_cb_bf16: wb + dfh.sel_pred_codebook,
                succ_cb_bf16: wb + dfh.sel_succ_codebook,
                anchor_ptr: sb + scratch::SCALAR_DF_ANCHOR,
                num_slots: DF_NUM_DRAFTS as u32,
                rank: DF_SEL_RANK as u32,
            },
            true,
        )?;
        if use_tree {
            // GA102-native B=16 Bayes-Optimal Adaptive Tree + Host Suffix Grafting!
            self.push_k(
                GlKernelId::DfTreeBuild,
                [1, 1, 1],
                [32, 1, 1],
                &PGlDfTreeBuild {
                    tree_tok: sb + scratch::SCALAR_TREE_TOK,
                    tree_parent: sb + scratch::SCALAR_TREE_PARENT,
                    tree_depth: sb + scratch::SCALAR_TREE_DEPTH,
                    tree_anc_mask: sb + scratch::SCALAR_TREE_ANC_MASK,
                    tree_seed: sb + scratch::SCALAR_TREE_SEED,
                    tree_inv_temp: sb + scratch::SCALAR_TREE_INV_TEMP,
                    scores_in: sb + scratch::DF_PAIR_SCORES,
                    cand_ids: sb + scratch::DF_CAND_ID,
                    anchor_ptr: sb + scratch::SCALAR_DF_ANCHOR,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    ra_meta_ptr: 0,
                    suffix_meta_ptr: sb + scratch::SCALAR_SUFFIX_LEN,
                    out_mult: 1.0,
                    softcap: 0.0,
                    num_slots: DF_NUM_DRAFTS as u32,
                    _pad: 16, // tree_cap = 16 (GA102 W4A16 ridge point!)
                    samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
                },
                true,
            )?;
        } else {
            self.push_k(
                GlKernelId::DfSelectWalk,
                [1, 1, 1],
                [32, 1, 1],
                &PGlDfSelectWalk {
                    draft_ids_out: sb + scratch::SCALAR_DRAFT_IDS,
                    scores_in: sb + scratch::DF_PAIR_SCORES,
                    cand_ids: sb + scratch::DF_CAND_ID,
                    anchor_ptr: sb + scratch::SCALAR_DF_ANCHOR,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    out_mult: 1.0,
                    softcap: 0.0,
                    num_slots: DF_NUM_DRAFTS as u32,
                    lane_idx: 0,
                    samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
                    dvl_hdr_ptr: 0,
                },
                true,
            )?;
        }
        Ok(())
    }

    /// Record the post-verify LM-head sampling (16 tokens at NORM_OUT[0..16]) + on-GPU accept + DFlash-2 ring commit.
    fn record_df16_tail_ops(&mut self, hdr: &GlimmerHeader) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        let b16_ptr = sb + scratch::SCALAR_DF_BATCH_16;
        self.record_lm_head_sample(hdr, b16_ptr, DF_BLOCK_SIZE as u32, false)?;
        self.push_k(
            GlKernelId::DfCheckAccept,
            [1, 1, 1],
            [32, 1, 1],
            &PGlDfCheckAccept {
                draft_ids: sb + scratch::SCALAR_DRAFT_IDS,
                target_out_tok: sb + scratch::SCALAR_OUT_TOK,
                pos_ptr: sb + scratch::SCALAR_POS,
                accept_out: sb + scratch::SCALAR_DF_ACCEPT,
                anchor_out: sb + scratch::SCALAR_DF_ANCHOR,
                commit_b_out: sb + scratch::SCALAR_DF_COMMIT_B,
                commit_pos_out: sb + scratch::SCALAR_DF_COMMIT_POS,
                ctx_len_inout: sb + scratch::SCALAR_DF_CTX_LEN,
                block_size: DF_BLOCK_SIZE as u32,
                _pad: 0,
            },
            true,
        )?;
        self.record_df_commit_ops(
            hdr,
            sb + scratch::SCALAR_DF_COMMIT_B,
            sb + scratch::SCALAR_DF_COMMIT_POS,
            DF_BLOCK_SIZE as u32,
            false,
        )
    }

    /// Record the full single-submit DFlash-2 spec graph:
    /// - When Basalt Q2 + tree_kv are active (default): B=32 Bilinear Lattice Draft Tree
    ///   (16-node spine + 16 optimal off-spine forks -> 1x backbone verify -> DfTreeAccept -> TreeKvCompact -> DFlash-2 commit).
    /// - Otherwise: classic linear B=16 fallback.
    fn record_df16_spec_graph(&mut self, hdr: &GlimmerHeader) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let pos_ptr = sb + scratch::SCALAR_POS;
        let use_tree = self.lm_head_q2_va != 0 && self.swa_tree_kv_va != 0;
        let start = self.begin_pdl_slice();

        if use_tree {
            let b16_ptr = sb + scratch::SCALAR_DF_BATCH_16;
            self.record_df16_draft_ops(hdr, true)?;

            // 4. Target B=16 Bayes-Optimal Adaptive Tree verify directly from SCALAR_TREE_TOK[0..15]
            self.push_k(
                GlKernelId::EmbedLookupNvfp4,
                [DF_BLOCK_SIZE as u32, 1, 1],
                [256, 1, 1],
                &PGlEmbedLookupNvfp4 {
                    out_f32: sb + scratch::RES,
                    tok_ids: sb + scratch::SCALAR_TREE_TOK,
                    w_data: wb + hdr.embed_data_off,
                    w_scales: wb + hdr.embed_scale_off,
                    batch_ptr: b16_ptr,
                    w_s2: hdr.embed_s2,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                    vocab_size: VOCAB_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(
                hdr,
                BodyKind::Verify16Tree,
                DF_BLOCK_SIZE as u32,
                b16_ptr,
                pos_ptr,
                true,
            )?;
            self.record_lm_head_sample_tree16(hdr)?;
            self.push_k(
                GlKernelId::DfTreeAccept,
                [1, 1, 1],
                [32, 1, 1],
                &PGlDfTreeAccept {
                    tree_tok: sb + scratch::SCALAR_TREE_TOK,
                    tree_parent: sb + scratch::SCALAR_TREE_PARENT,
                    target_out_tok: sb + scratch::SCALAR_TREE_OUT_TOK,
                    out_tok_emit: sb + scratch::SCALAR_TREE_EMIT_TOK,
                    accept_path: sb + scratch::SCALAR_TREE_ACCEPT_PATH,
                    pos_ptr,
                    accept_out: sb + scratch::SCALAR_DF_ACCEPT,
                    anchor_out: sb + scratch::SCALAR_DF_ANCHOR,
                    commit_b_out: sb + scratch::SCALAR_DF_COMMIT_B,
                    commit_pos_out: sb + scratch::SCALAR_DF_COMMIT_POS,
                    ctx_len_inout: sb + scratch::SCALAR_DF_CTX_LEN,
                    ra_meta_out: 0,
                    tree_size: DF_BLOCK_SIZE as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::TreeKvCompact,
                [57, DF_BLOCK_SIZE as u32, 1],
                [256, 1, 1],
                &PGlTreeKvCompact {
                    swa_slots: self.swa_slots_va,
                    swa_tree_kv: self.swa_tree_kv_va,
                    glb_slots: self.global_slots_va,
                    glb_tree_kv: self.glb_tree_kv_va,
                    df_taps_dst: sb + scratch::DF_TAPS,
                    df_taps_src: sb + scratch::DF_TAPS + (16 * 5 * HIDDEN_SIZE * 4) as u64,
                    df_ra_taps_dst: 0,
                    ra_meta_ptr: 0,
                    accept_path: sb + scratch::SCALAR_TREE_ACCEPT_PATH,
                    accept_out: sb + scratch::SCALAR_DF_ACCEPT,
                    commit_pos_ptr: sb + scratch::SCALAR_DF_COMMIT_POS,
                    active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                    glb_slot_stride: self.global_slot_bytes,
                    glb_layer_stride: self.global_layer_bytes,
                },
                true,
            )?;
            self.record_df_commit_ops(
                hdr,
                sb + scratch::SCALAR_DF_COMMIT_B,
                sb + scratch::SCALAR_DF_COMMIT_POS,
                DF_BLOCK_SIZE as u32,
                false,
            )?;
        } else {
            let b16_ptr = sb + scratch::SCALAR_DF_BATCH_16;
            self.record_df16_draft_ops(hdr, false)?;

            // 4. Target B=16 verification directly from on-GPU SCALAR_DRAFT_IDS[0..15] (normed embeddings!)
            self.push_k(
                GlKernelId::EmbedLookupNvfp4,
                [DF_BLOCK_SIZE as u32, 1, 1],
                [256, 1, 1],
                &PGlEmbedLookupNvfp4 {
                    out_f32: sb + scratch::RES,
                    tok_ids: sb + scratch::SCALAR_DRAFT_IDS,
                    w_data: wb + hdr.embed_data_off,
                    w_scales: wb + hdr.embed_scale_off,
                    batch_ptr: b16_ptr,
                    w_s2: hdr.embed_s2,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                    vocab_size: VOCAB_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(hdr, BodyKind::Verify16, DF_BLOCK_SIZE as u32, b16_ptr, pos_ptr, true)?;
            self.record_df16_tail_ops(hdr)?;
        }

        self.end_pdl_slice(start)
    }

    /// Standalone 5-layer DFlash-2 draft graph (used per lane before batched 52L multi-slot verify).
    fn record_df16_draft_graph(&mut self, hdr: &GlimmerHeader) -> Result<GraphSlice, ExecError> {
        let start = self.begin_pdl_slice();
        self.record_df16_draft_ops(hdr, false)?;
        self.end_pdl_slice(start)
    }

    /// Batched 52-layer target verification across `B = L*16` tokens (`L = 2` via `MbVerify16B32`
    /// `W4A16` `BN=64, BK=256`, or `L = 3..4` via `MbVerify16` `BM=64xBN=64` 4-CTA/SM GEMM).
    /// Reads draft token IDs directly from `SCALAR_MB_DRAFT_IDS` so Phase 1 -> 2 -> 3a chain in 1 submit.
    fn record_mb_verify16_graph(
        &mut self,
        hdr: &GlimmerHeader,
        b32_only: bool,
    ) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let b_ptr = sb + scratch::SCALAR_BATCH;
        let pos_ptr = sb + scratch::SCALAR_POS;
        let max_b = if b32_only {
            (2 * DF_BLOCK_SIZE) as u32
        } else {
            (GL_MB_DF16_MAX_LANES * DF_BLOCK_SIZE) as u32
        };
        let body_kind = if b32_only {
            BodyKind::MbVerify16B32
        } else {
            BodyKind::MbVerify16
        };
        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::EmbedLookupNvfp4,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlEmbedLookupNvfp4 {
                out_f32: sb + scratch::RES,
                tok_ids: sb + scratch::SCALAR_MB_DRAFT_IDS,
                w_data: wb + hdr.embed_data_off,
                w_scales: wb + hdr.embed_scale_off,
                batch_ptr: b_ptr,
                w_s2: hdr.embed_s2,
                apply_norm: 1,
                hidden_size: HIDDEN_SIZE as u32,
                vocab_size: VOCAB_SIZE as u32,
            },
            true,
        )?;
        self.record_target_layers(hdr, body_kind, max_b, b_ptr, pos_ptr, true)?;
        self.end_pdl_slice(start)
    }

    /// Hybrid Prefill + Multi-Batch DFlash-2 52-layer body (`B = D + P <= 384`):
    /// embeds `D <= 32` decode draft tokens into `RES[0..D]` and converts `P` staged prefill
    /// embeddings into `RES[D..D+P]`, then runs all 52 layers of `Nvfp4GemmPf` across `D + P`
    /// rows (zero extra GEMM M-tiles at `B <= 384`) with split decode/prefill attention.
    fn record_hybrid_pf_dec_graph(&mut self, hdr: &GlimmerHeader) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let max_b: u32 = 384;
        let b_ptr = sb + scratch::SCALAR_BATCH;
        let pos_ptr = sb + scratch::SCALAR_POS;
        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::EmbedLookupNvfp4,
            [32, 1, 1],
            [256, 1, 1],
            &PGlEmbedLookupNvfp4 {
                out_f32: sb + scratch::RES,
                tok_ids: sb + scratch::SCALAR_MB_DRAFT_IDS,
                w_data: wb + hdr.embed_data_off,
                w_scales: wb + hdr.embed_scale_off,
                batch_ptr: sb + scratch::SCALAR_MB_DVL_HDR,
                w_s2: hdr.embed_s2,
                apply_norm: 1,
                hidden_size: HIDDEN_SIZE as u32,
                vocab_size: VOCAB_SIZE as u32,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::Bf16ToF32Norm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlBf16ToF32Norm {
                out_f32: sb + scratch::RES,
                in_bf16: sb + scratch::EMBED_BF16,
                batch_ptr: sb + scratch::SCALAR_HYB_PF_HDR,
                apply_norm: 3, // bit 0: RMSNorm, bit 1: add `batch_ptr[1]` (D) row offset to out_f32
                hidden_size: HIDDEN_SIZE as u32,
            },
            true,
        )?;
        self.record_target_layers(hdr, BodyKind::HybridPfDec, max_b, b_ptr, pos_ptr, true)?;
        self.end_pdl_slice(start)
    }

    /// Standalone post-verify tail graph: LM-head sampling + DfCheckAccept + DFlash-2 ring commit on `NORM_OUT[0..16]` & `DF_TAPS[0..16]`.
    fn record_df16_tail_commit_graph(&mut self, hdr: &GlimmerHeader) -> Result<GraphSlice, ExecError> {
        let start = self.begin_pdl_slice();
        self.record_df16_tail_ops(hdr)?;
        self.end_pdl_slice(start)
    }

    /// GPU-to-GPU copy of lane `lane_idx` (`1..=3`) slices of `NORM_OUT` (416 KiB) and `DF_TAPS` (2.03 MiB) to offset 0.
    fn record_mb_lane_copy_graph(&mut self, lane_idx: usize) -> Result<GraphSlice, ExecError> {
        let sb = self.scratch_va;
        let norm_u32 = (DF_BLOCK_SIZE * HIDDEN_SIZE) as u64;
        let norm_bytes = norm_u32 * 4;
        let taps_u32 = (DF_BLOCK_SIZE * 5 * HIDDEN_SIZE) as u64;
        let taps_bytes = taps_u32 * 4;
        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::KvCopy,
            [(norm_u32.div_ceil(1024) as u32).min(1024), 1, 1],
            [256, 1, 1],
            &PGlKvCopy {
                dst: sb + scratch::NORM_OUT,
                src: sb + scratch::NORM_OUT + (lane_idx as u64) * norm_bytes,
                num_u32: norm_u32,
            },
            false,
        )?;
        self.push_k(
            GlKernelId::KvCopy,
            [(taps_u32.div_ceil(1024) as u32).min(1024), 1, 1],
            [256, 1, 1],
            &PGlKvCopy {
                dst: sb + scratch::DF_TAPS,
                src: sb + scratch::DF_TAPS + (lane_idx as u64) * taps_bytes,
                num_u32: taps_u32,
            },
            false,
        )?;
        self.end_pdl_slice(start)
    }

    /// Single-pass 64-row Basalt Q2 LM-head + exact NVFP4 rescore for all L=2..4 MB-DF16 lanes
    /// (`32`, `48`, or `64` verified tokens), reading the 420 MiB Q2 matrix ONCE (`mode = 4`).
    fn record_mb_lm_all_graph(&mut self, hdr: &GlimmerHeader) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let scnt_ptr = sb + scratch::SCALAR_MB_DVL_HDR;
        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::Q2QuantX,
            [64, 1, 1],
            [256, 1, 1],
            &PGlQ2QuantX {
                q2_xi: sb + scratch::Q2_X64_I8,
                q2_xd: sb + scratch::Q2_X64_D,
                q2_xs: sb + scratch::Q2_X64_SUM,
                q2_bad: sb + scratch::Q2_X64_BAD,
                x_f32: sb + scratch::NORM_OUT,
                batch_ptr: 0,
                sample_cnt_ptr: scnt_ptr,
                fixed_cnt: 0,
                is_tail: 0,
                hidden_size: HIDDEN_SIZE as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadScreen1Q2,
            [LM_HEAD_GRID, 1, 1],
            [128, 1, 1],
            &PGlLmHeadScreen1Q2 {
                cand_vals: sb + scratch::Q2_CAND64_VAL,
                cand_ids: sb + scratch::Q2_CAND64_ID,
                q2_xi: sb + scratch::Q2_X64_I8,
                q2_xd: sb + scratch::Q2_X64_D,
                q2_xs: sb + scratch::Q2_X64_SUM,
                wq: self.lm_head_q2_va,
                sc: self.lm_head_q2_sc_va,
                sample_cnt_ptr: scnt_ptr,
                inv_temp_ptr: sb + scratch::SCALAR_SLOT_INV_TEMP,
                seed_ptr: sb + scratch::SCALAR_SLOT_SEED,
                out_mult: OUTPUT_MULTIPLIER,
                softcap: LOGIT_SOFTCAP,
                fixed_cnt: 0,
                mode: 4,
                num_tiles: GL_Q2_TILES as u32,
                grid_x: LM_HEAD_GRID,
                samp_cfg_ptr: sb + scratch::SCALAR_SLOT_SAMP_CFG,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadRescoreNvfp4,
            [64, 1, 1],
            [512, 1, 1],
            &PGlLmHeadRescoreNvfp4 {
                out_a: sb + scratch::SCALAR_MB_OUT_TOK,
                out_b: 0,
                cand_vals: sb + scratch::Q2_CAND64_VAL,
                cand_ids: sb + scratch::Q2_CAND64_ID,
                x_f32: sb + scratch::NORM_OUT,
                w_data: wb + hdr.lm_head_data_off,
                w_scales: wb + hdr.lm_head_scale_off,
                q2_bad: sb + scratch::Q2_X64_BAD,
                batch_ptr: 0,
                sample_cnt_ptr: scnt_ptr,
                inv_temp_ptr: sb + scratch::SCALAR_SLOT_INV_TEMP,
                seed_ptr: sb + scratch::SCALAR_SLOT_SEED,
                w_s2: hdr.lm_head_s2,
                out_mult: OUTPUT_MULTIPLIER,
                softcap: LOGIT_SOFTCAP,
                flags_grid: pack_gl_rescore_flags(0, 0, 4, LM_HEAD_GRID),
                vocab_size: VOCAB_SIZE as u32,
                hidden_size: HIDDEN_SIZE as u32,
                samp_cfg_ptr: sb + scratch::SCALAR_SLOT_SAMP_CFG,
            },
            true,
        )?;
        self.end_pdl_slice(start)
    }

    /// Direct per-lane DFlash-2 commit slice reading `DF_TAPS[lane_idx]` in-place (zero `KvCopy`)
    /// so all active MB-DF16 lanes commit in a single chained GPU submit.
    fn record_mb_df_commit_graph(
        &mut self,
        hdr: &GlimmerHeader,
        lane_idx: usize,
    ) -> Result<GraphSlice, ExecError> {
        let sb = self.scratch_va;
        let taps_bytes = (DF_BLOCK_SIZE * 5 * HIDDEN_SIZE * 4) as u64;
        let off = (lane_idx as u64) * 4;
        let start = self.begin_pdl_slice();
        self.record_df_commit_ops_at(
            hdr,
            sb + scratch::DF_TAPS + (lane_idx as u64) * taps_bytes,
            sb + scratch::SCALAR_MB_COMMIT_SLOT + off,
            sb + scratch::SCALAR_MB_COMMIT_B + off,
            sb + scratch::SCALAR_MB_COMMIT_POS + off,
            DF_BLOCK_SIZE as u32,
            false,
            true,
        )?;
        self.end_pdl_slice(start)
    }

    /// Batched 5L DFlash-2 draft body for `n_lanes` (`2` -> `B=32` W4A16, `4` -> `B=48..64` `Mb64`),
    /// reading the entire 1.28 GiB 5L draft weights ONCE across all lanes and compacting the
    /// `15 * n_lanes` final-normed draft hidden states contiguously into `RES[0..15*n_lanes]`.
    fn record_mb_df_body_batched_graph(
        &mut self,
        hdr: &GlimmerHeader,
        n_lanes: usize,
    ) -> Result<GraphSlice, ExecError> {
        const DF_X_F16_FLAG: u32 = 0x8000_0000;
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let dfh = &hdr.dflash2;
        let max_b = (n_lanes * DF_BLOCK_SIZE) as u32;
        let batch_ptr = sb + scratch::SCALAR_MB_DF_BODY_B;
        let x_buf = sb + scratch::RES;
        let xn_buf = sb + scratch::NORM_OUT;
        let use_mb64 = n_lanes > 2;

        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::DfInitBlock,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlDfInitBlock {
                x_out: x_buf,
                anchor_ptr: sb + scratch::SCALAR_MB_DF_ANCHOR,
                ra_meta_ptr: 0,
                embed_data: wb + hdr.embed_data_off,
                embed_scales: wb + hdr.embed_scale_off,
                embed_s2: hdr.embed_s2,
                mask_token_id: dfh.mask_token_id,
                hidden_size: HIDDEN_SIZE as u32,
                block_size: max_b,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::RmsNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlRmsNorm {
                out_f32: xn_buf,
                x_f32: x_buf,
                w_f32: wb + dfh.layers[0].in_norm,
                batch_ptr,
                hidden_size: HIDDEN_SIZE as u32,
                eps: RMS_NORM_EPS,
                split_k_cnt: 1,
                split_k_stride: 0,
            },
            true,
        )?;

        for dl in 0..DF_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let ring_va = self.df_ring_va + (dl as u64) * self.df_ring_layer_bytes;

            // Attention sublayer (single-pass 1x conv_proj + pre-scaled FP16 -> single-pass W4A16/Mb64 GEMM!)
            self.push_k(
                GlKernelId::DfConv2ProjPre,
                [(DF_CONV_GROUPS as u32 * 4).div_ceil(16), 2, 1],
                [256, 1, 1],
                &PGlDfConv2ProjPre {
                    coeff_part: sb + scratch::MB_DF_CONV_PART,
                    x_in: xn_buf,
                    proj_bf16: wb + dlo.attn_conv_proj,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: max_b,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfConv2Apply,
                [max_b, 1, 1],
                [512, 1, 1],
                &PGlDfConv2Apply {
                    conv_out: sb + scratch::MB_DF_CONV_OUT,
                    coeff_out: sb + scratch::MB_DF_CONV_COEFF,
                    coeff_part: sb + scratch::MB_DF_CONV_PART,
                    x_in: xn_buf,
                    base_bf16: wb + dlo.attn_conv_base,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: 0,
                    out_s2: 0,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: max_b,
                    split_k_cnt: 2,
                    write_nvfp4: 2,
                },
                true,
            )?;
            if use_mb64 {
                self.push_k(
                    GlKernelId::Nvfp4GemmMb64,
                    [(DF_QKV_DIM as u32).div_ceil(64), 1, 1],
                    [128, 1, 1],
                    &PGlNvfp4Gemm {
                        out_f32: sb + scratch::DF_QKV,
                        x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: 0,
                        x_s2: 0,
                        w_data: wb + dlo.w_qkv_data,
                        w_scales: wb + dlo.w_qkv_scale,
                        batch_ptr,
                        n_out: DF_QKV_DIM as u32,
                        k_in: HIDDEN_SIZE as u32,
                        w_s2: dlo.w_qkv_s2,
                        out_stride: (DF_QKV_DIM as u32) | DF_X_F16_FLAG,
                    },
                    true,
                )?;
            } else {
                self.push_k(
                    GlKernelId::Nvfp4W4a16GemmB16,
                    [(DF_QKV_DIM as u32).div_ceil(64), 1, 1],
                    [256, 1, 1],
                    &PGlNvfp4W4a16GemmB16 {
                        out_f32: sb + scratch::DF_QKV,
                        x_f32: sb + scratch::ACT_NVFP4_DATA,
                        w_data: wb + dlo.w_qkv_data,
                        w_scales: wb + dlo.w_qkv_scale,
                        batch_ptr,
                        n_out: DF_QKV_DIM as u32,
                        k_in: HIDDEN_SIZE as u32,
                        w_s2: dlo.w_qkv_s2,
                        out_stride: (DF_QKV_DIM as u32) | DF_X_F16_FLAG,
                    },
                    true,
                )?;
            }
            self.push_k(
                GlKernelId::DfQkRopeRing,
                [40, max_b, 1],
                [128, 1, 1],
                &PGlDfQkRopeRing {
                    q_rot_out: sb + scratch::Q_ROT,
                    k_blk_out: sb + scratch::MB_DF_K_BLK,
                    v_blk_out: sb + scratch::MB_DF_V_BLK,
                    ring_layer: ring_va,
                    qkv_in: sb + scratch::DF_QKV,
                    q_norm_w: wb + dlo.q_norm,
                    k_norm_w: wb + dlo.k_norm,
                    pos_ptr: sb + scratch::SCALAR_MB_DF_POS,
                    batch_ptr,
                    active_slot_ptr: sb + scratch::SCALAR_MB_DF_SLOT,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    ra_len_ptr: 0,
                    commit_only: 0,
                    qkv_stride: DF_QKV_DIM as u32,
                    rope_inv_step: ROPE_INV_STEP_500K,
                    eps: RMS_NORM_EPS,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfWindowGqa,
                [DF_Q_HEADS as u32, n_lanes as u32, 1],
                [256, 1, 1],
                &PGlDfWindowGqa {
                    attn_out: sb + scratch::ATTN_OUT,
                    q_rot: sb + scratch::Q_ROT,
                    k_blk: sb + scratch::MB_DF_K_BLK,
                    v_blk: sb + scratch::MB_DF_V_BLK,
                    ring_layer: ring_va,
                    ctx_len_ptr: sb + scratch::SCALAR_MB_DF_POS,
                    active_slot_ptr: sb + scratch::SCALAR_MB_DF_SLOT,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    ra_kv_layer: 0,
                    ra_len_ptr: 0,
                    block_size: DF_BLOCK_SIZE as u32,
                    _pad: 1, // emit pre-scaled FP16 directly into ATTN_OUT!
                },
                true,
            )?;
            if use_mb64 {
                self.push_k(
                    GlKernelId::Nvfp4GemmMb64,
                    [(HIDDEN_SIZE as u32).div_ceil(64), 1, 3],
                    [128, 1, 1],
                    &PGlNvfp4Gemm {
                        out_f32: sb + scratch::DELTA,
                        x_data: sb + scratch::ATTN_OUT,
                        x_scales: 0,
                        x_s2: 0,
                        w_data: wb + dlo.w_o_data,
                        w_scales: wb + dlo.w_o_scale,
                        batch_ptr,
                        n_out: HIDDEN_SIZE as u32,
                        k_in: DF_Q_DIM as u32,
                        w_s2: dlo.w_o_s2,
                        out_stride: (HIDDEN_SIZE as u32) | DF_X_F16_FLAG,
                    },
                    true,
                )?;
            } else {
                self.push_k(
                    GlKernelId::Nvfp4W4a16GemmB16,
                    [(HIDDEN_SIZE as u32).div_ceil(64), 3, 1],
                    [256, 1, 1],
                    &PGlNvfp4W4a16GemmB16 {
                        out_f32: sb + scratch::DELTA,
                        x_f32: sb + scratch::ATTN_OUT,
                        w_data: wb + dlo.w_o_data,
                        w_scales: wb + dlo.w_o_scale,
                        batch_ptr,
                        n_out: HIDDEN_SIZE as u32,
                        k_in: DF_Q_DIM as u32,
                        w_s2: dlo.w_o_s2,
                        out_stride: (HIDDEN_SIZE as u32) | DF_X_F16_FLAG,
                    },
                    true,
                )?;
            }
            self.push_k(
                GlKernelId::DfConv2PostAddNorm,
                [max_b, 1, 1],
                [512, 1, 1],
                &PGlDfConv2PostAddNorm {
                    res_inout: x_buf,
                    h_out: xn_buf,
                    sub_in: sb + scratch::DELTA,
                    coeff_in: sb + scratch::MB_DF_CONV_COEFF,
                    base_bf16: wb + dlo.attn_conv_base,
                    norm_w: wb + dlo.post_attn_norm,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: max_b,
                    eps: RMS_NORM_EPS,
                    write_h_out: 1,
                    split_k_cnt: 3,
                    split_k_stride: max_b * (HIDDEN_SIZE as u32),
                },
                true,
            )?;

            // MLP sublayer: 1x GDDR6X weight read across all lanes (including conv_proj!)
            self.push_k(
                GlKernelId::DfConv2ProjPre,
                [(DF_CONV_GROUPS as u32 * 4).div_ceil(16), 2, 1],
                [256, 1, 1],
                &PGlDfConv2ProjPre {
                    coeff_part: sb + scratch::MB_DF_CONV_PART,
                    x_in: xn_buf,
                    proj_bf16: wb + dlo.mlp_conv_proj,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: max_b,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfConv2Apply,
                [max_b, 1, 1],
                [512, 1, 1],
                &PGlDfConv2Apply {
                    conv_out: sb + scratch::MB_DF_CONV_OUT,
                    coeff_out: sb + scratch::MB_DF_CONV_COEFF,
                    coeff_part: sb + scratch::MB_DF_CONV_PART,
                    x_in: xn_buf,
                    base_bf16: wb + dlo.mlp_conv_base,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: 0,
                    out_s2: 0,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: max_b,
                    split_k_cnt: 2,
                    write_nvfp4: 2,
                },
                true,
            )?;
            if use_mb64 {
                self.push_k(
                    GlKernelId::Nvfp4GemmMb64,
                    [(GATE_UP_DIM as u32).div_ceil(64), 1, 1],
                    [128, 1, 1],
                    &PGlNvfp4Gemm {
                        out_f32: sb + scratch::GATE_UP_OUT,
                        x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: 0,
                        x_s2: 0,
                        w_data: wb + dlo.w_gu_data,
                        w_scales: wb + dlo.w_gu_scale,
                        batch_ptr,
                        n_out: GATE_UP_DIM as u32,
                        k_in: HIDDEN_SIZE as u32,
                        w_s2: dlo.w_gu_s2,
                        out_stride: (GATE_UP_DIM as u32) | DF_X_F16_FLAG,
                    },
                    true,
                )?;
            } else {
                self.push_k(
                    GlKernelId::Nvfp4W4a16GemmB16,
                    [(GATE_UP_DIM as u32).div_ceil(64), 1, 1],
                    [256, 1, 1],
                    &PGlNvfp4W4a16GemmB16 {
                        out_f32: sb + scratch::GATE_UP_OUT,
                        x_f32: sb + scratch::ACT_NVFP4_DATA,
                        w_data: wb + dlo.w_gu_data,
                        w_scales: wb + dlo.w_gu_scale,
                        batch_ptr,
                        n_out: GATE_UP_DIM as u32,
                        k_in: HIDDEN_SIZE as u32,
                        w_s2: dlo.w_gu_s2,
                        out_stride: (GATE_UP_DIM as u32) | DF_X_F16_FLAG,
                    },
                    true,
                )?;
            }
            self.push_k(
                GlKernelId::SwigluQuantNvfp4,
                [max_b, 4, 1],
                [256, 1, 1],
                &PGlSwigluQuantNvfp4 {
                    out_f32: sb + scratch::FFN_ACT,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    gate_up_f32: sb + scratch::GATE_UP_OUT,
                    batch_ptr,
                    inter_size: INTERMEDIATE_SIZE as u32,
                    write_nvfp4: 2,
                },
                true,
            )?;
            if use_mb64 {
                self.push_k(
                    GlKernelId::Nvfp4GemmMb64,
                    [(HIDDEN_SIZE as u32).div_ceil(64), 1, 3],
                    [128, 1, 1],
                    &PGlNvfp4Gemm {
                        out_f32: sb + scratch::DELTA,
                        x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: 0,
                        x_s2: 0,
                        w_data: wb + dlo.w_down_data,
                        w_scales: wb + dlo.w_down_scale,
                        batch_ptr,
                        n_out: HIDDEN_SIZE as u32,
                        k_in: INTERMEDIATE_SIZE as u32,
                        w_s2: dlo.w_down_s2,
                        out_stride: (HIDDEN_SIZE as u32) | DF_X_F16_FLAG,
                    },
                    true,
                )?;
            } else {
                self.push_k(
                    GlKernelId::Nvfp4W4a16GemmB16,
                    [(HIDDEN_SIZE as u32).div_ceil(64), 3, 1],
                    [256, 1, 1],
                    &PGlNvfp4W4a16GemmB16 {
                        out_f32: sb + scratch::DELTA,
                        x_f32: sb + scratch::ACT_NVFP4_DATA,
                        w_data: wb + dlo.w_down_data,
                        w_scales: wb + dlo.w_down_scale,
                        batch_ptr,
                        n_out: HIDDEN_SIZE as u32,
                        k_in: INTERMEDIATE_SIZE as u32,
                        w_s2: dlo.w_down_s2,
                        out_stride: (HIDDEN_SIZE as u32) | DF_X_F16_FLAG,
                    },
                    true,
                )?;
            }
            let next_norm = if dl + 1 < DF_NUM_LAYERS {
                wb + dfh.layers[dl + 1].in_norm
            } else {
                wb + dfh.final_norm
            };
            self.push_k(
                GlKernelId::DfConv2PostAddNorm,
                [max_b, 1, 1],
                [512, 1, 1],
                &PGlDfConv2PostAddNorm {
                    res_inout: x_buf,
                    h_out: xn_buf,
                    sub_in: sb + scratch::DELTA,
                    coeff_in: sb + scratch::MB_DF_CONV_COEFF,
                    base_bf16: wb + dlo.mlp_conv_base,
                    norm_w: next_norm,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: max_b,
                    eps: RMS_NORM_EPS,
                    write_h_out: 1,
                    split_k_cnt: 3,
                    split_k_stride: max_b * (HIDDEN_SIZE as u32),
                },
                true,
            )?;
        }

        // Compact the 15 draft rows per lane (skipping anchor row 0) from NORM_OUT into RES[0..15*n_lanes]
        let num_u32 = (DF_NUM_DRAFTS * HIDDEN_SIZE) as u64;
        let dst_lane_bytes = num_u32 * 4;
        let src_lane_bytes = (DF_BLOCK_SIZE * HIDDEN_SIZE * 4) as u64;
        for li in 0..n_lanes {
            self.push_k(
                GlKernelId::KvCopy,
                [(num_u32.div_ceil(1024) as u32).min(1024), 1, 1],
                [256, 1, 1],
                &PGlKvCopy {
                    dst: x_buf + (li as u64) * dst_lane_bytes,
                    src: xn_buf + (li as u64) * src_lane_bytes + ((HIDDEN_SIZE * 4) as u64),
                    num_u32,
                },
                true,
            )?;
        }
        self.end_pdl_slice(start)
    }

    /// Single-submit on-GPU multi-lane accept + batched DFlash-2 context commit across all L=2..4 lanes:
    /// gathers accepted tap rows (`total <= 64`) as pre-scaled FP16 into `ACT_NVFP4_DATA`, reads `124.6 MiB`
    /// `dfh.fc` ONCE (`Nvfp4GemmMb64` Split-K=5) and `5x 7.67 MiB` `w_qkv[4096..6144]` ONCE (`Nvfp4GemmMb64`),
    /// then commits every token directly to its own slot's FP8 ring (`commit_only = 3`).
    fn record_mb_df_commit_all_graph(&mut self, hdr: &GlimmerHeader) -> Result<GraphSlice, ExecError> {
        const DF_X_F16_FLAG: u32 = 0x8000_0000;
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let dfh = &hdr.dflash2;
        let taps_k = (HIDDEN_SIZE * 5) as u32;
        let total_b_ptr = sb + scratch::SCALAR_MB_COMMIT_TOTAL;
        let max_b = (GL_MB_DF16_MAX_LANES * DF_BLOCK_SIZE) as u32;
        let kv_row_data_off = (DF_Q_DIM as u64) * ((HIDDEN_SIZE / 2) as u64);
        let kv_row_scale_off = (DF_Q_DIM as u64) * ((HIDDEN_SIZE / 16) as u64);
        let kv_out = (2 * DF_KV_DIM) as u32;

        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::MbDfAcceptPack,
            [1, 1, 1],
            [32, 1, 1],
            &PGlMbDfAcceptPack {
                mb_draft_ids: sb + scratch::SCALAR_MB_DRAFT_IDS,
                mb_out_tok: sb + scratch::SCALAR_MB_OUT_TOK,
                mb_df_slot: sb + scratch::SCALAR_MB_DF_SLOT,
                mb_df_pos: sb + scratch::SCALAR_MB_DF_POS,
                batch_ptr: sb + scratch::SCALAR_MB_DVL_HDR,
                mb_accept_out: sb + scratch::SCALAR_MB_COMMIT_B,
                total_commit_b_out: total_b_ptr,
                commit_src_row_out: sb + scratch::SCALAR_MB_COMMIT_SRC_ROW,
                commit_slot_out: sb + scratch::SCALAR_MB_COMMIT_SLOT_ROW,
                commit_pos_out: sb + scratch::SCALAR_MB_COMMIT_POS_ROW,
                slot0_ctx_len_inout: sb + scratch::SCALAR_DF_CTX_LEN,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::QuantNvfp4,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlQuantNvfp4 {
                out_data: sb + scratch::ACT_NVFP4_DATA,
                out_scales: 0,
                out_s2: 0,
                x_f32: sb + scratch::DF_TAPS,
                batch_ptr: total_b_ptr,
                k_in: taps_k,
                x_stride: taps_k | DF_X_F16_FLAG,
                src_idx_ptr: sb + scratch::SCALAR_MB_COMMIT_SRC_ROW,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::Nvfp4GemmMb64,
            [(HIDDEN_SIZE as u32).div_ceil(64), 1, 5],
            [128, 1, 1],
            &PGlNvfp4Gemm {
                out_f32: sb + scratch::DF_CTX,
                x_data: sb + scratch::ACT_NVFP4_DATA,
                x_scales: 0,
                x_s2: 0,
                w_data: wb + dfh.fc_data,
                w_scales: wb + dfh.fc_scale,
                batch_ptr: total_b_ptr,
                n_out: HIDDEN_SIZE as u32,
                k_in: taps_k,
                w_s2: dfh.fc_s2,
                out_stride: (HIDDEN_SIZE as u32) | DF_X_F16_FLAG,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::RmsNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlRmsNorm {
                out_f32: sb + scratch::DF_CTX,
                x_f32: sb + scratch::DF_CTX,
                w_f32: wb + dfh.hidden_norm,
                batch_ptr: total_b_ptr,
                hidden_size: HIDDEN_SIZE as u32,
                eps: RMS_NORM_EPS,
                split_k_cnt: 5,
                split_k_stride: max_b * (HIDDEN_SIZE as u32),
            },
            true,
        )?;
        for dl in 0..DF_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let ring_va = self.df_ring_va + (dl as u64) * self.df_ring_layer_bytes;
            self.push_k(
                GlKernelId::Nvfp4GemmMb64,
                [kv_out.div_ceil(64), 1, 1],
                [128, 1, 1],
                &PGlNvfp4Gemm {
                    out_f32: sb + scratch::DF_QKV,
                    x_data: sb + scratch::DF_CTX,
                    x_scales: 0,
                    x_s2: 0,
                    w_data: wb + dlo.w_qkv_data + kv_row_data_off,
                    w_scales: wb + dlo.w_qkv_scale + kv_row_scale_off,
                    batch_ptr: total_b_ptr,
                    n_out: kv_out,
                    k_in: HIDDEN_SIZE as u32,
                    w_s2: dlo.w_qkv_s2,
                    out_stride: kv_out,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfQkRopeRing,
                [40, max_b, 1],
                [128, 1, 1],
                &PGlDfQkRopeRing {
                    q_rot_out: sb + scratch::DF_Q_ROT,
                    k_blk_out: sb + scratch::DF_K_BLK,
                    v_blk_out: sb + scratch::DF_V_BLK,
                    ring_layer: ring_va,
                    qkv_in: sb + scratch::DF_QKV,
                    q_norm_w: wb + dlo.q_norm,
                    k_norm_w: wb + dlo.k_norm,
                    pos_ptr: sb + scratch::SCALAR_MB_COMMIT_POS_ROW,
                    batch_ptr: total_b_ptr,
                    active_slot_ptr: sb + scratch::SCALAR_MB_COMMIT_SLOT_ROW,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    ra_len_ptr: 0,
                    commit_only: 3,
                    qkv_stride: kv_out,
                    rope_inv_step: ROPE_INV_STEP_500K,
                    eps: RMS_NORM_EPS,
                },
                true,
            )?;
        }
        self.end_pdl_slice(start)
    }

    /// Single-pass 60-row Basalt Q2 LM-head top-16 (`mode = 2`) for all L=2..4 MB-DF16 draft lanes
    /// (`30`, `45`, or `60` tokens), reading the 420 MiB Q2 matrix ONCE and writing `MB_DF_CAND_{VAL,ID}`.
    fn record_mb_df_q2_all_graph(&mut self, hdr: &GlimmerHeader) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let scnt_ptr = sb + scratch::SCALAR_MB_DF_Q2_CNT;
        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::Q2QuantX,
            [60, 1, 1],
            [256, 1, 1],
            &PGlQ2QuantX {
                q2_xi: sb + scratch::Q2_X64_I8,
                q2_xd: sb + scratch::Q2_X64_D,
                q2_xs: sb + scratch::Q2_X64_SUM,
                q2_bad: sb + scratch::Q2_X64_BAD,
                x_f32: sb + scratch::RES,
                batch_ptr: 0,
                sample_cnt_ptr: scnt_ptr,
                fixed_cnt: 0,
                is_tail: 0,
                hidden_size: HIDDEN_SIZE as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadScreen1Q2,
            [LM_HEAD_GRID, 1, 1],
            [128, 1, 1],
            &PGlLmHeadScreen1Q2 {
                cand_vals: sb + scratch::Q2_CAND64_VAL,
                cand_ids: sb + scratch::Q2_CAND64_ID,
                q2_xi: sb + scratch::Q2_X64_I8,
                q2_xd: sb + scratch::Q2_X64_D,
                q2_xs: sb + scratch::Q2_X64_SUM,
                wq: self.lm_head_q2_va,
                sc: self.lm_head_q2_sc_va,
                sample_cnt_ptr: scnt_ptr,
                inv_temp_ptr: 0,
                seed_ptr: 0,
                out_mult: 1.0,
                softcap: 0.0,
                fixed_cnt: 0,
                mode: 2,
                num_tiles: GL_Q2_TILES as u32,
                grid_x: LM_HEAD_GRID,
                samp_cfg_ptr: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadRescoreNvfp4,
            [60, 1, 1],
            [512, 1, 1],
            &PGlLmHeadRescoreNvfp4 {
                out_a: sb + scratch::MB_DF_CAND_VAL,
                out_b: sb + scratch::MB_DF_CAND_ID,
                cand_vals: sb + scratch::Q2_CAND64_VAL,
                cand_ids: sb + scratch::Q2_CAND64_ID,
                x_f32: sb + scratch::RES,
                w_data: wb + hdr.lm_head_data_off,
                w_scales: wb + hdr.lm_head_scale_off,
                q2_bad: sb + scratch::Q2_X64_BAD,
                batch_ptr: 0,
                sample_cnt_ptr: scnt_ptr,
                inv_temp_ptr: 0,
                seed_ptr: 0,
                w_s2: hdr.lm_head_s2,
                out_mult: 1.0,
                softcap: 0.0,
                flags_grid: pack_gl_rescore_flags(0, 0, 2, LM_HEAD_GRID),
                vocab_size: VOCAB_SIZE as u32,
                hidden_size: HIDDEN_SIZE as u32,
                samp_cfg_ptr: 0,
            },
            true,
        )?;
        self.end_pdl_slice(start)
    }

    /// Per-lane DFlash-2 CandidateSelector + Zero-Entropy walk reading `MB_DF_CAND_{VAL,ID}`
    /// and writing `SCALAR_MB_DRAFT_IDS[lane_idx * 16 .. (lane_idx + 1) * 16]`.
    fn record_mb_df_sel_graph(
        &mut self,
        hdr: &GlimmerHeader,
        lane_idx: usize,
    ) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let dfh = &hdr.dflash2;
        let x_ptr = sb + scratch::RES + ((lane_idx * DF_NUM_DRAFTS * HIDDEN_SIZE) as u64) * 4;
        let cand_off = (lane_idx * DF_NUM_DRAFTS * 16 * 4) as u64;
        let cand_val_ptr = sb + scratch::MB_DF_CAND_VAL + cand_off;
        let cand_id_ptr = sb + scratch::MB_DF_CAND_ID + cand_off;
        let off4 = (lane_idx as u64) * 4;
        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::DfHiddenProjBf16,
            [(DF_SEL_RANK as u32).div_ceil(8), 1, 1],
            [256, 1, 1],
            &PGlDfHiddenProjBf16 {
                out_f32: sb + scratch::DF_SEL_H,
                x_f32: x_ptr,
                w_bf16: wb + dfh.sel_hidden_proj,
                num_slots: DF_NUM_DRAFTS as u32,
                hidden_size: HIDDEN_SIZE as u32,
                rank: DF_SEL_RANK as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::DfPairScores,
            [DF_NUM_DRAFTS as u32, 16, 1],
            [256, 1, 1],
            &PGlDfPairScores {
                scores_out: sb + scratch::DF_PAIR_SCORES,
                cand_vals: cand_val_ptr,
                cand_ids: cand_id_ptr,
                sel_h: sb + scratch::DF_SEL_H,
                pred_cb_bf16: wb + dfh.sel_pred_codebook,
                succ_cb_bf16: wb + dfh.sel_succ_codebook,
                anchor_ptr: sb + scratch::SCALAR_MB_DF_ANCHOR + off4,
                num_slots: DF_NUM_DRAFTS as u32,
                rank: DF_SEL_RANK as u32,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::DfSelectWalk,
            [1, 1, 1],
            [32, 1, 1],
            &PGlDfSelectWalk {
                draft_ids_out: sb + scratch::SCALAR_MB_DRAFT_IDS,
                scores_in: sb + scratch::DF_PAIR_SCORES,
                cand_ids: cand_id_ptr,
                anchor_ptr: sb + scratch::SCALAR_MB_DF_ANCHOR + off4,
                inv_temp_ptr: sb + scratch::SCALAR_SLOT_INV_TEMP + off4,
                seed_ptr: sb + scratch::SCALAR_SLOT_SEED + (lane_idx as u64) * 8,
                out_mult: 1.0,
                softcap: 0.0,
                num_slots: DF_NUM_DRAFTS as u32,
                lane_idx: lane_idx as u32,
                samp_cfg_ptr: sb + scratch::SCALAR_SLOT_SAMP_CFG + (lane_idx as u64) * 32,
                dvl_hdr_ptr: sb + scratch::SCALAR_MB_DVL_HDR,
            },
            true,
        )?;
        self.end_pdl_slice(start)
    }

    pub fn finalize_graph(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<usize, ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let b_ptr = sb + scratch::SCALAR_BATCH;
        let pos_ptr = sb + scratch::SCALAR_POS;
        self.recorded_qmds = 0;

        // 0. One-shot boot pack of Basalt 2-bit LM-head proxy (400.8 MiB) directly from VRAM NVFP4 weights
        if self.lm_head_q2_va != 0 {
            let s_q = self.rt.begin_chained_graph_slice();
            self.push_k(
                GlKernelId::QuantNvfp4ToQ2,
                [GL_Q2_TILES as u32, 1, 1],
                [256, 1, 1],
                &PGlQuantNvfp4ToQ2 {
                    wq_out: self.lm_head_q2_va,
                    sc_out: self.lm_head_q2_sc_va,
                    w_data: wb + hdr.lm_head_data_off,
                    w_scales: wb + hdr.lm_head_scale_off,
                    w_s2: hdr.lm_head_s2,
                    vocab_size: VOCAB_SIZE as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    _pad: 0,
                },
                true,
            )?;
            let q_slice = self.rt.end_chained_graph_slice(s_q)?;
            self.rt.sync_graphs_to_vram(bar0, bar1)?;
            let q_ns = self
                .rt
                .submit_slices_and_wait(bar0, bar1, &[q_slice], 4_000_000_000)?;
            kprintln!(
                "[gl]   boot-quant Basalt Q2 lm_head proxy ({} MiB) in {}us",
                (GL_Q2_DATA_BYTES + GL_Q2_SCALE_BYTES) >> 20,
                q_ns / 1000
            );
        }

        // 0b. Zero-permanent-QMD boot stage micro-profiler (B=16 verify + DFlash-2 breakdown!)
        {
            self.rt.begin_compute_batch();
            let l0 = &hdr.layers[0];
            let b16 = sb + scratch::SCALAR_DF_BATCH_16;
            let kv0 = self.swa_layer_va(0, 0);
            let s_kv = SWA_SLOT_KV_BYTES;

            let p_qkv_n64 = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::Nvfp4GemmN64, [(QKVG_DIM as u32).div_ceil(64), 1, 1], [256, 1, 1],
                    &PGlNvfp4Gemm { out_f32: sb + scratch::QKVG_OUT, x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC, x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + l0.w_qkvg_data, w_scales: wb + l0.w_qkvg_scale, batch_ptr: b16,
                        n_out: QKVG_DIM as u32, k_in: HIDDEN_SIZE as u32, w_s2: l0.w_qkvg_s2, out_stride: QKVG_DIM as u32 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_attn = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::QkNormRopeCache, [34, 16, 1], [128, 1, 1],
                    &PGlQkNormRopeCache { q_rot_out: sb + scratch::Q_ROT, kv_cache_layer: kv0, qkvg_in: sb + scratch::QKVG_OUT,
                        pos_ptr, batch_ptr: b16, active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT, slot_kv_stride: s_kv,
                        tree_depth_ptr: 0, is_swa: 1, swa_window: SWA_WINDOW as u32, rope_inv_step: ROPE_INV_STEP_500K, eps: RMS_NORM_EPS }, true)?;
                self.push_k(GlKernelId::GqaVerSplitk, [KV_HEADS as u32, 2, 16], [256, 1, 1],
                    &PGlGqaVerSplitk { partial_out: sb + scratch::SPLITK_PARTIAL, q_rot: sb + scratch::Q_ROT, kv_cache_layer: kv0,
                        pos_ptr, batch_ptr: b16, active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT, slot_kv_stride: s_kv,
                        tree_kv_layer: 0, tree_anc_ptr: 0, num_splits: 16, is_swa: 1, swa_window: SWA_WINDOW as u32, attn_scale: QK_ATTN_SCALE }, true)?;
                self.push_k(GlKernelId::GqaReduceGate, [Q_HEADS as u32, 16, 1], [128, 1, 1],
                    &PGlGqaReduceGate { attn_out: sb + scratch::ACT_NVFP4_DATA, partial_in: sb + scratch::SPLITK_PARTIAL,
                        qkvg_in: sb + scratch::QKVG_OUT, batch_ptr: b16, num_splits: 16, _pad: 1 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_swiglu = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::SwigluQuantNvfp4, [16, 13, 1], [256, 1, 1],
                    &PGlSwigluQuantNvfp4 { out_f32: sb + scratch::FFN_ACT, out_data: sb + scratch::ACT_NVFP4_DATA,
                        out_scales: sb + scratch::ACT_NVFP4_SC, out_s2: sb + scratch::ACT_NVFP4_S2,
                        gate_up_f32: sb + scratch::GATE_UP_OUT, batch_ptr: b16, inter_size: INTERMEDIATE_SIZE as u32, write_nvfp4: 1 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_postn = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::PostNormAddPreNorm, [16, 1, 1], [1024, 1, 1],
                    &PGlPostNormAddPreNorm { res_inout: sb + scratch::RES, h_out: sb + scratch::NORM_OUT,
                        delta_in: sb + scratch::DELTA, w_post: wb + l0.post_attn_norm, w_pre: wb + l0.pre_ffn_norm,
                        batch_ptr: b16, out_data: sb + scratch::ACT_NVFP4_DATA, out_scales: sb + scratch::ACT_NVFP4_SC,
                        out_s2: sb + scratch::ACT_NVFP4_S2, hidden_size: HIDDEN_SIZE as u32, eps_post: POST_NORM_EPS,
                        eps_pre: RMS_NORM_EPS, write_h_out: 2, split_k_cnt: 1, split_k_stride: 0, _pad: 0 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_o_sk1 = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::Nvfp4GemmN64, [(HIDDEN_SIZE as u32).div_ceil(64), 1, 1], [256, 1, 1],
                    &PGlNvfp4Gemm { out_f32: sb + scratch::DELTA, x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC, x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + l0.w_o_data, w_scales: wb + l0.w_o_scale, batch_ptr: b16,
                        n_out: HIDDEN_SIZE as u32, k_in: Q_DIM as u32, w_s2: l0.w_o_s2, out_stride: HIDDEN_SIZE as u32 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_gu64 = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::Nvfp4GemmN64, [(GATE_UP_DIM as u32).div_ceil(64), 1, 1], [256, 1, 1],
                    &PGlNvfp4Gemm { out_f32: sb + scratch::GATE_UP_OUT, x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC, x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + l0.w_gu_data, w_scales: wb + l0.w_gu_scale, batch_ptr: b16,
                        n_out: GATE_UP_DIM as u32, k_in: HIDDEN_SIZE as u32, w_s2: l0.w_gu_s2, out_stride: GATE_UP_DIM as u32 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_dn_sk1 = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::Nvfp4GemmN16, [(HIDDEN_SIZE as u32).div_ceil(16), 1, 1], [128, 1, 1],
                    &PGlNvfp4Gemm { out_f32: sb + scratch::DELTA, x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC, x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + l0.w_down_data, w_scales: wb + l0.w_down_scale, batch_ptr: b16,
                        n_out: HIDDEN_SIZE as u32, k_in: INTERMEDIATE_SIZE as u32, w_s2: l0.w_down_s2, out_stride: HIDDEN_SIZE as u32 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_lm = {
                let s = self.begin_pdl_slice();
                self.record_lm_head_sample(hdr, b16, 16, false)?;
                self.end_pdl_slice(s)?
            };
            let p_dfc = if self.df_enabled {
                let s = self.begin_pdl_slice();
                let d0 = &hdr.dflash2.layers[0];
                self.push_k(GlKernelId::DfConv2ProjPre, [(DF_CONV_GROUPS as u32 * 4).div_ceil(16), 4, 1], [256, 1, 1],
                    &PGlDfConv2ProjPre { coeff_part: sb + scratch::DF_CONV_PART, x_in: sb + scratch::DF_XN,
                        proj_bf16: wb + d0.attn_conv_proj, hidden_size: HIDDEN_SIZE as u32, block_size: DF_BLOCK_SIZE as u32 }, true)?;
                self.push_k(GlKernelId::DfConv2Apply, [16, 1, 1], [512, 1, 1],
                    &PGlDfConv2Apply { conv_out: sb + scratch::DF_CONV_OUT, coeff_out: sb + scratch::DF_CONV_COEFF,
                        coeff_part: sb + scratch::DF_CONV_PART, x_in: sb + scratch::DF_XN, base_bf16: wb + d0.attn_conv_base,
                        out_data: sb + scratch::ACT_NVFP4_DATA, out_scales: sb + scratch::ACT_NVFP4_SC, out_s2: sb + scratch::ACT_NVFP4_S2,
                        hidden_size: HIDDEN_SIZE as u32, block_size: DF_BLOCK_SIZE as u32, split_k_cnt: 4, write_nvfp4: 1 }, true)?;
                self.end_pdl_slice(s)?
            } else {
                GraphSlice::default()
            };
            let p_dfc2 = if self.df_enabled {
                let s = self.begin_pdl_slice();
                let d0 = &hdr.dflash2.layers[0];
                self.push_k(GlKernelId::DfConv2ProjPre, [(DF_CONV_GROUPS as u32 * 4).div_ceil(16), 2, 1], [256, 1, 1],
                    &PGlDfConv2ProjPre { coeff_part: sb + scratch::DF_CONV_PART, x_in: sb + scratch::DF_XN,
                        proj_bf16: wb + d0.attn_conv_proj, hidden_size: HIDDEN_SIZE as u32, block_size: DF_BLOCK_SIZE as u32 }, true)?;
                self.push_k(GlKernelId::DfConv2Apply, [16, 1, 1], [512, 1, 1],
                    &PGlDfConv2Apply { conv_out: sb + scratch::DF_CONV_OUT, coeff_out: sb + scratch::DF_CONV_COEFF,
                        coeff_part: sb + scratch::DF_CONV_PART, x_in: sb + scratch::DF_XN, base_bf16: wb + d0.attn_conv_base,
                        out_data: sb + scratch::ACT_NVFP4_DATA, out_scales: sb + scratch::ACT_NVFP4_SC, out_s2: sb + scratch::ACT_NVFP4_S2,
                        hidden_size: HIDDEN_SIZE as u32, block_size: DF_BLOCK_SIZE as u32, split_k_cnt: 2, write_nvfp4: 1 }, true)?;
                self.end_pdl_slice(s)?
            } else {
                GraphSlice::default()
            };

            self.rt.sync_graphs_to_vram(bar0, bar1)?;
            self.upload_single_scalars(bar0, bar1, 0, 128, 16, 16)?;
            // Warmup + measure
            let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[p_qkv_n64], 1_000_000_000)?;
            let t_qkv_n64 = self.rt.submit_slices_and_wait(bar0, bar1, &[p_qkv_n64], 1_000_000_000)? / 1000;
            let t_attn    = self.rt.submit_slices_and_wait(bar0, bar1, &[p_attn], 1_000_000_000)? / 1000;
            let t_o_sk1   = self.rt.submit_slices_and_wait(bar0, bar1, &[p_o_sk1], 1_000_000_000)? / 1000;
            let t_postn   = self.rt.submit_slices_and_wait(bar0, bar1, &[p_postn], 1_000_000_000)? / 1000;
            let t_gu64    = self.rt.submit_slices_and_wait(bar0, bar1, &[p_gu64], 1_000_000_000)? / 1000;
            let t_swiglu  = self.rt.submit_slices_and_wait(bar0, bar1, &[p_swiglu], 1_000_000_000)? / 1000;
            let t_dn_sk1  = self.rt.submit_slices_and_wait(bar0, bar1, &[p_dn_sk1], 1_000_000_000)? / 1000;
            let t_lm      = self.rt.submit_slices_and_wait(bar0, bar1, &[p_lm], 1_000_000_000)? / 1000;
            let t_dfc     = if self.df_enabled {
                self.rt.submit_slices_and_wait(bar0, bar1, &[p_dfc], 1_000_000_000)? / 1000
            } else { 0 };
            let t_dfc2    = if self.df_enabled {
                self.rt.submit_slices_and_wait(bar0, bar1, &[p_dfc2], 1_000_000_000)? / 1000
            } else { 0 };
            self.upload_single_scalars(bar0, bar1, 0, 0, 1, 1)?;
            kprintln!(
                "[gl]   stage-profile B=16 (1L): qkv={}us attn_q={}us o={}us postn={}us | gu={}us swiglu13={}us dn16={}us | lm_q2={}us dfc4={}us dfc2={}us",
                t_qkv_n64, t_attn, t_o_sk1, t_postn, t_gu64, t_swiglu, t_dn_sk1, t_lm, t_dfc, t_dfc2
            );
            self.rt.begin_compute_batch();
            self.recorded_qmds = 0;
        }

        // 1. Solo B=1 decode (with sampling)
        {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::Bf16ToF32Norm,
                [1, 1, 1],
                [256, 1, 1],
                &PGlBf16ToF32Norm {
                    out_f32: sb + scratch::RES,
                    in_bf16: sb + scratch::EMBED_BF16,
                    batch_ptr: b_ptr,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(hdr, BodyKind::Decode1, 1, b_ptr, pos_ptr, self.df_enabled)?;
            self.record_lm_head_sample(hdr, b_ptr, 1, false)?;
            self.g_decode1 = self.end_pdl_slice(start)?;
        }

        // 2. Solo B=1 no-sample (prefill single token)
        {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::Bf16ToF32Norm,
                [1, 1, 1],
                [256, 1, 1],
                &PGlBf16ToF32Norm {
                    out_f32: sb + scratch::RES,
                    in_bf16: sb + scratch::EMBED_BF16,
                    batch_ptr: b_ptr,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(hdr, BodyKind::Decode1, 1, b_ptr, pos_ptr, self.df_enabled)?;
            self.g_decode1_nosample = self.end_pdl_slice(start)?;
        }

        // 3. Host-draft verify (B <= 16)
        {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::Bf16ToF32Norm,
                [16, 1, 1],
                [256, 1, 1],
                &PGlBf16ToF32Norm {
                    out_f32: sb + scratch::RES,
                    in_bf16: sb + scratch::EMBED_BF16,
                    batch_ptr: b_ptr,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(hdr, BodyKind::Verify16, 16, b_ptr, pos_ptr, self.df_enabled)?;
            self.record_lm_head_sample(hdr, b_ptr, 16, false)?;
            self.g_verify16 = self.end_pdl_slice(start)?;
        }

        // 4. Prefill (Split-K=3 B<=128, Split-K=2 B<=256, and B<=512; no-sample + sample)
        for &(pf_kind, pf_max_b, is_b128, is_b256) in &[
            (BodyKind::PrefillB128, 128u32, true, false),
            (BodyKind::PrefillB256, 256u32, false, true),
            (BodyKind::Prefill, GL_MAX_BATCH as u32, false, false),
        ] {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::Bf16ToF32Norm,
                [pf_max_b, 1, 1],
                [256, 1, 1],
                &PGlBf16ToF32Norm {
                    out_f32: sb + scratch::RES,
                    in_bf16: sb + scratch::EMBED_BF16,
                    batch_ptr: b_ptr,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(hdr, pf_kind, pf_max_b, b_ptr, pos_ptr, self.df_enabled)?;
            let g_ns = self.end_pdl_slice(start)?;

            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::Bf16ToF32Norm,
                [pf_max_b, 1, 1],
                [256, 1, 1],
                &PGlBf16ToF32Norm {
                    out_f32: sb + scratch::RES,
                    in_bf16: sb + scratch::EMBED_BF16,
                    batch_ptr: b_ptr,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(hdr, pf_kind, pf_max_b, b_ptr, pos_ptr, self.df_enabled)?;
            self.record_lm_head_sample(hdr, b_ptr, 1, false)?;
            let g_s = self.end_pdl_slice(start)?;

            if is_b128 {
                self.g_prefill_b128_nosample = g_ns;
                self.g_prefill_b128_sample = g_s;
            } else if is_b256 {
                self.g_prefill_b256_nosample = g_ns;
                self.g_prefill_b256_sample = g_s;
            } else {
                self.g_prefill_nosample = g_ns;
                self.g_prefill_sample = g_s;
            }
        }

        // 5. Continuous multi-batch decode (L <= 8)
        {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::Bf16ToF32Norm,
                [MAX_BATCH_SLOTS as u32, 1, 1],
                [256, 1, 1],
                &PGlBf16ToF32Norm {
                    out_f32: sb + scratch::RES,
                    in_bf16: sb + scratch::EMBED_BF16,
                    batch_ptr: b_ptr,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(
                hdr,
                BodyKind::MultiBatch,
                MAX_BATCH_SLOTS as u32,
                b_ptr,
                pos_ptr,
                false,
            )?;
            self.record_lm_head_sample(hdr, b_ptr, MAX_BATCH_SLOTS as u32, true)?;
            self.g_mb_decode = self.end_pdl_slice(start)?;
        }

        // 6. DFlash-2 standalone context commit graphs + fused B=16 spec graph
        if self.df_enabled {
            let s1 = self.begin_pdl_slice();
            self.record_df_commit_ops(
                hdr,
                sb + scratch::SCALAR_DF_COMMIT_B,
                sb + scratch::SCALAR_DF_COMMIT_POS,
                16,
                false,
            )?;
            self.g_df_commit_b16 = self.end_pdl_slice(s1)?;

            let s2 = self.begin_pdl_slice();
            self.record_df_commit_ops(
                hdr,
                sb + scratch::SCALAR_DF_COMMIT_B,
                sb + scratch::SCALAR_DF_COMMIT_POS,
                GL_MAX_BATCH as u32,
                true,
            )?;
            self.g_df_commit_pf = self.end_pdl_slice(s2)?;

            self.g_df16_spec = self.record_df16_spec_graph(hdr)?;
            self.g_df16_draft_only = self.record_df16_draft_graph(hdr)?;
            self.g_mb_verify16_b32 = self.record_mb_verify16_graph(hdr, true)?;
            self.g_mb_verify16 = self.record_mb_verify16_graph(hdr, false)?;
            self.g_df16_tail_commit = self.record_df16_tail_commit_graph(hdr)?;
            for li in 1..GL_MB_DF16_MAX_LANES {
                self.g_mb_lane_copy[li - 1] = self.record_mb_lane_copy_graph(li)?;
            }
            for li in 0..GL_MB_DF16_MAX_LANES {
                self.g_mb_df_commit[li] = self.record_mb_df_commit_graph(hdr, li)?;
            }
            if self.lm_head_q2_va != 0 {
                self.g_mb_lm_all = self.record_mb_lm_all_graph(hdr)?;
                self.g_mb_df_commit_all = self.record_mb_df_commit_all_graph(hdr)?;
                self.g_mb_df_body_b32 = self.record_mb_df_body_batched_graph(hdr, 2)?;
                self.g_mb_df_body_b64 = self.record_mb_df_body_batched_graph(hdr, GL_MB_DF16_MAX_LANES)?;
                self.g_mb_df_q2_all = self.record_mb_df_q2_all_graph(hdr)?;
                for li in 0..GL_MB_DF16_MAX_LANES {
                    self.g_mb_df_sel[li] = self.record_mb_df_sel_graph(hdr, li)?;
                }
                self.g_hybrid_pf_dec = self.record_hybrid_pf_dec_graph(hdr)?;
            }
        }

        // 7. Optional Ring-0 Muse-Glimmer 50-layer ViT encode graph
        if self.vis_weights_va != 0 {
            self.g_vis_encode = self.record_vis_encode()?;
        }

        // 8. Per-slot generated-token u8 penalty table maintenance graph (invoked only when penalty != 0)
        if self.pen_counts_va != 0 {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::PenUpdate,
                [64, 1, 1],
                [256, 1, 1],
                &PGlPenUpdate {
                    pen_counts: self.pen_counts_va,
                    mode_ptr: sb + scratch::SCALAR_PEN_UPD_MODE,
                    slot_ptr: sb + scratch::SCALAR_PEN_UPD_SLOT,
                    cnt_ptr: sb + scratch::SCALAR_PEN_UPD_CNT,
                    toks_ptr: sb + scratch::SCALAR_PEN_UPD_TOKS,
                    vocab_size: VOCAB_SIZE as u32,
                    slot_stride: PEN_SLOT_STRIDE as u32,
                },
                true,
            )?;
            self.g_pen_update = self.end_pdl_slice(start)?;
        }

        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        kprintln!(
            "[gl]   finalize_graph OK: {} QMDs compiled (dflash2={}, vision={})",
            self.recorded_qmds,
            self.df_enabled,
            self.vis_weights_va != 0
        );
        Ok(self.recorded_qmds)
    }

    pub fn upload_vis_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        data: &[u8],
    ) -> Result<(), ExecError> {
        if self.vis_weights_va == 0
            || vram_off.saturating_add(data.len() as u64) > gl_vis::WEIGHTS_TOTAL_BYTES
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt
            .upload_vram_dma(bar0, bar1, self.vis_weights_va + vram_off, data)
    }

    pub fn stage_vis_patches(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        byte_off: u32,
        data: &[u8],
    ) -> Result<(), ExecError> {
        let cap = gl_vis::MAX_PATCHES * gl_vis::PATCH_DIM_PAD * 2;
        if self.vis_weights_va == 0 || (byte_off as usize).saturating_add(data.len()) > cap {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + gl_vis::S_PATCHES_BF16 + (byte_off as u64),
            data,
        )
    }

    fn record_vis_encode(&mut self) -> Result<GraphSlice, ExecError> {
        let w = self.vis_weights_va;
        let s = self.scratch_va;
        let np = gl_vis::MAX_PATCHES as u32;
        let nm = gl_vis::MAX_MERGED as u32;
        let sc = s + gl_vis::S_SCALARS;
        let np_ptr = s + gl_vis::S_SCALAR_NPATCHES;
        let nm_ptr = s + gl_vis::S_SCALAR_NMERGED;

        let slice = self.begin_pdl_slice();

        // 0. Build window_index, reverse_index, per-patch window bounds, and 2D RoPE positions
        self.push_k(
            GlKernelId::VisInitMeta,
            [1, 1, 1],
            [256, 1, 1],
            &PGlVisInitMeta {
                win_idx: s + gl_vis::S_WIN_IDX,
                rev_idx: s + gl_vis::S_REV_IDX,
                win_bounds: s + gl_vis::S_WIN_BOUNDS,
                rope_pos: s + gl_vis::S_ROPE_POS,
                scalars: sc,
            },
            true,
        )?;

        // 1. Unpack BF16 patches -> FP32 [N, 1216], run patch_embedding [N, 1536],
        //    add bilinear 2D pos_emb + ln_pre + permute into 32x32 window order -> S_X
        self.push_k(
            GlKernelId::VisPostOps,
            [(gl_vis::PATCH_DIM_PAD as u32).div_ceil(256), np, 1],
            [256, 1, 1],
            &PGlVisPostOps {
                dst: s + gl_vis::S_PATCHES_F32,
                src: s + gl_vis::S_PATCHES_BF16,
                scalars: sc,
                mode: 2,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::VisBf16Gemm,
            [(gl_vis::HIDDEN as u32).div_ceil(64), np.div_ceil(32), 1],
            [128, 1, 1],
            &PGlVisBf16Gemm {
                out: s + gl_vis::S_X_ALT,
                x: s + gl_vis::S_PATCHES_F32,
                w: w + gl_vis::W_PATCH_W,
                batch_ptr: np_ptr,
                n_out: gl_vis::HIDDEN as u32,
                k_in: gl_vis::PATCH_DIM_PAD as u32,
                flags: 0,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::VisPosLnPrePerm,
            [np, 1, 1],
            [256, 1, 1],
            &PGlVisPosLnPrePerm {
                out_x: s + gl_vis::S_X,
                patch_out: s + gl_vis::S_X_ALT,
                pos_table: w + gl_vis::W_POS_TABLE,
                ln_w: w + gl_vis::W_LN_PRE_W,
                ln_b: w + gl_vis::W_LN_PRE_B,
                win_idx: s + gl_vis::S_WIN_IDX,
                scalars: sc,
            },
            true,
        )?;

        // 2. 50 Muse-Glimmer ViT layers (37 window_attention + 13 full_attention; MXFP8 + W4A16_NVFP4)
        for li in 0..gl_vis::DEPTH {
            let bb = w + gl_vis::W_BLOCKS_BASE + (li as u64) * gl_vis::BLK_STRIDE;
            let use_window = u32::from(!gl_vis::is_full_attn_layer(li));

            // 2a. norm1 -> fused MXFP8 quant -> S_ACT_FP8/SC
            self.push_k(
                GlKernelId::VisLayerNormQuant,
                [np, 1, 1],
                [256, 1, 1],
                &PGlVisLayerNormQuant {
                    out_a: s + gl_vis::S_ACT_FP8,
                    out_sc: s + gl_vis::S_ACT_SC,
                    x_in: s + gl_vis::S_X,
                    ln_w: bb + gl_vis::BLK_NORM1_W,
                    ln_b: bb + gl_vis::BLK_NORM1_B,
                    gather_idx: 0,
                    rows_ptr: np_ptr,
                    mode: 1,
                    _pad: 0,
                },
                true,
            )?;

            // 2b. Fused Q|K|V MXFP8 GEMM + bias -> S_QKV [N, 4608] (8-warp BM=64 BN=64 + L2 swizzle)
            self.push_k(
                GlKernelId::VisMxfp8Gemm,
                [(3 * gl_vis::HIDDEN as u32).div_ceil(64), np.div_ceil(64), 1],
                [256, 1, 1],
                &PGlVisMxfp8Gemm {
                    out: s + gl_vis::S_QKV,
                    x_data: s + gl_vis::S_ACT_FP8,
                    x_scales: s + gl_vis::S_ACT_SC,
                    w_data: bb + gl_vis::BLK_QKV_DATA,
                    w_scales: bb + gl_vis::BLK_QKV_SC,
                    bias: bb + gl_vis::BLK_QKV_BIAS,
                    batch_ptr: np_ptr,
                    n_out: (3 * gl_vis::HIDDEN) as u32,
                    k_in_flags: gl_vis::HIDDEN as u32,
                },
                true,
            )?;

            // 2c. 2D axial RoPE (head_dim=96) in-place on Q and K
            self.push_k(
                GlKernelId::VisRope2d,
                [np, 1, 1],
                [256, 1, 1],
                &PGlVisRope2d {
                    qkv: s + gl_vis::S_QKV,
                    rope_pos: s + gl_vis::S_ROPE_POS,
                    n_patches_ptr: np_ptr,
                },
                true,
            )?;

            // 2d. Bidirectional window/full BF16 TC FlashAttention (16 heads x 96 dim, 64 Q/CTA)
            self.push_k(
                GlKernelId::VisMha,
                [gl_vis::HEADS as u32, np.div_ceil(64), 1],
                [128, 1, 1],
                &PGlVisMha {
                    out: s + gl_vis::S_ATTN_OUT,
                    qkv: s + gl_vis::S_QKV,
                    win_bounds: s + gl_vis::S_WIN_BOUNDS,
                    n_patches_ptr: np_ptr,
                    use_window,
                    _pad: 0,
                },
                true,
            )?;

            // 2e. Quantize S_ATTN_OUT -> MXFP8 + proj GEMM with fused bias + residual add into S_X
            self.push_k(
                GlKernelId::VisQuantMxfp8,
                [(gl_vis::HIDDEN as u32).div_ceil(128), np, 1],
                [128, 1, 1],
                &PGlVisQuantMxfp8 {
                    out_data: s + gl_vis::S_ACT_FP8,
                    out_scales: s + gl_vis::S_ACT_SC,
                    x: s + gl_vis::S_ATTN_OUT,
                    batch_ptr: np_ptr,
                    k_in: gl_vis::HIDDEN as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::VisMxfp8Gemm,
                [(gl_vis::HIDDEN as u32).div_ceil(64), np.div_ceil(64), 1],
                [256, 1, 1],
                &PGlVisMxfp8Gemm {
                    out: s + gl_vis::S_X,
                    x_data: s + gl_vis::S_ACT_FP8,
                    x_scales: s + gl_vis::S_ACT_SC,
                    w_data: bb + gl_vis::BLK_PROJ_DATA,
                    w_scales: bb + gl_vis::BLK_PROJ_SC,
                    bias: bb + gl_vis::BLK_PROJ_BIAS,
                    batch_ptr: np_ptr,
                    n_out: gl_vis::HIDDEN as u32,
                    k_in_flags: (gl_vis::HIDDEN as u32) | 0x8000_0000,
                },
                true,
            )?;

            // 2f. norm2 -> FP32 S_X_ALT -> exact W4A16_NVFP4 fc1 + bias + GELU -> S_FFN_MID
            self.push_k(
                GlKernelId::VisLayerNormQuant,
                [np, 1, 1],
                [256, 1, 1],
                &PGlVisLayerNormQuant {
                    out_a: s + gl_vis::S_X_ALT,
                    out_sc: 0,
                    x_in: s + gl_vis::S_X,
                    ln_w: bb + gl_vis::BLK_NORM2_W,
                    ln_b: bb + gl_vis::BLK_NORM2_B,
                    gather_idx: 0,
                    rows_ptr: np_ptr,
                    mode: 0,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::VisW4a16Gemm,
                [(gl_vis::INTER as u32).div_ceil(64), np.div_ceil(64), 1],
                [256, 1, 1],
                &PGlVisW4a16Gemm {
                    out: s + gl_vis::S_FFN_MID,
                    x: s + gl_vis::S_X_ALT,
                    w_data: bb + gl_vis::BLK_FC1_DATA,
                    w_scales: bb + gl_vis::BLK_FC1_SC,
                    bias: bb + gl_vis::BLK_FC1_BIAS,
                    s2_ptr: w + gl_vis::W_FC1_S2 + (li as u64) * 4,
                    batch_ptr: np_ptr,
                    n_out: gl_vis::INTER as u32,
                    k_in_flags: (gl_vis::HIDDEN as u32) | 0x8000_0000,
                },
                true,
            )?;

            // 2g. Quantize S_FFN_MID -> MXFP8 + fc2 GEMM with fused bias + residual add into S_X
            self.push_k(
                GlKernelId::VisQuantMxfp8,
                [(gl_vis::INTER as u32).div_ceil(128), np, 1],
                [128, 1, 1],
                &PGlVisQuantMxfp8 {
                    out_data: s + gl_vis::S_ACT_FP8,
                    out_scales: s + gl_vis::S_ACT_SC,
                    x: s + gl_vis::S_FFN_MID,
                    batch_ptr: np_ptr,
                    k_in: gl_vis::INTER as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::VisMxfp8Gemm,
                [(gl_vis::HIDDEN as u32).div_ceil(64), np.div_ceil(64), 1],
                [256, 1, 1],
                &PGlVisMxfp8Gemm {
                    out: s + gl_vis::S_X,
                    x_data: s + gl_vis::S_ACT_FP8,
                    x_scales: s + gl_vis::S_ACT_SC,
                    w_data: bb + gl_vis::BLK_FC2_DATA,
                    w_scales: bb + gl_vis::BLK_FC2_SC,
                    bias: bb + gl_vis::BLK_FC2_BIAS,
                    batch_ptr: np_ptr,
                    n_out: gl_vis::HIDDEN as u32,
                    k_in_flags: (gl_vis::INTER as u32) | 0x8000_0000,
                },
                true,
            )?;
        }

        // 3. Un-permute window order via rev_idx + ln_post -> S_X_ALT (raster order)
        self.push_k(
            GlKernelId::VisLayerNormQuant,
            [np, 1, 1],
            [256, 1, 1],
            &PGlVisLayerNormQuant {
                out_a: s + gl_vis::S_X_ALT,
                out_sc: 0,
                x_in: s + gl_vis::S_X,
                ln_w: w + gl_vis::W_LN_POST_W,
                ln_b: w + gl_vis::W_LN_POST_B,
                gather_idx: s + gl_vis::S_REV_IDX,
                rows_ptr: np_ptr,
                mode: 2,
                _pad: 0,
            },
            true,
        )?;

        // 4. Channel-outer 2x2 pixel_shuffle [N, 1536] -> S_MERGED [NM, 6144]
        self.push_k(
            GlKernelId::VisPostOps,
            [nm, 1, 1],
            [256, 1, 1],
            &PGlVisPostOps {
                dst: s + gl_vis::S_MERGED,
                src: s + gl_vis::S_X_ALT,
                scalars: sc,
                mode: 0,
                _pad: 0,
            },
            true,
        )?;

        // 5. vision_adapter: GELU(fc2(GELU(fc1(x)))) -> vision_projection -> perception_emb_norm -> BF16
        self.push_k(
            GlKernelId::VisBf16Gemm,
            [(gl_vis::ADAPTER_HIDDEN as u32).div_ceil(64), nm.div_ceil(32), 1],
            [128, 1, 1],
            &PGlVisBf16Gemm {
                out: s + gl_vis::S_ADAPT1,
                x: s + gl_vis::S_MERGED,
                w: w + gl_vis::W_ADAPTER_FC1,
                batch_ptr: nm_ptr,
                n_out: gl_vis::ADAPTER_HIDDEN as u32,
                k_in: gl_vis::MERGER_IN as u32,
                flags: 1,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::VisBf16Gemm,
            [(gl_vis::ADAPTER_HIDDEN as u32).div_ceil(64), nm.div_ceil(32), 1],
            [128, 1, 1],
            &PGlVisBf16Gemm {
                out: s + gl_vis::S_ADAPT2,
                x: s + gl_vis::S_ADAPT1,
                w: w + gl_vis::W_ADAPTER_FC2,
                batch_ptr: nm_ptr,
                n_out: gl_vis::ADAPTER_HIDDEN as u32,
                k_in: gl_vis::ADAPTER_HIDDEN as u32,
                flags: 1,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::VisBf16Gemm,
            [(gl_vis::OUT_HIDDEN as u32).div_ceil(64), nm.div_ceil(32), 1],
            [128, 1, 1],
            &PGlVisBf16Gemm {
                out: s + gl_vis::S_PROJ_F32,
                x: s + gl_vis::S_ADAPT2,
                w: w + gl_vis::W_VISION_PROJ,
                batch_ptr: nm_ptr,
                n_out: gl_vis::OUT_HIDDEN as u32,
                k_in: gl_vis::ADAPTER_HIDDEN as u32,
                flags: 0,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::VisPostOps,
            [nm, 1, 1],
            [256, 1, 1],
            &PGlVisPostOps {
                dst: s + gl_vis::S_OUT_BF16,
                src: s + gl_vis::S_PROJ_F32,
                scalars: sc,
                mode: 1,
                _pad: 0,
            },
            true,
        )?;

        self.end_pdl_slice(slice)
    }

    pub fn exec_vis_encode(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        grid_h: u32,
        grid_w: u32,
        out_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        if self.vis_weights_va == 0 || self.recorded_qmds == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let n_patches = grid_h.saturating_mul(grid_w);
        if n_patches == 0
            || (n_patches as usize) > gl_vis::MAX_PATCHES
            || !grid_h.is_multiple_of(2)
            || !grid_w.is_multiple_of(2)
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let n_merged = n_patches / 4;
        let out_bytes = (n_merged as usize) * gl_vis::OUT_HIDDEN * 2;
        if out_buf.len() < out_bytes {
            return Err(ExecError::DmaOutOfMemory);
        }

        let mut sc = [0u8; 16];
        sc[0..4].copy_from_slice(&n_patches.to_le_bytes());
        sc[4..8].copy_from_slice(&grid_h.to_le_bytes());
        sc[8..12].copy_from_slice(&grid_w.to_le_bytes());
        sc[12..16].copy_from_slice(&n_merged.to_le_bytes());
        self.rt
            .upload_vram_dma(bar0, bar1, self.scratch_va + gl_vis::S_SCALARS, &sc)?;

        let dt = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.g_vis_encode], 3_000_000_000)?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + gl_vis::S_OUT_BF16,
            &mut out_buf[..out_bytes],
        )?;
        Ok((n_merged, dt))
    }

    // -----------------------------------------------------------------------
    // Runtime execution
    // -----------------------------------------------------------------------

    fn upload_single_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: usize,
        pos: u32,
        batch: u32,
        sample_cnt: u32,
    ) -> Result<(), ExecError> {
        let s = self.active_slots[slot_id];
        let mut buf = [0u8; 100];
        buf[0..4].copy_from_slice(&pos.to_le_bytes());
        buf[4..8].copy_from_slice(&batch.to_le_bytes());
        buf[8..12].copy_from_slice(&s.inv_temp.to_le_bytes());
        buf[16..24].copy_from_slice(&s.rng_seed.to_le_bytes());
        buf[88..92].copy_from_slice(&sample_cnt.to_le_bytes());
        buf[92..96].copy_from_slice(&(slot_id as u32).to_le_bytes());
        buf[96..100].copy_from_slice(&pos.to_le_bytes()); // SCALAR_DF_CTX_LEN
        let cfg = s.encode_samp_cfg(self.pen_counts_va, slot_id);
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &buf),
                (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfg),
            ],
        )
    }

    fn zero_pen_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sid: usize,
    ) -> Result<(), ExecError> {
        if self.pen_counts_va == 0
            || self.g_pen_update.pb_bytes == 0
            || !self.active_slots[sid].sampling.has_penalty()
        {
            return Ok(());
        }
        let mut hdr = [0u8; 8];
        hdr[0..4].copy_from_slice(&0u32.to_le_bytes());
        hdr[4..8].copy_from_slice(&(sid as u32).to_le_bytes());
        self.rt
            .upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_PEN_UPD_MODE, &hdr)?;
        let _ = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.g_pen_update], 500_000_000)?;
        Ok(())
    }

    fn inc_pen_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sid: usize,
        toks: &[u32],
    ) -> Result<(), ExecError> {
        if self.pen_counts_va == 0
            || self.g_pen_update.pb_bytes == 0
            || toks.is_empty()
            || !self.active_slots[sid].sampling.has_penalty()
        {
            return Ok(());
        }
        for chunk in toks.chunks(16) {
            let mut pkt = [0u8; 80]; // 5216..5296
            pkt[0..4].copy_from_slice(&1u32.to_le_bytes());
            pkt[4..8].copy_from_slice(&(sid as u32).to_le_bytes());
            pkt[8..12].copy_from_slice(&(chunk.len() as u32).to_le_bytes());
            for (i, &tk) in chunk.iter().enumerate() {
                pkt[16 + i * 4..20 + i * 4].copy_from_slice(&tk.to_le_bytes());
            }
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_PEN_UPD_MODE,
                &pkt[..16 + chunk.len() * 4],
            )?;
            let _ = self
                .rt
                .submit_slices_and_wait(bar0, bar1, &[self.g_pen_update], 500_000_000)?;
        }
        Ok(())
    }

    fn run_df_commit(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sid: usize,
        commit_pos: u32,
        commit_b: u32,
    ) -> Result<u64, ExecError> {
        if !self.df_enabled || commit_b == 0 {
            return Ok(0);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_ACTIVE_SLOT,
            &(sid as u32).to_le_bytes(),
        )?;
        let mut buf = [0u8; 8];
        buf[0..4].copy_from_slice(&commit_b.to_le_bytes());
        buf[4..8].copy_from_slice(&commit_pos.to_le_bytes());
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_DF_COMMIT_B,
            &buf,
        )?;
        let g = if commit_b <= 16 {
            self.g_df_commit_b16
        } else {
            self.g_df_commit_pf
        };
        let dt = self.rt.submit_slices_and_wait(bar0, bar1, &[g], 2_000_000_000)?;
        if sid == 0 {
            let new_ctx = commit_pos + commit_b;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_CTX_LEN,
                &new_ctx.to_le_bytes(),
            )?;
        }
        Ok(dt)
    }

    pub fn reset_session(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        self.reset_active_slot(bar0, bar1, 0, sampling, seed, req_loop_depth)
    }

    /// Clear temporary ReAnchor state (`SCALAR_RA_LEN = 0`) whenever switching slots,
    /// resetting a slot, restoring a prefix, or running prefill / multi-batch steps.
    fn clear_reanchor(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<(), ExecError> {
        self.last_df16_slot = None;
        if self.df_enabled {
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_RA_LEN,
                &0u32.to_le_bytes(),
            )?;
        }
        Ok(())
    }

    pub fn reset_active_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        _req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        let sid = (slot_id as usize).min(self.num_active_slots.saturating_sub(1));
        self.active_slots[sid] = GlActiveSlot {
            pos: 0,
            inv_temp: if sampling.temperature > 1e-6 {
                1.0 / sampling.temperature
            } else {
                0.0
            },
            rng_seed: if seed == 0 { 1 } else { seed },
            df_synced: true,
            df_acc_ema: 8.0,
            sampling,
        };
        self.zero_pen_slot(bar0, bar1, sid)?;
        self.clear_reanchor(bar0, bar1)?;
        if sid == 0 {
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_CTX_LEN,
                &0u32.to_le_bytes(),
            )?;
        }
        Ok(())
    }

    pub fn step_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        self.step_slot_prefill(bar0, bar1, 0, pairs_bytes, token_count, want_sample)
    }

    pub fn step_slot_prefill(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        let sid = (slot_id as usize).min(self.num_active_slots.saturating_sub(1));
        let n = token_count as usize;
        if n == 0 || n > GL_MAX_BATCH {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.active_slots[sid].pos;
        if pos + token_count > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }

        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &pairs_bytes[..n * self.embed_bytes()],
        )?;
        self.upload_single_scalars(bar0, bar1, sid, pos, token_count, u32::from(want_sample))?;

        let g = if token_count == 1 {
            if want_sample {
                self.g_decode1
            } else {
                self.g_decode1_nosample
            }
        } else if token_count <= 128 {
            if want_sample {
                self.g_prefill_b128_sample
            } else {
                self.g_prefill_b128_nosample
            }
        } else if token_count <= 256 {
            if want_sample {
                self.g_prefill_b256_sample
            } else {
                self.g_prefill_b256_nosample
            }
        } else if want_sample {
            self.g_prefill_sample
        } else {
            self.g_prefill_nosample
        };
        let mut dt = self.rt.submit_slices_and_wait(bar0, bar1, &[g], 3_000_000_000)?;
        self.active_slots[sid].pos = pos + token_count;
        self.active_slots[sid].rng_seed = self.active_slots[sid].rng_seed.wrapping_add(1);
        self.clear_reanchor(bar0, bar1)?;

        if self.df_enabled {
            dt += self.run_df_commit(bar0, bar1, sid, pos, token_count)?;
            self.active_slots[sid].df_synced = true;
        }

        let tok = if want_sample {
            let mut out = [0u8; 4];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_OUT_TOK,
                &mut out,
            )?;
            let tk = u32::from_le_bytes(out);
            self.inc_pen_tokens(bar0, bar1, sid, &[tk])?;
            tk
        } else {
            0
        };
        Ok((tok, dt))
    }

    pub fn stage_pf_pairs(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_off: u32,
        tok_count: u32,
        pairs_bytes: &[u8],
    ) -> Result<(), ExecError> {
        let eb = self.embed_bytes();
        let off = (tok_off as u64) * (eb as u64);
        let len = (tok_count as usize) * eb;
        if (tok_off as usize) + (tok_count as usize) > GL_MAX_BATCH || pairs_bytes.len() < len {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16 + off,
            &pairs_bytes[..len],
        )
    }

    pub fn exec_pf_large(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
        skip_df_commit: bool,
        slot_id: u32,
    ) -> Result<u64, ExecError> {
        let sid = (slot_id as usize).min(self.num_active_slots.saturating_sub(1));
        if tok_count == 0 || (tok_count as usize) > GL_MAX_BATCH {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.active_slots[sid].pos;
        if pos + tok_count > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        self.upload_single_scalars(bar0, bar1, sid, pos, tok_count, 0)?;
        let g = if tok_count <= 128 {
            self.g_prefill_b128_nosample
        } else if tok_count <= 256 {
            self.g_prefill_b256_nosample
        } else {
            self.g_prefill_nosample
        };
        let mut dt = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[g], 3_000_000_000)?;
        self.active_slots[sid].pos = pos + tok_count;
        self.clear_reanchor(bar0, bar1)?;
        if self.df_enabled && !skip_df_commit {
            dt += self.run_df_commit(bar0, bar1, sid, pos, tok_count)?;
            self.active_slots[sid].df_synced = true;
        }
        Ok(dt)
    }

    /// Single-RPC, single-GPU-submit fused DFlash-2 + ReAnchor + Host Suffix Tree (`B=32`)
    /// draft + target verify + accept (1..=32 tokens) + chained KV ring commit on any active slot `sid`.
    pub fn step_gl_df16_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        anchor_tok: u32,
        suffix_toks: &[u32],
    ) -> Result<(u32, [u32; 32], u64), ExecError> {
        let sid = slot_id as usize;
        if !self.df_enabled || sid >= self.num_active_slots || !self.active_slots[sid].df_synced {
            return Err(ExecError::MissingStaticInfo);
        }
        let use_tree = self.lm_head_q2_va != 0 && self.swa_tree_kv_va != 0;
        let max_acc: u32 = DF_BLOCK_SIZE as u32;
        let pos = self.active_slots[sid].pos;
        if pos + max_acc > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        if self.last_df16_slot != Some(sid) {
            self.clear_reanchor(bar0, bar1)?;
        }
        let s = self.active_slots[sid];
        let mut buf = [0u8; 108];
        buf[0..4].copy_from_slice(&pos.to_le_bytes());
        buf[4..8].copy_from_slice(&(DF_BLOCK_SIZE as u32).to_le_bytes());
        buf[8..12].copy_from_slice(&s.inv_temp.to_le_bytes());
        buf[16..24].copy_from_slice(&s.rng_seed.to_le_bytes());
        buf[88..92].copy_from_slice(&(DF_BLOCK_SIZE as u32).to_le_bytes()); // SCALAR_SAMPLE_CNT
        buf[92..96].copy_from_slice(&(sid as u32).to_le_bytes()); // SCALAR_ACTIVE_SLOT
        buf[96..100].copy_from_slice(&pos.to_le_bytes()); // SCALAR_DF_CTX_LEN
        buf[104..108].copy_from_slice(&anchor_tok.to_le_bytes()); // SCALAR_DF_ANCHOR
        let cfg = s.encode_samp_cfg(self.pen_counts_va, sid);
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &buf),
                (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfg),
            ],
        )?;

        if use_tree {
            let slen = suffix_toks.len().min(15);
            let mut sbuf = [0u8; 64];
            sbuf[0..4].copy_from_slice(&(slen as u32).to_le_bytes());
            for (i, &tk) in suffix_toks[..slen].iter().enumerate() {
                sbuf[4 + i * 4..8 + i * 4].copy_from_slice(&tk.to_le_bytes());
            }
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_SUFFIX_LEN,
                &sbuf[..4 + slen * 4],
            )?;
        }

        let dt = self.rt.submit_slices_and_wait(bar0, bar1, &[self.g_df16_spec], 3_000_000_000)?;
        self.last_df16_slot = Some(sid);

        let mut out_toks = [0u32; 32];
        let accept = if use_tree {
            let mut acc_raw = [0u8; 4];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_ACCEPT,
                &mut acc_raw,
            )?;
            let acc = u32::from_le_bytes(acc_raw).clamp(1, 16);
            let mut tok_raw = [0u8; 64];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_TREE_EMIT_TOK,
                &mut tok_raw,
            )?;
            for i in 0..16 {
                out_toks[i] = u32::from_le_bytes(tok_raw[i * 4..i * 4 + 4].try_into().unwrap());
            }
            acc
        } else {
            let mut res = [0u8; 80];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_OUT_TOK,
                &mut res,
            )?;
            for i in 0..16 {
                out_toks[i] = u32::from_le_bytes(res[i * 4..i * 4 + 4].try_into().unwrap());
            }
            u32::from_le_bytes(res[76..80].try_into().unwrap()).clamp(1, 16)
        };
        self.active_slots[sid].pos = pos + accept;
        self.active_slots[sid].df_acc_ema =
            update_df_acc_ema(self.active_slots[sid].df_acc_ema, accept, max_acc);
        self.active_slots[sid].rng_seed =
            self.active_slots[sid].rng_seed.wrapping_add(max_acc as u64);
        self.inc_pen_tokens(bar0, bar1, sid, &out_toks[..accept as usize])?;
        Ok((accept, out_toks, dt))
    }

    /// Multi-Batch DFlash-2 speculative decode (`1 <= L <= 4` concurrent slots in 1 RPC):
    /// - `L == 1`: single-submit fused `g_df16_spec` on `lane_slots[0]`.
    /// - `L == 2..=4`: per-lane 5L draft -> single batched 52L `Nvfp4GemmPf` verify (`B = L*16 <= 64`,
    ///   reading the 15.4 GiB backbone ONCE across all users!) -> per-lane Q2 LM-head + accept + ring commit.
    pub fn step_gl_mb_df16(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
        anchors: &[u32],
    ) -> Result<([u8; 4], [u32; 64], u64), ExecError> {
        let l_cnt = lane_slots.len();
        if !self.df_enabled || l_cnt == 0 || l_cnt > GL_MB_DF16_MAX_LANES || anchors.len() < l_cnt {
            return Err(ExecError::MissingStaticInfo);
        }
        if l_cnt == 1 {
            let (acc, toks, dt) =
                self.step_gl_df16_slot(bar0, bar1, lane_slots[0], anchors[0], &[])?;
            let mut accepts = [0u8; 4];
            let mut out = [0u32; 64];
            accepts[0] = acc as u8;
            out[0..32].copy_from_slice(&toks);
            return Ok((accepts, out, dt));
        }
        self.clear_reanchor(bar0, bar1)?;

        let mut sids = [0usize; GL_MB_DF16_MAX_LANES];
        let mut positions = [0u32; GL_MB_DF16_MAX_LANES];
        for li in 0..l_cnt {
            let sid = lane_slots[li] as usize;
            if sid >= self.num_active_slots || !self.active_slots[sid].df_synced {
                return Err(ExecError::MissingStaticInfo);
            }
            let pos = self.active_slots[sid].pos;
            if pos + (DF_BLOCK_SIZE as u32) > self.max_seq_len {
                return Err(ExecError::MissingStaticInfo);
            }
            sids[li] = sid;
            positions[li] = pos;
        }

        let mut total_dt = 0u64;
        let mut lane_drafts = [[0u32; DF_BLOCK_SIZE]; GL_MB_DF16_MAX_LANES];
        let mut accepts = [0u8; 4];
        let mut out_all = [0u32; 64];

        // Fast path: chain Phase 1 (batched 5L draft + single 60-tok Q2 LM-head) -> Phase 2
        // (DScale + CoRe-Draft DVL-packed 52L target verify: B=32 when moderate acceptance fits
        // in 4 Q_TILE=8 tiles, else B=48/64) -> Phase 3 (Q2 LM-head + on-GPU MbDfAcceptPack +
        // batched single-pass DFlash-2 commit) in ONE SINGLE GPU SUBMIT!
        if self.lm_head_q2_va != 0
            && self.g_mb_df_q2_all.pb_bytes != 0
            && self.g_mb_lm_all.pb_bytes != 0
            && self.g_mb_df_commit_all.pb_bytes != 0
        {
            const OUT_TO_ACCEPT_OFF: usize =
                (scratch::SCALAR_MB_COMMIT_B - scratch::SCALAR_MB_OUT_TOK) as usize;
            const _: () = assert!(
                scratch::SCALAR_MB_COMMIT_B >= scratch::SCALAR_MB_OUT_TOK + 256
                    && OUT_TO_ACCEPT_OFF + 16 <= 320
            );
            let mut emas = [0.0f32; 4];
            for li in 0..l_cnt {
                emas[li] = self.active_slots[sids[li]].df_acc_ema;
            }
            let dvl = if self.g_mb_verify16_b32.pb_bytes != 0 {
                MbDvlLayout::choose(l_cnt, &emas)
            } else {
                MbDvlLayout::full_width(l_cnt)
            };
            let verify_slice = if dvl.total_b <= 32 && self.g_mb_verify16_b32.pb_bytes != 0 {
                self.g_mb_verify16_b32
            } else {
                self.g_mb_verify16
            };
            let total_b = dvl.total_b;
            let total_b_bytes = total_b.to_le_bytes();
            let dvl_hdr_bytes = dvl.encode_bytes();
            let df_body_b_bytes = ((if l_cnt <= 2 { 32 } else { l_cnt * DF_BLOCK_SIZE }) as u32).to_le_bytes();
            let df_q2_cnt = ((l_cnt * DF_NUM_DRAFTS) as u32).to_le_bytes();

            let mut df_meta = [0u8; 48]; // ANCHOR[4] + POS[4] + SLOT[4]
            let mut invt_buf = [0u8; 16];
            let mut seed_buf = [0u8; 32];
            let mut cfg_buf = [0u8; 128];
            let mut mb_meta = [0u8; 512]; // SCALAR_MB_VER_SLOTS (256 B) + SCALAR_MB_VER_POS (256 B)
            for li in 0..GL_MB_DF16_MAX_LANES {
                let src_li = if li < l_cnt { li } else { 0 };
                let sid = sids[src_li];
                let sid_u = sid as u32;
                let base_pos = positions[src_li];
                df_meta[li * 4..li * 4 + 4].copy_from_slice(&anchors[src_li].to_le_bytes());
                df_meta[16 + li * 4..16 + li * 4 + 4].copy_from_slice(&base_pos.to_le_bytes());
                df_meta[32 + li * 4..32 + li * 4 + 4].copy_from_slice(&sid_u.to_le_bytes());
                if li < l_cnt {
                    let s = self.active_slots[sid];
                    invt_buf[li * 4..li * 4 + 4].copy_from_slice(&s.inv_temp.to_le_bytes());
                    seed_buf[li * 8..li * 8 + 8].copy_from_slice(&s.rng_seed.to_le_bytes());
                    let c = s.encode_samp_cfg(self.pen_counts_va, sid);
                    cfg_buf[li * 32..li * 32 + 32].copy_from_slice(&c);
                    let row_base = dvl.lane_base[li] as usize;
                    let k_i = dvl.lane_k[li] as usize;
                    for k in 0..k_i {
                        let idx = row_base + k;
                        mb_meta[idx * 4..idx * 4 + 4].copy_from_slice(&sid_u.to_le_bytes());
                        mb_meta[256 + idx * 4..256 + idx * 4 + 4]
                            .copy_from_slice(&(base_pos + k as u32).to_le_bytes());
                    }
                }
            }
            self.rt.upload_vram_dma_batch(
                bar0,
                bar1,
                &[
                    (self.scratch_va + scratch::SCALAR_BATCH, &total_b_bytes),
                    (self.scratch_va + scratch::SCALAR_MB_DVL_HDR, &dvl_hdr_bytes),
                    (self.scratch_va + scratch::SCALAR_MB_DF_BODY_B, &df_body_b_bytes),
                    (self.scratch_va + scratch::SCALAR_MB_DF_Q2_CNT, &df_q2_cnt),
                    (self.scratch_va + scratch::SCALAR_MB_DF_ANCHOR, &df_meta),
                    (self.scratch_va + scratch::SCALAR_SLOT_INV_TEMP, &invt_buf[..l_cnt * 4]),
                    (self.scratch_va + scratch::SCALAR_SLOT_SEED, &seed_buf[..l_cnt * 8]),
                    (self.scratch_va + scratch::SCALAR_SLOT_SAMP_CFG, &cfg_buf[..l_cnt * 32]),
                    (self.scratch_va + scratch::SCALAR_MB_VER_SLOTS, &mb_meta),
                ],
            )?;

            let df_body_slice = if l_cnt == 2 {
                self.g_mb_df_body_b32
            } else {
                self.g_mb_df_body_b64
            };
            let mut chain = [GraphSlice::default(); 9];
            let mut ns = 0usize;
            chain[ns] = df_body_slice;
            ns += 1;
            chain[ns] = self.g_mb_df_q2_all;
            ns += 1;
            for li in 0..l_cnt {
                chain[ns] = self.g_mb_df_sel[li];
                ns += 1;
            }
            chain[ns] = verify_slice;
            ns += 1;
            chain[ns] = self.g_mb_lm_all;
            ns += 1;
            chain[ns] = self.g_mb_df_commit_all;
            ns += 1;
            total_dt += self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &chain[..ns],
                4_000_000_000,
            )?;

            let dl_len = OUT_TO_ACCEPT_OFF + l_cnt * 4;
            let mut raw = [0u8; OUT_TO_ACCEPT_OFF + GL_MB_DF16_MAX_LANES * 4];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_MB_OUT_TOK,
                &mut raw[..dl_len],
            )?;
            for li in 0..l_cnt {
                let row_base = dvl.lane_base[li] as usize;
                let k_i = dvl.lane_k[li];
                let aoff = OUT_TO_ACCEPT_OFF + li * 4;
                let acc = u32::from_le_bytes(raw[aoff..aoff + 4].try_into().unwrap())
                    .clamp(1, k_i.max(1));
                let out_base = li * DF_BLOCK_SIZE;
                for k in 0..(acc as usize) {
                    let off = (row_base + k) * 4;
                    out_all[out_base + k] =
                        u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
                }
                accepts[li] = acc as u8;
                let sid = sids[li];
                let pos = positions[li];
                self.active_slots[sid].pos = pos + acc;
                self.active_slots[sid].df_acc_ema =
                    update_df_acc_ema(self.active_slots[sid].df_acc_ema, acc, k_i);
                self.active_slots[sid].rng_seed = self.active_slots[sid].rng_seed.wrapping_add(16);
                self.inc_pen_tokens(
                    bar0,
                    bar1,
                    sid,
                    &out_all[out_base..out_base + (acc as usize)],
                )?;
            }
        } else {
            let verify_slice = if l_cnt == 2 && self.g_mb_verify16_b32.pb_bytes != 0 {
                self.g_mb_verify16_b32
            } else {
                self.g_mb_verify16
            };
            let full_dvl = MbDvlLayout::full_width(l_cnt).encode_bytes();
            for li in 0..l_cnt {
                let sid = sids[li];
                let pos = positions[li];
                let s = self.active_slots[sid];
                let mut buf = [0u8; 108];
                buf[0..4].copy_from_slice(&pos.to_le_bytes());
                buf[4..8].copy_from_slice(&(DF_BLOCK_SIZE as u32).to_le_bytes());
                buf[8..12].copy_from_slice(&s.inv_temp.to_le_bytes());
                buf[16..24].copy_from_slice(&s.rng_seed.to_le_bytes());
                buf[92..96].copy_from_slice(&(sid as u32).to_le_bytes());
                buf[96..100].copy_from_slice(&pos.to_le_bytes());
                buf[104..108].copy_from_slice(&anchors[li].to_le_bytes());
                let cfg = s.encode_samp_cfg(self.pen_counts_va, sid);
                self.rt.upload_vram_dma_batch(
                    bar0,
                    bar1,
                    &[
                        (self.scratch_va + scratch::SCALARS, &buf),
                        (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfg),
                    ],
                )?;
                total_dt += self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.g_df16_draft_only],
                    2_000_000_000,
                )?;
                let mut raw = [0u8; DF_BLOCK_SIZE * 4];
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    self.scratch_va + scratch::SCALAR_DRAFT_IDS,
                    &mut raw,
                )?;
                for k in 0..DF_BLOCK_SIZE {
                    lane_drafts[li][k] =
                        u32::from_le_bytes(raw[k * 4..k * 4 + 4].try_into().unwrap());
                }
            }

            let total_b = (l_cnt * DF_BLOCK_SIZE) as u32;
            let total_b_bytes = total_b.to_le_bytes();
            let mut tok_buf = [0u8; GL_MB_DF16_MAX_LANES * DF_BLOCK_SIZE * 4];
            let mut mb_meta = [0u8; 512];
            let mut lane_b_buf = [0u8; GL_MB_DF16_MAX_LANES * 4];
            for li in 0..l_cnt {
                let sid_u = sids[li] as u32;
                let base_pos = positions[li];
                lane_b_buf[li * 4..li * 4 + 4]
                    .copy_from_slice(&(DF_BLOCK_SIZE as u32).to_le_bytes());
                for k in 0..DF_BLOCK_SIZE {
                    let idx = li * DF_BLOCK_SIZE + k;
                    tok_buf[idx * 4..idx * 4 + 4]
                        .copy_from_slice(&lane_drafts[li][k].to_le_bytes());
                    mb_meta[idx * 4..idx * 4 + 4].copy_from_slice(&sid_u.to_le_bytes());
                    mb_meta[256 + idx * 4..256 + idx * 4 + 4]
                        .copy_from_slice(&(base_pos + k as u32).to_le_bytes());
                }
            }
            self.rt.upload_vram_dma_batch(
                bar0,
                bar1,
                &[
                    (self.scratch_va + scratch::SCALAR_BATCH, &total_b_bytes),
                    (self.scratch_va + scratch::SCALAR_MB_DVL_HDR, &full_dvl),
                    (
                        self.scratch_va + scratch::SCALAR_MB_DRAFT_IDS,
                        &tok_buf[..(total_b as usize) * 4],
                    ),
                    (self.scratch_va + scratch::SCALAR_MB_VER_SLOTS, &mb_meta),
                    (self.scratch_va + scratch::SCALAR_MB_LANE_B, &lane_b_buf),
                ],
            )?;
            total_dt += self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[verify_slice],
                4_000_000_000,
            )?;

            for li in 0..l_cnt {
                let sid = sids[li];
                let pos = positions[li];
                let s = self.active_slots[sid];
                let mut buf = [0u8; 108];
                buf[0..4].copy_from_slice(&pos.to_le_bytes());
                buf[4..8].copy_from_slice(&(DF_BLOCK_SIZE as u32).to_le_bytes());
                buf[8..12].copy_from_slice(&s.inv_temp.to_le_bytes());
                buf[16..24].copy_from_slice(&s.rng_seed.to_le_bytes());
                buf[88..92].copy_from_slice(&(DF_BLOCK_SIZE as u32).to_le_bytes());
                buf[92..96].copy_from_slice(&(sid as u32).to_le_bytes());
                buf[96..100].copy_from_slice(&pos.to_le_bytes());
                buf[104..108].copy_from_slice(&anchors[li].to_le_bytes());

                let mut d_raw = [0u8; DF_BLOCK_SIZE * 4];
                for k in 0..DF_BLOCK_SIZE {
                    d_raw[k * 4..k * 4 + 4].copy_from_slice(&lane_drafts[li][k].to_le_bytes());
                }
                let cfg = s.encode_samp_cfg(self.pen_counts_va, sid);
                self.rt.upload_vram_dma_batch(
                    bar0,
                    bar1,
                    &[
                        (self.scratch_va + scratch::SCALARS, &buf),
                        (self.scratch_va + scratch::SCALAR_DRAFT_IDS, &d_raw),
                        (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfg),
                    ],
                )?;

                if li == 0 {
                    total_dt += self.rt.submit_slices_and_wait(
                        bar0,
                        bar1,
                        &[self.g_df16_tail_commit],
                        2_000_000_000,
                    )?;
                } else {
                    total_dt += self.rt.submit_slices_and_wait(
                        bar0,
                        bar1,
                        &[self.g_mb_lane_copy[li - 1], self.g_df16_tail_commit],
                        2_000_000_000,
                    )?;
                }

                let mut res = [0u8; 80];
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    self.scratch_va + scratch::SCALAR_OUT_TOK,
                    &mut res,
                )?;
                for k in 0..DF_BLOCK_SIZE {
                    out_all[li * DF_BLOCK_SIZE + k] =
                        u32::from_le_bytes(res[k * 4..k * 4 + 4].try_into().unwrap());
                }
                let acc = u32::from_le_bytes(res[76..80].try_into().unwrap()).clamp(1, 16);
                accepts[li] = acc as u8;
                self.active_slots[sid].pos = pos + acc;
                self.active_slots[sid].rng_seed = self.active_slots[sid].rng_seed.wrapping_add(16);
                self.inc_pen_tokens(
                    bar0,
                    bar1,
                    sid,
                    &out_all[li * DF_BLOCK_SIZE..li * DF_BLOCK_SIZE + (acc as usize)],
                )?;
            }
        }

        Ok((accepts, out_all, total_dt))
    }

    /// Hybrid Prefill + Multi-Batch DFlash-2 speculative decode (`v0.18.0`, 1 single GPU submit!):
    /// piggybacks `1 <= L <= 3` active DFlash-2 decode slots (`D <= 32` rows at `0..D`) onto a
    /// staged bulk prefill chunk (`P` rows at `D..D+P`, `D + P <= 384`, `skip_df_commit = true`)
    /// so active decoders advance ~5–7 tokens per slot during prefill with zero extra GEMM M-tiles.
    pub fn step_gl_hybrid_pf_dec(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pf_slot_id: u32,
        pf_tok_count: u32,
        lane_slots: &[u32],
        anchors: &[u32],
    ) -> Result<([u8; 4], [u32; 64], u64), ExecError> {
        let l_cnt = lane_slots.len();
        let pf_sid = pf_slot_id as usize;
        if !self.df_enabled
            || self.g_hybrid_pf_dec.pb_bytes == 0
            || pf_sid >= self.num_active_slots
            || pf_tok_count == 0
            || l_cnt == 0
            || l_cnt > 3
            || anchors.len() < l_cnt
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let pf_pos = self.active_slots[pf_sid].pos;
        if pf_pos + pf_tok_count > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        let mut sids = [0usize; 4];
        let mut positions = [0u32; 4];
        let mut emas = [0.0f32; 4];
        for li in 0..l_cnt {
            let sid = lane_slots[li] as usize;
            if sid >= self.num_active_slots || sid == pf_sid || !self.active_slots[sid].df_synced {
                return Err(ExecError::MissingStaticInfo);
            }
            let pos = self.active_slots[sid].pos;
            if pos + (DF_BLOCK_SIZE as u32) > self.max_seq_len {
                return Err(ExecError::MissingStaticInfo);
            }
            sids[li] = sid;
            positions[li] = pos;
            emas[li] = self.active_slots[sid].df_acc_ema;
        }
        let dvl = MbDvlLayout::choose_hybrid(l_cnt, &emas);
        let dec_b = dvl.total_b;
        let combined_b = dec_b + pf_tok_count;
        if combined_b > 384 {
            return Err(ExecError::MissingStaticInfo);
        }
        self.clear_reanchor(bar0, bar1)?;

        const OUT_TO_ACCEPT_OFF: usize =
            (scratch::SCALAR_MB_COMMIT_B - scratch::SCALAR_MB_OUT_TOK) as usize;
        let pf_pos_bytes = pf_pos.to_le_bytes();
        let combined_b_bytes = combined_b.to_le_bytes();
        let pf_sid_bytes = (pf_sid as u32).to_le_bytes();
        let dvl_hdr_bytes = dvl.encode_bytes();
        let df_body_b_bytes =
            ((if l_cnt <= 2 { 32 } else { l_cnt * DF_BLOCK_SIZE }) as u32).to_le_bytes();
        let df_q2_cnt = ((l_cnt * DF_NUM_DRAFTS) as u32).to_le_bytes();
        let mut hyb_pf_hdr = [0u8; 8];
        hyb_pf_hdr[0..4].copy_from_slice(&pf_tok_count.to_le_bytes());
        hyb_pf_hdr[4..8].copy_from_slice(&dec_b.to_le_bytes());

        let mut df_meta = [0u8; 48];
        let mut invt_buf = [0u8; 16];
        let mut seed_buf = [0u8; 32];
        let mut cfg_buf = [0u8; 128];
        let mut mb_meta = [0u8; 512];
        for li in 0..GL_MB_DF16_MAX_LANES {
            let src_li = if li < l_cnt { li } else { 0 };
            let sid = sids[src_li];
            let sid_u = sid as u32;
            let base_pos = positions[src_li];
            df_meta[li * 4..li * 4 + 4].copy_from_slice(&anchors[src_li].to_le_bytes());
            df_meta[16 + li * 4..16 + li * 4 + 4].copy_from_slice(&base_pos.to_le_bytes());
            df_meta[32 + li * 4..32 + li * 4 + 4].copy_from_slice(&sid_u.to_le_bytes());
            if li < l_cnt {
                let s = self.active_slots[sid];
                invt_buf[li * 4..li * 4 + 4].copy_from_slice(&s.inv_temp.to_le_bytes());
                seed_buf[li * 8..li * 8 + 8].copy_from_slice(&s.rng_seed.to_le_bytes());
                let c = s.encode_samp_cfg(self.pen_counts_va, sid);
                cfg_buf[li * 32..li * 32 + 32].copy_from_slice(&c);
                let row_base = dvl.lane_base[li] as usize;
                let k_i = dvl.lane_k[li] as usize;
                for k in 0..k_i {
                    let idx = row_base + k;
                    mb_meta[idx * 4..idx * 4 + 4].copy_from_slice(&sid_u.to_le_bytes());
                    mb_meta[256 + idx * 4..256 + idx * 4 + 4]
                        .copy_from_slice(&(base_pos + k as u32).to_le_bytes());
                }
            }
        }
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALAR_POS, &pf_pos_bytes),
                (self.scratch_va + scratch::SCALAR_BATCH, &combined_b_bytes),
                (self.scratch_va + scratch::SCALAR_ACTIVE_SLOT, &pf_sid_bytes),
                (self.scratch_va + scratch::SCALAR_MB_DVL_HDR, &dvl_hdr_bytes),
                (self.scratch_va + scratch::SCALAR_MB_DF_BODY_B, &df_body_b_bytes),
                (self.scratch_va + scratch::SCALAR_HYB_PF_HDR, &hyb_pf_hdr),
                (self.scratch_va + scratch::SCALAR_MB_DF_Q2_CNT, &df_q2_cnt),
                (self.scratch_va + scratch::SCALAR_MB_DF_ANCHOR, &df_meta),
                (self.scratch_va + scratch::SCALAR_SLOT_INV_TEMP, &invt_buf[..l_cnt * 4]),
                (self.scratch_va + scratch::SCALAR_SLOT_SEED, &seed_buf[..l_cnt * 8]),
                (self.scratch_va + scratch::SCALAR_SLOT_SAMP_CFG, &cfg_buf[..l_cnt * 32]),
                (self.scratch_va + scratch::SCALAR_MB_VER_SLOTS, &mb_meta),
            ],
        )?;

        let df_body_slice = if l_cnt <= 2 {
            self.g_mb_df_body_b32
        } else {
            self.g_mb_df_body_b64
        };
        let mut chain = [GraphSlice::default(); 8];
        let mut ns = 0usize;
        chain[ns] = df_body_slice;
        ns += 1;
        chain[ns] = self.g_mb_df_q2_all;
        ns += 1;
        for li in 0..l_cnt {
            chain[ns] = self.g_mb_df_sel[li];
            ns += 1;
        }
        chain[ns] = self.g_hybrid_pf_dec;
        ns += 1;
        chain[ns] = self.g_mb_lm_all;
        ns += 1;
        chain[ns] = self.g_mb_df_commit_all;
        ns += 1;
        let total_dt = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &chain[..ns], 4_000_000_000)?;

        let dl_len = OUT_TO_ACCEPT_OFF + l_cnt * 4;
        let mut raw = [0u8; OUT_TO_ACCEPT_OFF + GL_MB_DF16_MAX_LANES * 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_MB_OUT_TOK,
            &mut raw[..dl_len],
        )?;
        self.active_slots[pf_sid].pos = pf_pos + pf_tok_count;
        let mut accepts = [0u8; 4];
        let mut out_all = [0u32; 64];
        for li in 0..l_cnt {
            let row_base = dvl.lane_base[li] as usize;
            let k_i = dvl.lane_k[li];
            let aoff = OUT_TO_ACCEPT_OFF + li * 4;
            let acc = u32::from_le_bytes(raw[aoff..aoff + 4].try_into().unwrap())
                .clamp(1, k_i.max(1));
            let out_base = li * DF_BLOCK_SIZE;
            for k in 0..(acc as usize) {
                let off = (row_base + k) * 4;
                out_all[out_base + k] =
                    u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            }
            accepts[li] = acc as u8;
            let sid = sids[li];
            let pos = positions[li];
            self.active_slots[sid].pos = pos + acc;
            self.active_slots[sid].df_acc_ema =
                update_df_acc_ema(self.active_slots[sid].df_acc_ema, acc, k_i);
            self.active_slots[sid].rng_seed = self.active_slots[sid].rng_seed.wrapping_add(16);
            self.inc_pen_tokens(
                bar0,
                bar1,
                sid,
                &out_all[out_base..out_base + (acc as usize)],
            )?;
        }
        Ok((accepts, out_all, total_dt))
    }

    pub fn step_verify(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        batch: u32,
        draft_ids: &[u32; 15],
    ) -> Result<(u32, [u32; 16], [u32; 26], u64), ExecError> {
        let b = (batch as usize).clamp(1, 16);
        let pos = self.active_slots[0].pos;
        if pos + (b as u32) > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &pairs_bytes[..b * self.embed_bytes()],
        )?;
        self.upload_single_scalars(bar0, bar1, 0, pos, b as u32, b as u32)?;
        let mut dt = self.rt.submit_slices_and_wait(bar0, bar1, &[self.g_verify16], 3_000_000_000)?;

        let mut raw = [0u8; 64];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw,
        )?;
        let mut target_toks = [0u32; 16];
        for i in 0..b {
            target_toks[i] = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let mut accept = 1usize;
        for i in 0..b.saturating_sub(1) {
            if target_toks[i] == draft_ids[i] {
                accept += 1;
            } else {
                break;
            }
        }
        self.active_slots[0].pos = pos + (accept as u32);
        self.active_slots[0].rng_seed = self.active_slots[0].rng_seed.wrapping_add(b as u64);
        self.inc_pen_tokens(bar0, bar1, 0, &target_toks[..accept])?;
        self.clear_reanchor(bar0, bar1)?;
        if self.df_enabled {
            dt += self.run_df_commit(bar0, bar1, 0, pos, accept as u32)?;
        }
        Ok((accept as u32, target_toks, [0u32; 26], dt))
    }

    pub fn step_multi_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        lane_slots: &[u32],
        _use_t1: bool,
    ) -> Result<([u32; MAX_BATCH_SLOTS], u64), ExecError> {
        let l = lane_slots.len();
        if l == 0 || l > MAX_BATCH_SLOTS {
            return Err(ExecError::MissingStaticInfo);
        }
        let eb = self.embed_bytes();
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &pairs_bytes[..l * eb],
        )?;

        let mut s_ids = [0u32; 16];
        let mut s_pos = [0u32; 16];
        let mut s_invt = [0f32; 16];
        let mut s_seed = [0u64; 16];
        for (i, &sid_u) in lane_slots.iter().enumerate() {
            let sid = (sid_u as usize).min(self.num_active_slots.saturating_sub(1));
            s_ids[i] = sid as u32;
            s_pos[i] = self.active_slots[sid].pos;
            s_invt[i] = self.active_slots[sid].inv_temp;
            s_seed[i] = self.active_slots[sid].rng_seed;
        }

        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_BATCH,
            &(l as u32).to_le_bytes(),
        )?;
        let mut meta = [0u8; 320]; // 128..448
        let mut samp_cfgs = [0u8; 16 * 32];
        for i in 0..16 {
            meta[i * 4..i * 4 + 4].copy_from_slice(&s_ids[i].to_le_bytes());
            meta[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&s_pos[i].to_le_bytes());
            meta[128 + i * 4..128 + i * 4 + 4].copy_from_slice(&s_invt[i].to_le_bytes());
            meta[192 + i * 8..192 + i * 8 + 8].copy_from_slice(&s_seed[i].to_le_bytes());
        }
        for (i, &sid_u) in lane_slots.iter().enumerate() {
            let sid = (sid_u as usize).min(self.num_active_slots.saturating_sub(1));
            let c = self.active_slots[sid].encode_samp_cfg(self.pen_counts_va, sid);
            samp_cfgs[i * 32..i * 32 + 32].copy_from_slice(&c);
        }
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALAR_SLOT_IDS, &meta),
                (self.scratch_va + scratch::SCALAR_SLOT_SAMP_CFG, &samp_cfgs[..l * 32]),
            ],
        )?;

        let dt = self.rt.submit_slices_and_wait(bar0, bar1, &[self.g_mb_decode], 3_000_000_000)?;
        let mut raw = [0u8; MAX_BATCH_SLOTS * 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw,
        )?;
        let mut out = [0u32; MAX_BATCH_SLOTS];
        for (i, &sid_u) in lane_slots.iter().enumerate() {
            out[i] = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
            let sid = (sid_u as usize).min(self.num_active_slots.saturating_sub(1));
            self.active_slots[sid].pos += 1;
            self.active_slots[sid].rng_seed = self.active_slots[sid].rng_seed.wrapping_add(1);
            self.active_slots[sid].df_synced = false;
            self.inc_pen_tokens(bar0, bar1, sid, &[out[i]])?;
        }
        self.clear_reanchor(bar0, bar1)?;
        Ok((out, dt))
    }

    // -----------------------------------------------------------------------
    // Prefix cache save / restore (fast on-GPU DMA copy)
    // -----------------------------------------------------------------------

    pub fn cache_info(&self) -> (u32, u32, u32, u32, u32, u32, u32) {
        if self.recorded_qmds == 0 {
            return (0, 0, GLOBAL_TOK_KV_BYTES as u32, 0, 0, GL_MAX_BATCH as u32, 0);
        }
        (
            self.num_prefix_slots as u32,
            self.max_seq_len,
            GLOBAL_TOK_KV_BYTES as u32,
            self.prefix_max_seq,
            self.num_active_slots as u32,
            GL_MAX_BATCH as u32,
            self.max_seq_len,
        )
    }

    pub fn save_prefix_slot_from_active(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        active_slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        let ps = slot_id as usize;
        let asid = active_slot_id as usize;
        if ps >= self.num_prefix_slots || asid >= self.num_active_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.active_slots[asid].pos;
        if pos > self.prefix_max_seq {
            return Err(ExecError::MissingStaticInfo);
        }
        let dst_swa = self.prefix_slots[ps].swa_va;
        let dst_glb = self.prefix_slots[ps].global_va;
        let dst_df = self.prefix_slots[ps].df_ring_va;
        let src_swa = self.swa_slots_va + (asid as u64) * SWA_SLOT_KV_BYTES;
        let src_glb = self.global_slots_va + (asid as u64) * self.global_slot_bytes;

        let t0 = chaos::time::now_ns();
        let mut ops = [(0u64, 0u64, 0u64); 16];
        let mut n_ops = 0usize;
        ops[n_ops] = (dst_swa, src_swa, SWA_SLOT_KV_BYTES);
        n_ops += 1;
        let used_layer_bytes = ((pos as u64) * (GLOBAL_KV_ROW_BYTES as u64)).min(self.prefix_layer_bytes);
        if used_layer_bytes > 0 {
            for g in 0..NUM_GLOBAL_LAYERS {
                let dst_loff = (g as u64) * self.prefix_layer_bytes;
                let src_loff = (g as u64) * self.global_layer_bytes;
                ops[n_ops] = (dst_glb + dst_loff, src_glb + src_loff, used_layer_bytes);
                n_ops += 1;
            }
        }
        let save_df = self.df_enabled && dst_df != 0 && self.active_slots[asid].df_synced;
        if save_df {
            let src_df = self.df_ring_va + (asid as u64) * DF_RING_SLOT_BYTES;
            ops[n_ops] = (dst_df, src_df, DF_RING_SLOT_BYTES);
            n_ops += 1;
        }
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        self.prefix_slots[ps].saved_pos = pos;
        self.prefix_slots[ps].valid = true;
        self.prefix_slots[ps].has_df_ring = save_df;
        Ok((pos, chaos::time::now_ns().saturating_sub(t0)))
    }

    pub fn restore_prefix_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        self.restore_prefix_to_slot(bar0, bar1, 0, slot_id, sampling, seed, req_loop_depth)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn restore_prefix_to_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        active_slot_id: u32,
        cache_slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        _req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        let ps = cache_slot_id as usize;
        let asid = active_slot_id as usize;
        if ps >= self.num_prefix_slots || asid >= self.num_active_slots || !self.prefix_slots[ps].valid {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.prefix_slots[ps].saved_pos;
        let src_swa = self.prefix_slots[ps].swa_va;
        let src_glb = self.prefix_slots[ps].global_va;
        let src_df = self.prefix_slots[ps].df_ring_va;
        let dst_swa = self.swa_slots_va + (asid as u64) * SWA_SLOT_KV_BYTES;
        let dst_glb = self.global_slots_va + (asid as u64) * self.global_slot_bytes;

        let t0 = chaos::time::now_ns();
        let mut ops = [(0u64, 0u64, 0u64); 16];
        let mut n_ops = 0usize;
        ops[n_ops] = (dst_swa, src_swa, SWA_SLOT_KV_BYTES);
        n_ops += 1;
        let used_layer_bytes = ((pos as u64) * (GLOBAL_KV_ROW_BYTES as u64)).min(self.prefix_layer_bytes);
        if used_layer_bytes > 0 {
            for g in 0..NUM_GLOBAL_LAYERS {
                let dst_loff = (g as u64) * self.global_layer_bytes;
                let src_loff = (g as u64) * self.prefix_layer_bytes;
                ops[n_ops] = (dst_glb + dst_loff, src_glb + src_loff, used_layer_bytes);
                n_ops += 1;
            }
        }
        let restore_df = self.df_enabled && src_df != 0 && self.prefix_slots[ps].has_df_ring;
        if restore_df {
            let dst_df = self.df_ring_va + (asid as u64) * DF_RING_SLOT_BYTES;
            ops[n_ops] = (dst_df, src_df, DF_RING_SLOT_BYTES);
            n_ops += 1;
        }
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        if restore_df && asid == 0 {
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_CTX_LEN,
                &pos.to_le_bytes(),
            )?;
        }
        self.active_slots[asid] = GlActiveSlot {
            pos,
            inv_temp: if sampling.temperature > 1e-6 {
                1.0 / sampling.temperature
            } else {
                0.0
            },
            rng_seed: if seed == 0 { 1 } else { seed },
            df_synced: !self.df_enabled || restore_df,
            df_acc_ema: 8.0,
            sampling,
        };
        self.zero_pen_slot(bar0, bar1, asid)?;
        self.clear_reanchor(bar0, bar1)?;
        Ok((pos, chaos::time::now_ns().saturating_sub(t0)))
    }

    pub fn evict_prefix_slot(&mut self, slot_id: u32) -> Result<u32, ExecError> {
        let ps = slot_id as usize;
        if ps >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let was = u32::from(self.prefix_slots[ps].valid);
        self.prefix_slots[ps].valid = false;
        self.prefix_slots[ps].saved_pos = 0;
        self.prefix_slots[ps].has_df_ring = false;
        Ok(was)
    }

    fn prefix_slot_regions(&self, slot: GlPrefixSlot) -> ([(u64, u64); 16], usize, u64) {
        let mut regions = [(0u64, 0u64); 16];
        let mut n = 0usize;
        let mut total = 0u64;
        regions[n] = (slot.swa_va, SWA_SLOT_KV_BYTES);
        n += 1;
        total += SWA_SLOT_KV_BYTES;
        let used_layer_bytes = ((slot.saved_pos as u64) * (GLOBAL_KV_ROW_BYTES as u64))
            .min(self.prefix_layer_bytes);
        if used_layer_bytes > 0 {
            for g in 0..NUM_GLOBAL_LAYERS {
                let loff = (g as u64) * self.prefix_layer_bytes;
                regions[n] = (slot.global_va + loff, used_layer_bytes);
                n += 1;
                total += used_layer_bytes;
            }
        }
        if slot.has_df_ring && self.df_enabled && slot.df_ring_va != 0 {
            regions[n] = (slot.df_ring_va, DF_RING_SLOT_BYTES);
            n += 1;
            total += DF_RING_SLOT_BYTES;
        }
        (regions, n, total)
    }

    pub fn export_prefix_meta(&self, slot_id: u32) -> Result<(u32, bool, u64), ExecError> {
        let ps = slot_id as usize;
        if self.header.is_none() || ps >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[ps];
        if !slot.valid || slot.saved_pos == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let (_, _, total_bytes) = self.prefix_slot_regions(slot);
        Ok((slot.saved_pos, slot.has_df_ring, total_bytes))
    }

    pub fn export_prefix_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        byte_offset: u64,
        dst_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        let ps = slot_id as usize;
        let (_, _, total_bytes) = self.export_prefix_meta(slot_id)?;
        let chunk_len = dst_buf.len() as u64;
        if chunk_len == 0
            || chunk_len > 8 * 1024 * 1024
            || byte_offset.checked_add(chunk_len).is_none_or(|e| e > total_bytes)
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[ps];
        let (regions, n_regions, _) = self.prefix_slot_regions(slot);
        let byte_end = byte_offset + chunk_len;
        let t0 = chaos::time::now_ns();
        let mut cursor = 0u64;
        for &(va, len) in &regions[..n_regions] {
            if len == 0 {
                continue;
            }
            let ov_s = cursor.max(byte_offset);
            let ov_e = (cursor + len).min(byte_end);
            if ov_s < ov_e {
                let lo = (ov_s - byte_offset) as usize;
                let hi = (ov_e - byte_offset) as usize;
                self.rt
                    .download_vram_dma(bar0, bar1, va + (ov_s - cursor), &mut dst_buf[lo..hi])?;
            }
            cursor += len;
        }
        let dt_ns = chaos::time::now_ns().saturating_sub(t0);
        Ok((dst_buf.len() as u32, dt_ns))
    }

    pub fn import_prefix_begin(
        &mut self,
        slot_id: u32,
        saved_pos: u32,
        use_t1: bool,
    ) -> Result<(u64, u32), ExecError> {
        let ps = slot_id as usize;
        if self.header.is_none()
            || ps >= self.num_prefix_slots
            || saved_pos == 0
            || saved_pos > self.prefix_max_seq
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let has_df_ring = use_t1 && self.df_enabled && self.prefix_slots[ps].df_ring_va != 0;
        self.prefix_slots[ps].saved_pos = saved_pos;
        self.prefix_slots[ps].has_df_ring = has_df_ring;
        self.prefix_slots[ps].valid = false;
        let (_, _, total_bytes) = self.prefix_slot_regions(self.prefix_slots[ps]);
        Ok((total_bytes, 0))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn import_prefix_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        byte_offset: u64,
        src_buf: &[u8],
        is_final: bool,
    ) -> Result<(u32, u64), ExecError> {
        let ps = slot_id as usize;
        if self.header.is_none() || ps >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[ps];
        if slot.valid || slot.saved_pos == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let (regions, n_regions, total_bytes) = self.prefix_slot_regions(slot);
        let chunk_len = src_buf.len() as u64;
        if chunk_len == 0
            || chunk_len > 8 * 1024 * 1024
            || byte_offset.checked_add(chunk_len).is_none_or(|e| e > total_bytes)
            || (is_final && byte_offset + chunk_len != total_bytes)
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let byte_end = byte_offset + chunk_len;
        let t0 = chaos::time::now_ns();
        let mut ops: [(u64, &[u8]); 16] = [(0, &[]); 16];
        let mut n_ops = 0usize;
        let mut cursor = 0u64;
        for &(va, len) in &regions[..n_regions] {
            if len == 0 {
                continue;
            }
            let ov_s = cursor.max(byte_offset);
            let ov_e = (cursor + len).min(byte_end);
            if ov_s < ov_e {
                let lo = (ov_s - byte_offset) as usize;
                let hi = (ov_e - byte_offset) as usize;
                ops[n_ops] = (va + (ov_s - cursor), &src_buf[lo..hi]);
                n_ops += 1;
            }
            cursor += len;
        }
        if n_ops > 0 {
            self.rt.upload_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        }
        if is_final {
            self.prefix_slots[ps].valid = true;
        }
        let dt_ns = chaos::time::now_ns().saturating_sub(t0);
        Ok((src_buf.len() as u32, dt_ns))
    }

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::ga102::gsp::GspSession) {
        self.rt.shutdown(bar0, session);
    }
}

#[allow(dead_code)]
const _UNUSED_CONSTS: (usize, f32, u64) = (HEAD_DIM, ROPE_THETA, GLOBAL_TOK_KV_BYTES);
#[allow(dead_code)]
const _UNUSED_KV_COPY: usize = size_of::<PGlKvCopy>();
