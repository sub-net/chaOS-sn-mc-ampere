//! Ring-0 Muse-Glimmer-1.5-30B inference engine facade for `AmpereModule` (`GA102`, `sm_86`).

use chaos::dma::DmaAllocator;
use chaos::ga102::gsp::GspSession;
use chaos::ga102::rm_client::ExecError;
use chaos::ga102::runtime::AmpereRuntime;
use chaos::pci::MmioRegion;
use inference::ipc::{EngineKind, MAX_BATCH_SLOTS, SamplingParams};
use inference::qwen4::kernels::HiDraftXferEntry;

use crate::glimmer::GlimmerEngine;

pub const DEFAULT_MAX_SEQ_LEN: u32 = inference::DEFAULT_GL_MAX_SEQ_24G;

pub struct ActiveEngine(pub GlimmerEngine);

impl ActiveEngine {
    pub fn new(
        kind: EngineKind,
        rt: AmpereRuntime,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        kernel_bundle_bytes: &[u8],
    ) -> Result<Self, ExecError> {
        match kind {
            EngineKind::Glimmer => Ok(Self(GlimmerEngine::new(
                rt,
                bar0,
                bar1,
                kernel_bundle_bytes,
            )?)),
            _ => Err(ExecError::InvalidArgument),
        }
    }

    #[inline]
    pub const fn kind(&self) -> EngineKind {
        EngineKind::Glimmer
    }

    #[inline]
    pub fn runtime(&self) -> &AmpereRuntime {
        &self.0.rt
    }

    #[inline]
    pub fn runtime_mut(&mut self) -> &mut AmpereRuntime {
        &mut self.0.rt
    }

    #[inline]
    pub fn embed_bytes(&self) -> usize {
        self.0.embed_bytes()
    }

    #[inline]
    pub fn pair_bytes(&self) -> usize {
        self.0.pair_bytes()
    }

    #[inline]
    pub fn vis_out_hidden(&self) -> usize {
        self.0.vis_out_hidden()
    }

    #[inline]
    pub fn hidraft_page_bytes(&self) -> usize {
        0
    }

    pub fn cache_info(&self) -> (u32, u32, u32, u32, u32, u32, u32) {
        self.0.cache_info()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_model(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dma: &mut DmaAllocator,
        hdr_bytes: &[u8],
        requested_max_seq: u32,
        requested_loop_depth: u32,
        want_vision: bool,
    ) -> Result<(), ExecError> {
        self.0.init_model(
            bar0,
            bar1,
            dma,
            hdr_bytes,
            requested_max_seq,
            requested_loop_depth,
            want_vision,
        )
    }

    pub fn upload_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        self.0.upload_weight_chunk(bar0, bar1, vram_off, bytes)
    }

    pub fn upload_weight_chunk_async(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot: usize,
        vram_off: u64,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        self.0
            .upload_weight_chunk_async(bar0, bar1, slot, vram_off, bytes)
    }

    pub fn finalize_graph(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<usize, ExecError> {
        self.0.finalize_graph(bar0, bar1)
    }

    pub fn reset_session(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        self.0
            .reset_session(bar0, bar1, sampling, seed, req_loop_depth)
    }

    pub fn set_df_mask(
        &mut self,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        _mask_bf16: &[u8],
    ) -> Result<(), ExecError> {
        Err(ExecError::MissingStaticInfo)
    }

    pub fn step_draft(
        &mut self,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        _anchor_id: u32,
        _anchor_bf16: &[u8],
    ) -> Result<([u32; 7], [u8; 7], u64), ExecError> {
        Err(ExecError::MissingStaticInfo)
    }

    pub fn step_verify(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        batch: u32,
        draft_ids: &[u32; 15],
    ) -> Result<(u32, [u32; 16], [u32; 26], u64), ExecError> {
        self.0.step_verify(bar0, bar1, pairs_bytes, batch, draft_ids)
    }

    pub fn save_prefix_slot_from_active(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        active_slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        self.0
            .save_prefix_slot_from_active(bar0, bar1, slot_id, active_slot_id)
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
        self.0
            .restore_prefix_slot(bar0, bar1, slot_id, sampling, seed, req_loop_depth)
    }

    pub fn export_prefix_meta(&self, slot_id: u32) -> Result<(u32, bool, u64), ExecError> {
        self.0.export_prefix_meta(slot_id)
    }

    pub fn export_prefix_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        byte_offset: u64,
        dst_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        self.0
            .export_prefix_chunk(bar0, bar1, slot_id, byte_offset, dst_buf)
    }

    pub fn import_prefix_begin(
        &mut self,
        slot_id: u32,
        saved_pos: u32,
        use_t1: bool,
    ) -> Result<(u64, u32), ExecError> {
        self.0.import_prefix_begin(slot_id, saved_pos, use_t1)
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
        self.0
            .import_prefix_chunk(bar0, bar1, slot_id, byte_offset, src_buf, is_final)
    }

    pub fn evict_prefix_slot(&mut self, slot_id: u32) -> Result<u32, ExecError> {
        self.0.evict_prefix_slot(slot_id)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hidraft_export_pages(
        &mut self,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        _slot_id: u32,
        _start_page: u32,
        _num_pages: u32,
        _dst_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        Err(ExecError::MissingStaticInfo)
    }

    pub fn hidraft_install_pages(
        &mut self,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        _slot_id: u32,
        _entries_in: &[HiDraftXferEntry],
        _page_data: &[u8],
    ) -> Result<u64, ExecError> {
        Err(ExecError::MissingStaticInfo)
    }

    pub fn reset_active_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        self.0
            .reset_active_slot(bar0, bar1, slot_id, sampling, seed, req_loop_depth)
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
        req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        self.0.restore_prefix_to_slot(
            bar0,
            bar1,
            active_slot_id,
            cache_slot_id,
            sampling,
            seed,
            req_loop_depth,
        )
    }

    pub fn step_multi_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        lane_slots: &[u32],
        use_t1: bool,
    ) -> Result<([u32; MAX_BATCH_SLOTS], u64), ExecError> {
        self.0
            .step_multi_batch(bar0, bar1, pairs_bytes, lane_slots, use_t1)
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
        self.0
            .step_slot_prefill(bar0, bar1, slot_id, pairs_bytes, token_count, want_sample)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_mb_df_draft(
        &mut self,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        _lane_slots: &[u32],
        _anchor_ids: &[u32],
        _anchors_bf16: &[u8],
        _k_blk: u32,
    ) -> Result<([[u32; 7]; MAX_BATCH_SLOTS], u64), ExecError> {
        Err(ExecError::MissingStaticInfo)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_mb_df_verify(
        &mut self,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        _lane_slots: &[u32],
        _pairs_bytes: &[u8],
        _draft_ids: &[[u32; 7]; MAX_BATCH_SLOTS],
        _k_blk: u32,
        _use_t1: bool,
    ) -> Result<
        (
            [u32; MAX_BATCH_SLOTS],
            [[u32; 8]; MAX_BATCH_SLOTS],
            [[u32; 26]; MAX_BATCH_SLOTS],
            u64,
        ),
        ExecError,
    > {
        Err(ExecError::MissingStaticInfo)
    }

    pub fn stage_pf_pairs(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_off: u32,
        tok_count: u32,
        pairs_bytes: &[u8],
    ) -> Result<(), ExecError> {
        self.0
            .stage_pf_pairs(bar0, bar1, tok_off, tok_count, pairs_bytes)
    }

    pub fn exec_pf_large(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
        skip_df_commit: bool,
        slot_id: u32,
    ) -> Result<u64, ExecError> {
        self.0
            .exec_pf_large(bar0, bar1, tok_count, skip_df_commit, slot_id)
    }

    pub fn set_mrope(
        &mut self,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        _slot_id: u32,
        _rope_delta: i32,
        _pos_thw_bytes: &[u8],
    ) -> Result<(), ExecError> {
        Err(ExecError::MissingStaticInfo)
    }

    pub fn upload_vis_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        data: &[u8],
    ) -> Result<(), ExecError> {
        self.0.upload_vis_weight_chunk(bar0, bar1, vram_off, data)
    }

    pub fn upload_embed_chunk(
        &mut self,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        _vram_off: u64,
        _data: &[u8],
    ) -> Result<(), ExecError> {
        Err(ExecError::MissingStaticInfo)
    }

    pub fn step_nc_spec(
        &mut self,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        _anchor_tok: u32,
        _depth: u32,
    ) -> Result<(u32, [u32; 8], u64), ExecError> {
        Err(ExecError::MissingStaticInfo)
    }

    pub fn step_nc_df16(
        &mut self,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        _anchor_tok: u32,
        _verify_b: u32,
    ) -> Result<(u32, [u32; 16], u64), ExecError> {
        Err(ExecError::MissingStaticInfo)
    }

    pub fn step_gl_df16_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        anchor_tok: u32,
        suffix_toks: &[u32],
    ) -> Result<(u32, [u32; 32], u64), ExecError> {
        self.0.step_gl_df16_slot(bar0, bar1, slot_id, anchor_tok, suffix_toks)
    }

    pub fn step_gl_mb_df16(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
        anchors: &[u32],
    ) -> Result<([u8; 4], [u32; 64], u64), ExecError> {
        self.0.step_gl_mb_df16(bar0, bar1, lane_slots, anchors)
    }

    pub fn step_gl_hybrid_pf_dec(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pf_slot_id: u32,
        pf_tok_count: u32,
        lane_slots: &[u32],
        anchors: &[u32],
    ) -> Result<([u8; 4], [u32; 64], u64), ExecError> {
        self.0
            .step_gl_hybrid_pf_dec(bar0, bar1, pf_slot_id, pf_tok_count, lane_slots, anchors)
    }

    pub fn step_nc_mb_spec4(
        &mut self,
        _bar0: &MmioRegion,
        _bar1: Option<&MmioRegion>,
        _lane_slots: &[u32],
        _anchors: &[u32],
    ) -> Result<([u8; 4], [u32; 16], u64), ExecError> {
        Err(ExecError::MissingStaticInfo)
    }

    pub fn stage_vis_patches(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        byte_off: u32,
        data: &[u8],
    ) -> Result<(), ExecError> {
        self.0.stage_vis_patches(bar0, bar1, byte_off, data)
    }

    pub fn exec_vis_encode(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        grid_h: u32,
        grid_w: u32,
        out_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        self.0.exec_vis_encode(bar0, bar1, grid_h, grid_w, out_buf)
    }

    pub fn step_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        self.0
            .step_tokens(bar0, bar1, pairs_bytes, token_count, want_sample)
    }

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut GspSession) {
        self.0.shutdown(bar0, session);
    }
}
