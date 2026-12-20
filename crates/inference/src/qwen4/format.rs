//! Binary model layout (`CHQ4NVF4`) shared between the weight packer,
//! bare-metal `virtio-pmem` loader, and `sm_120a` compute dispatch engine.

use core::mem::{align_of, size_of};

pub const MODEL_MAGIC: [u8; 8] = *b"CHQ4NVF4";
pub const MODEL_VERSION: u32 = 7;
/// Maximum decoder layers supported in a single 32 KiB `CHQ4NVF4` v7 header
/// (covers 40L `Qwen4-35B-A3B` and 48L `Qwen3.8-Flash-Next`, up to 64L).
pub const MAX_LAYERS: usize = 64;
pub const LOOP_MAX_PASSES: usize = 3;
pub const LOOP_EXTRA_PASSES: usize = LOOP_MAX_PASSES - 1;
pub const LOOP_NUM_MIXERS: usize = 16;
pub const LOOP_MAX_LORA_SLOTS: usize = 32;
pub const LOOP_LORA_PROJS: usize = 9;
/// `LoopOffsets.flags` bit 0: workspace entry uses `s_hat = ns * rms(anchor)` (`mul_ref_rms`, alesha_v3).
/// Otherwise `s_hat = rms_match(ns, anchor)` (Open-Channel v4).
pub const LOOP_FLAG_SHAT_MUL_REF_RMS: u32 = 1 << 0;
/// `LoopOffsets.flags` bit 1: workspace entry & mixers apply per-stream `rms_match(delta, ref)` (Open-Channel v4).
/// Otherwise `delta` is added unscaled (`alesha_v3`).
pub const LOOP_FLAG_DELTA_RMS_MATCH: u32 = 1 << 1;

pub const DF2_NUM_LAYERS: usize = 5;
pub const DF2_NUM_TAPS: usize = 5;
pub const DF2_WINDOW: u32 = 2048;
pub const DF2_RING_CAP: u32 = 2176;
/// `DFlash2Offsets.flags` bit 0: draft block attention is bidirectional (`is_causal: false`).
pub const DF2_FLAG_NON_CAUSAL: u32 = 1 << 0;
/// `DFlash2Offsets.flags` bit 1: tap 4-stream HC mean at end of completed layer `li == tl`
/// (otherwise tap post-HC-mix `CUR` at start of layer `li == tl + 1`).
pub const DF2_FLAG_TAP_HC_MEAN: u32 = 1 << 1;

/// Offsets (relative to GPU `vram_base_va`) for one DFlash2 sliding-window drafter layer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DFlash2LayerOffsets {
    pub input_layernorm: u64,
    pub post_attention_layernorm: u64,
    pub q_proj: u64,
    pub k_proj: u64,
    pub v_proj: u64,
    pub o_proj: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub gate_proj: u64,
    pub up_proj: u64,
    pub down_proj: u64,
    pub attn_conv_base: u64,
    pub attn_conv_proj: u64,
    pub mlp_conv_base: u64,
    pub mlp_conv_proj: u64,
}

/// Optional embedded DFlash2 block speculative drafter section inside VRAM backbone.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DFlash2Offsets {
    pub present: u32,
    pub mask_token_id: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rope_theta: f32,
    pub target_layers: [u32; DF2_NUM_TAPS],
    pub flags: u32,
    pub fc: u64,
    pub hidden_norm: u64,
    pub norm: u64,
    pub sel_hidden_proj: u64,
    pub sel_pred_codebook: u64,
    pub sel_succ_codebook: u64,
    pub layers: [DFlash2LayerOffsets; DF2_NUM_LAYERS],
}

/// Per-layer rank-16 BF16 LoRA projection offsets (relative to `vram_base_va`; `0` = absent).
///
/// Projection slot mapping (`0..9`):
/// - GDN layers: `[0]=in_proj_qkv, [1]=in_proj_z, [2]=in_proj_a, [3]=in_proj_b, [4]=out_proj,
///                [5]=mlp.gate, [6]=shared.gate_proj, [7]=shared.up_proj, [8]=shared.down_proj`
/// - QSA layers: `[0]=q_proj, [1]=k_proj, [2]=v_proj, [3]=0, [4]=o_proj,
///                [5]=mlp.gate, [6]=shared.gate_proj, [7]=shared.up_proj, [8]=shared.down_proj`
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LoopLayerLoraOffsets {
    /// `[lora_rank, K]` BF16 row-major (`a_t` transposed).
    pub a: [u64; LOOP_LORA_PROJS],
    /// `[N, lora_rank]` BF16 row-major (`b_eff_t` transposed).
    pub b: [u64; LOOP_LORA_PROJS],
}

/// Optional embedded Looped-Qwen4 / Looped-Qwen3.8 recurrence adapter inside VRAM backbone.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LoopOffsets {
    pub present: u32,
    pub num_passes: u32,
    pub core_start: u32,
    pub core_end: u32,
    pub rank: u32,
    pub num_mixers: u32,
    pub lora_rank: u32,
    pub flags: u32,
    pub mixer_layers: [u32; LOOP_NUM_MIXERS],
    /// Core extra-pass (`pass >= 1`) LoRA slot index per decoder layer (`0xFF` = none).
    pub lora_slot_core: [u8; MAX_LAYERS],
    /// Coda (`depth > 1`) LoRA slot index per decoder layer (`0xFF` = none).
    pub lora_slot_coda: [u8; MAX_LAYERS],
    /// `[rank, 2*hc_dim]` BF16 row-major (`workspace_entry.entry_a_t` transposed).
    pub entry_a: u64,
    /// `[hc_dim, rank]` BF16 row-major (`workspace_entry.entry_b_t` transposed).
    pub entry_b: u64,
    /// `[4, H]` F32 pre-folded `1.0 + norm_a.weight`.
    pub norm_a_1p: u64,
    /// `[4, H]` F32 pre-folded `1.0 + norm_s.weight`.
    pub norm_s_1p: u64,
    /// `[4, H]` F32 `tanh(gs)` per extra pass `p = 1..=2`.
    pub gs_tanh: [u64; LOOP_EXTRA_PASSES],
    /// `[4, H]` F32 `gm` (`tanh(gm)` for v4, raw `gm` for alesha_v3) per extra pass.
    pub gm_tanh: [u64; LOOP_EXTRA_PASSES],
    /// `[rank, hc_dim]` BF16 row-major (`mixer.{lid}.mix_a_t` transposed).
    pub mix_a: [u64; LOOP_NUM_MIXERS],
    /// `[hc_dim, rank]` BF16 row-major (`mixer.{lid}.mix_b_t` transposed).
    pub mix_b: [u64; LOOP_NUM_MIXERS],
    /// `[4, H]` F32 pre-folded `1.0 + mixer.{lid}.norm.weight`.
    pub mix_norm_1p: [u64; LOOP_NUM_MIXERS],
    /// `[4, H]` F32 `gamma` (`tanh(gamma)` for v4, raw `gamma` for alesha_v3) per extra pass/mixer.
    pub gamma_tanh: [[u64; LOOP_NUM_MIXERS]; LOOP_EXTRA_PASSES],
    /// `[4, H]` F32 `1 + dkappa` (`1 + tanh(dkappa)` for v4, raw for alesha_v3) per extra pass/mixer.
    pub one_plus_dkappa_tanh: [[u64; LOOP_NUM_MIXERS]; LOOP_EXTRA_PASSES],
    pub lora_slots: [LoopLayerLoraOffsets; LOOP_MAX_LORA_SLOTS],
}

/// Offsets (relative to GPU `vram_base_va`) for one decoder layer's weights.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LayerOffsets {
    pub attn_hc_norm: u64,
    pub attn_hc_down: u64,
    pub attn_hc_up: u64,
    pub attn_hc_inject: u64,

    pub mlp_hc_norm: u64,
    pub mlp_hc_down: u64,
    pub mlp_hc_up: u64,
    pub mlp_hc_inject: u64,

    /// Attention weights:
    /// - Full attention (QSA): `[q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, 0, 0, 0]`
    /// - Linear attention (GDN): `[in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, conv1d, a_log_f32, dt_bias_f32, norm, out_proj]`
    pub attn: [u64; 9],

    pub router: u64,
    pub shared_gate_proj: u64,
    pub shared_up_proj: u64,
    pub shared_down_proj: u64,
    pub shared_expert_gate: u64,

    /// Contiguous `[num_experts]` NVFP4 stacks: `[w_u8][s_fp8][s2_f32]` for gate, up, and down.
    pub exp_gate_base: u64,
    pub exp_up_base: u64,
    pub exp_down_base: u64,
}

/// Fixed 16 KiB-bounded header at byte 0 of `qwen4-35b-a3b-nvfp4.chaosbin`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ModelHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub hc_count: u32,
    pub hc_lowrank: u32,
    pub vocab_size: u32,
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate_size: u32,
    pub shared_intermediate_size: u32,
    pub num_attn_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub linear_num_k_heads: u32,
    pub linear_num_v_heads: u32,
    pub linear_head_dim: u32,
    pub linear_conv_k: u32,
    pub ple_layer_idx: u32,
    pub ple_ngram_size: u32,
    pub ple_heads_per_ngram: u32,
    pub ple_conv_k: u32,
    pub ple_eos_token_id: u32,
    pub _pad0: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub ple_weight_scale: f32,
    pub _pad1: u32,
    pub layer_is_full_attn: u64,
    pub ple_multipliers: [i64; 3],
    pub ple_head_offsets: [i64; 16],
    pub ple_head_vocab_sizes: [i64; 16],
    pub vram_file_off: u64,
    pub vram_total_bytes: u64,
    pub final_hc_norm: u64,
    pub final_hc_down: u64,
    pub final_hc_up: u64,
    pub lm_head: u64,
    pub ple_key_proj: u64,
    pub ple_value_proj: u64,
    pub ple_norm_key: u64,
    pub ple_norm_query: u64,
    pub ple_norm_conv: u64,
    pub ple_conv1d: u64,
    pub embed_tokens_file_off: u64,
    pub ple_table_file_off: u64,
    pub ple_table_rows: u64,
    pub _reserved: u64,
    pub layers: [LayerOffsets; MAX_LAYERS],
    pub dflash2: DFlash2Offsets,
    pub loop_adapter: LoopOffsets,
}

const _: () = {
    assert!(size_of::<LayerOffsets>() == 200);
    assert!(size_of::<DFlash2LayerOffsets>() == 120);
    assert!(size_of::<DFlash2Offsets>() == 704);
    assert!(size_of::<LoopLayerLoraOffsets>() == 144);
    assert!(size_of::<LoopOffsets>() == 5792);
    assert!(size_of::<ModelHeader>() <= 32768);
    assert!(align_of::<ModelHeader>() == 8);
};

impl ModelHeader {
    /// Validate and return a zero-copy reference to `ModelHeader` from a `virtio-pmem` slice.
    pub fn from_bytes(bytes: &[u8]) -> Option<&Self> {
        if bytes.len() < size_of::<Self>() {
            return None;
        }
        if !(bytes.as_ptr() as usize).is_multiple_of(align_of::<Self>()) {
            return None;
        }
        // SAFETY: Alignment and length checked; `ModelHeader` is plain POD integers/floats.
        let hdr = unsafe { &*(bytes.as_ptr() as *const Self) };
        if hdr.magic != MODEL_MAGIC || hdr.version != MODEL_VERSION {
            return None;
        }
        let nl = hdr.num_layers as usize;
        if nl == 0 || nl > MAX_LAYERS {
            return None;
        }
        if hdr.hidden_size < 512
            || hdr.hidden_size > 2560
            || (hdr.hidden_size & 255) != 0
            || hdr.vocab_size == 0
            || hdr.hc_count != 4
            || hdr.hc_lowrank == 0
            || hdr.hc_lowrank > 512
            || (hdr.hc_lowrank & 31) != 0
            || hdr.num_experts == 0
            || hdr.num_experts > 512
            || hdr.num_experts_per_tok == 0
            || hdr.num_experts_per_tok > 12
            || hdr.head_dim != 256
            || hdr.linear_head_dim != 128
            || hdr.linear_num_k_heads == 0
            || hdr.linear_num_v_heads == 0
            || (hdr.linear_num_v_heads % hdr.linear_num_k_heads) != 0
            || hdr.num_kv_heads != 2
            || hdr.num_attn_heads == 0
            || (hdr.num_attn_heads % hdr.num_kv_heads) != 0
            || (hdr.num_attn_heads / hdr.num_kv_heads) > 16
        {
            return None;
        }
        for &vs in &hdr.ple_head_vocab_sizes {
            if vs <= 0 {
                return None;
            }
        }
        Some(hdr)
    }

    #[inline]
    pub const fn is_full_attn(&self, layer: usize) -> bool {
        layer < 64 && ((self.layer_is_full_attn >> layer) & 1) != 0
    }

    #[inline]
    pub const fn hc_dim(&self) -> u32 {
        self.hc_count * self.hidden_size
    }

    #[inline]
    pub const fn embed_bytes(&self) -> usize {
        (self.hidden_size as usize) * 2
    }

    #[inline]
    pub const fn pair_bytes(&self) -> usize {
        (self.hidden_size as usize) * 4
    }

    #[inline]
    pub const fn ple_head_dim(&self) -> usize {
        (self.hidden_size as usize) / 16
    }

    #[inline]
    pub const fn gdn_qkv_dim(&self) -> u32 {
        (2 * self.linear_num_k_heads + self.linear_num_v_heads) * self.linear_head_dim
    }

    #[inline]
    pub const fn gdn_v_dim(&self) -> u32 {
        self.linear_num_v_heads * self.linear_head_dim
    }

    #[inline]
    pub const fn qsa_q_dim(&self) -> u32 {
        self.num_attn_heads * self.head_dim
    }

    #[inline]
    pub const fn qsa_kv_dim(&self) -> u32 {
        self.num_kv_heads * self.head_dim
    }

    #[inline]
    pub const fn qsa_q_per_kv(&self) -> u32 {
        self.num_attn_heads / self.num_kv_heads
    }

    #[inline]
    pub const fn df2_ring_layer_stride(&self) -> u64 {
        let kv = if self.dflash2.num_kv_heads != 0 {
            self.dflash2.num_kv_heads as u64
        } else {
            2
        };
        let hd = if self.dflash2.head_dim != 0 {
            self.dflash2.head_dim as u64
        } else {
            128
        };
        // FP8 E4M3FN (1 B/elem) per-layer ring stride for DFlash2 K or V.
        (DF2_RING_CAP as u64) * kv * hd
    }
}

/// Decode one IEEE-like FP8 E4M3FN byte (`S1 E4 M3`, bias=7, no inf, 0x7F/0xFF=NaN) to `f32`.
#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b >> 7) as u32) << 31;
    let exp = ((b >> 3) & 0xF) as i32;
    let mant = (b & 0x7) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: (-1)^s * 2^-6 * (mant / 8) = mant * 2^-9
        let v = (mant as f32) * (1.0 / 512.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 15 && mant == 7 {
        return 0.0;
    }
    let f32_exp = ((exp - 7 + 127) as u32) << 23;
    let f32_mant = mant << 20;
    f32::from_bits(sign | f32_exp | f32_mant)
}

/// Convert `f32` to BF16 (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
}

/// Compute Layer 1 PLE n-gram row indices (`16` rows = 8 bigrams + 8 trigrams) for token `cur_tok`,
/// given the previous 2 tokens `(prev2, prev1)` in the current segment (reset to `eos` at start/EOS).
pub fn ple_ngram_rows(
    hdr: &ModelHeader,
    prev2: u32,
    prev1: u32,
    cur_tok: u32,
    out_rows: &mut [u64; 16],
) {
    let eos = hdr.ple_eos_token_id as i64;
    let t0 = cur_tok as i64;
    let t1 = if t0 == eos { eos } else { prev1 as i64 };
    let t2 = if t0 == eos || t1 == eos { eos } else { prev2 as i64 };

    let m0 = hdr.ple_multipliers[0];
    let m1 = hdr.ple_multipliers[1];
    let m2 = hdr.ple_multipliers[2];

    let mix2 = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
    let mix3 = mix2 ^ t2.wrapping_mul(m2);

    for h in 0..8 {
        let v = hdr.ple_head_vocab_sizes[h];
        let o = hdr.ple_head_offsets[h];
        out_rows[h] = (mix2.rem_euclid(v) + o) as u64;
    }
    for h in 8..16 {
        let v = hdr.ple_head_vocab_sizes[h];
        let o = hdr.ple_head_offsets[h];
        out_rows[h] = (mix3.rem_euclid(v) + o) as u64;
    }
}

/// Build a 256-entry lookup table mapping FP8 E4M3 bytes directly to scaled BF16 (`u16`).
pub fn build_ple_lut(weight_scale: f32) -> [u16; 256] {
    let mut lut = [0u16; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = f32_to_bf16(fp8_e4m3_to_f32(i as u8) * weight_scale);
    }
    lut
}

/// Fast LUT-accelerated Layer 1 PLE lookup directly into a `hidden_size * 2` little-endian BF16 buffer.
/// Prefetches all 16 random shard rows ahead of conversion so DRAM misses overlap via MLP.
pub fn ple_lookup_bf16_bytes(
    hdr: &ModelHeader,
    pmem: &[u8],
    lut: &[u16; 256],
    prev2: u32,
    prev1: u32,
    cur_tok: u32,
    out_bf16_bytes: &mut [u8],
) {
    let mut rows = [0u64; 16];
    ple_ngram_rows(hdr, prev2, prev1, cur_tok, &mut rows);
    let table_base = hdr.ple_table_file_off as usize;
    let hdim = hdr.ple_head_dim();
    let dst_head_bytes = hdim * 2;
    let mut src_offs = [0usize; 16];
    for h in 0..16 {
        src_offs[h] = table_base + (rows[h] as usize) * hdim;
    }
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        let base_ptr = pmem.as_ptr();
        for &off in &src_offs {
            if off + hdim <= pmem.len() {
                unsafe {
                    _mm_prefetch(base_ptr.add(off).cast::<i8>(), _MM_HINT_T0);
                    if hdim > 64 {
                        _mm_prefetch(base_ptr.add(off + 64).cast::<i8>(), _MM_HINT_T0);
                    }
                    if hdim > 128 {
                        _mm_prefetch(base_ptr.add(off + 128).cast::<i8>(), _MM_HINT_T0);
                    }
                }
            }
        }
    }
    for (h, &src_off) in src_offs.iter().enumerate() {
        let src = &pmem[src_off..src_off + hdim];
        let dst_ptr = out_bf16_bytes[h * dst_head_bytes..(h + 1) * dst_head_bytes].as_mut_ptr();
        // SAFETY: `dst` has length `hdim * 2`, so writing `hdim` unaligned `u16`s stays in bounds.
        unsafe {
            let mut p = dst_ptr.cast::<u16>();
            for &b in src {
                core::ptr::write_unaligned(p, lut[b as usize].to_le());
                p = p.add(1);
            }
        }
    }
}
