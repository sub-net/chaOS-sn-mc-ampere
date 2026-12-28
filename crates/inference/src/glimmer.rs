//! Meta Muse Glimmer 1.5 30B (`CHGL4NV4` v1 / `CHGLKERN` v1) binary model format,
//! `sm_120a` kernel descriptor ABI, and scratch/KV layouts.
//!
//! Architecture (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `-assistant`):
//! - 52-layer dense causal transformer: `H=6656`, `inter=19968`, `Q=32`, `KV=2`, `hd=128`, `V=202,048`.
//! - 3:1 hybrid attention: 39 SWA-2048 NeoX-RoPE (`theta=500,000`) layers + 13 Global NoPE layers
//!   (`layer_idx % 4 == 3`).
//! - Scaleless QK RMSNorm (`eps=1e-5`) with `qk_scale_factor = 3.87` (`attn_scale = 3.87 / sqrt(128)`),
//!   sigmoid attention output gate (`self_attn.gate_proj`), 4 centered RMSNorms per layer (`+1.0`
//!   folded at pack time; `eps=1e-5` pre, `eps=1e-8` post), standard final RMSNorm (`eps=1e-5`),
//!   normed token embeddings (scaleless RMSNorm for target; raw un-normed for DFlash-2), and
//!   `20.0 * tanh(logits * (0.19611613513818404 / 20.0))` logit scaling + softcap.
//! - Native QAD NVFP4 weights (bit-exact raw ModelOpt E2M1 + FP8 E4M3FN block-16 scales + `weight_scale_2`)
//!   for all 52 target layers, `embed_tokens`, `lm_head`, and the 5-layer DFlash-2 (`block_size=16`)
//!   block-diffusion drafter with dynamic 2-tap group-16 convolutions and bilinear `CandidateSelector`.

use core::mem::size_of;

pub use crate::bundle::KernelMeta;

pub const MODEL_MAGIC: [u8; 8] = *b"CHGL4NV4";
pub const MODEL_VERSION: u32 = 1;

pub const FLAG_HAS_DFLASH2: u32 = 1 << 0;
pub const FLAG_HAS_VISION: u32 = 1 << 1;

pub const KERNEL_MAGIC: [u8; 8] = *b"CHGLKERN";
pub const KERNEL_VERSION: u32 = 21;
pub const NUM_KERNELS: usize = 57;

pub const HIDDEN_SIZE: usize = 6656;
pub const INTERMEDIATE_SIZE: usize = 19_968;
pub const VOCAB_SIZE: usize = 202_048;
pub const NUM_LAYERS: usize = 52;
pub const NUM_SWA_LAYERS: usize = 39;
pub const NUM_GLOBAL_LAYERS: usize = 13;
pub const Q_HEADS: usize = 32;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = Q_HEADS * HEAD_DIM; // 4,096
pub const KV_DIM: usize = KV_HEADS * HEAD_DIM; // 256
pub const QKVG_DIM: usize = Q_DIM + KV_DIM + KV_DIM + Q_DIM; // 8,704
pub const GATE_UP_DIM: usize = 2 * INTERMEDIATE_SIZE; // 39,936
pub const SWA_WINDOW: usize = 2048;

pub const ROPE_THETA: f32 = 500_000.0;
pub const RMS_NORM_EPS: f32 = 1e-5;
pub const POST_NORM_EPS: f32 = 1e-8;
/// `3.87 / sqrt(128.0)` — matches `MuseGlimmerTextAttention` (`qk_scale_factor * head_dim**-0.5`).
pub const QK_ATTN_SCALE: f32 = 0.342_062_9;
/// `1 / sqrt(6656 / 256) = 1 / sqrt(26)`.
pub const OUTPUT_MULTIPLIER: f32 = 0.196_116_14;
pub const LOGIT_SOFTCAP: f32 = 20.0;

pub const BOS_TOKEN_ID: u32 = 200_000;
pub const EOS_TOKEN_ID: u32 = 200_001;
pub const EOM_TOKEN_ID: u32 = 200_007;
pub const EOT_TOKEN_ID: u32 = 200_008;
pub const PAD_TOKEN_ID: u32 = 200_018;

// DFlash-2 assistant constants (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`).
pub const DF_NUM_LAYERS: usize = 5;
pub const DF_NUM_TAPS: usize = 5;
pub const DF_TARGET_LAYERS: [u32; DF_NUM_TAPS] = [1, 13, 25, 37, 49];
pub const DF_BLOCK_SIZE: usize = 16; // 1 anchor + 15 draft tokens
pub const DF_NUM_DRAFTS: usize = DF_BLOCK_SIZE - 1; // 15
pub const DF_MASK_TOKEN_ID: u32 = 201_818;
pub const DF_Q_HEADS: usize = 32;
pub const DF_KV_HEADS: usize = 8;
pub const DF_HEAD_DIM: usize = 128;
pub const DF_Q_DIM: usize = DF_Q_HEADS * DF_HEAD_DIM; // 4,096
pub const DF_KV_DIM: usize = DF_KV_HEADS * DF_HEAD_DIM; // 1,024
pub const DF_QKV_DIM: usize = DF_Q_DIM + 2 * DF_KV_DIM; // 6,144
pub const DF_SWA_WINDOW: usize = 2048;
pub const DF_CONV_TAPS: usize = 2;
pub const DF_CONV_GROUP: usize = 16;
pub const DF_CONV_GROUPS: usize = HIDDEN_SIZE / DF_CONV_GROUP; // 416
pub const DF_CONV_PROJ_DIM: usize = 2 * DF_CONV_TAPS * DF_CONV_GROUPS; // 1,664
pub const DF_SEL_RANK: usize = 256;
pub const DF_SEL_TOPK: usize = 16;

pub const LAYER_KIND_SWA: u32 = 0;
pub const LAYER_KIND_GLOBAL: u32 = 1;

/// Maximum prefill micro-batch size for the scratch arena.
pub const GL_MAX_BATCH: usize = 512;
/// Maximum concurrent continuous-batching active slots.
pub const GL_MAX_ACTIVE_SLOTS: usize = 8;
/// Stage-1 LM head grid size (`12 * 82` = 984 CTAs; zero tail wave on RTX 3090 82 SMs).
pub const LM_HEAD_GRID: u32 = 984;
/// Maximum simultaneous tokens sampled in one `LmHeadSample1/2` pass (DFlash-2 B=16 verify).
pub const GL_MAX_SAMPLE_BATCH: usize = 16;

/// Basalt 2-bit per-32-group LM-head proxy geometry (`202,048 x 6,656` -> `320.6 + 80.2 = 400.8 MiB`).
pub const GL_Q2_TILES: usize = VOCAB_SIZE / 32; // 6,314
/// 256-byte aligned per-slot `u8[VOCAB_SIZE]` generated-token penalty count stride (`202,240 B`).
pub const PEN_SLOT_STRIDE: usize = (VOCAB_SIZE + 255) & !255;
pub const GL_Q2_NW4: usize = HIDDEN_SIZE / 64;  // 104
pub const GL_Q2_NB: usize = HIDDEN_SIZE / 32;   // 208
pub const GL_Q2_DATA_BYTES: u64 = (GL_Q2_TILES * GL_Q2_NW4 * 32 * 16) as u64; // 336,207,872 B
pub const GL_Q2_SCALE_BYTES: u64 = (GL_Q2_TILES * GL_Q2_NW4 * 32 * 4) as u64; //  84,051,968 B
pub const GL_Q2_CAND_PER_CTA: u32 = 2;

/// Per-token BF16 KV row bytes for one SWA-2048 layer (`K[256] + V[256]` BF16 = `1,024 B`).
pub const KV_ROW_BYTES: usize = 2 * KV_DIM * 2; // 1,024 B
/// Per-token MpFA QK4V8 + BitDecoding-FP4 WHT-16 KV row bytes for one Global-NoPE layer:
/// 2 KV heads x (64 B K-NVFP4 + 8 B K-UE4M3 + 8 B pad + 128 B V-FP8 + 16 B V-FP32) = 448 B (2.29x smaller!).
pub const GLOBAL_KV_ROW_BYTES: usize = 448;
/// Per-slot SWA-2048 KV bytes across all 39 SWA layers (`39 * 2048 * 1024 = 81,788,928 B = 78.0 MiB`).
pub const SWA_SLOT_KV_BYTES: u64 = (NUM_SWA_LAYERS * SWA_WINDOW * KV_ROW_BYTES) as u64;
/// Per-token global QK4V8 KV bytes across all 13 global layers (`13 * 448 = 5,824 B/tok`).
pub const GLOBAL_TOK_KV_BYTES: u64 = (NUM_GLOBAL_LAYERS * GLOBAL_KV_ROW_BYTES) as u64;
/// Per-slot DFlash-2 FP8 E4M3FN KV ring bytes across all 5 layers:
/// `5 * 2048 * (K[1024] + V[1024] + 2*8*f32 scales -> 2112 B/row) = 21,626,880 B (~20.6 MiB)`.
pub const DF_KV_ROW_BYTES: usize = 2 * DF_KV_DIM + 2 * DF_KV_HEADS * 4; // 2,048 + 64 = 2,112 B
pub const DF_RING_SLOT_BYTES: u64 = (DF_NUM_LAYERS * DF_SWA_WINDOW * DF_KV_ROW_BYTES) as u64;

/// Offsets (relative to GPU `weights_va`) for one target decoder layer (`120 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerLayerOffsets {
    pub layer_kind: u32,    // 0 = SWA-2048 + RoPE, 1 = Global + NoPE
    pub kv_layer_idx: u32,  // 0..38 (SWA) or 0..12 (Global)
    pub w_qkvg_s2: f32,     // shared weight_scale_2 for fused [q, k, v, gate]
    pub w_o_s2: f32,        // weight_scale_2 for o_proj
    pub w_gu_s2: f32,       // shared weight_scale_2 for fused [gate, up]
    pub w_down_s2: f32,     // weight_scale_2 for down_proj
    // Pre-centered (+1.0 folded at pack time) FP32 RMSNorm weights [6656]
    pub in_norm: u64,
    pub post_attn_norm: u64,
    pub pre_ffn_norm: u64,
    pub post_ffn_norm: u64,
    // Raw ModelOpt NVFP4 data (E2M1 u8) and block-16 scales (FP8 E4M3FN u8)
    pub w_qkvg_data: u64,   // [8704, 3328]
    pub w_qkvg_scale: u64,  // [8704, 416]
    pub w_o_data: u64,      // [6656, 2048]
    pub w_o_scale: u64,     // [6656, 256]
    pub w_gu_data: u64,     // [39936, 3328]
    pub w_gu_scale: u64,    // [39936, 416]
    pub w_down_data: u64,   // [6656, 9984]
    pub w_down_scale: u64,  // [6656, 1248]
}

impl Default for GlimmerLayerOffsets {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Offsets (relative to GPU `weights_va`) for one DFlash-2 drafter layer (`144 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerDfLayerOffsets {
    pub w_qkv_s2: f32,
    pub w_o_s2: f32,
    pub w_gu_s2: f32,
    pub w_down_s2: f32,
    // Standard (non-centered) FP32 RMSNorm weights
    pub in_norm: u64,        // [6656]
    pub post_attn_norm: u64, // [6656]
    pub q_norm: u64,         // [128]
    pub k_norm: u64,         // [128]
    // Dynamic 2-tap group-16 convolutions (BF16)
    pub attn_conv_base: u64, // [2, 2, 6656] BF16
    pub attn_conv_proj: u64, // [1664, 6656] BF16
    pub mlp_conv_base: u64,  // [2, 2, 6656] BF16
    pub mlp_conv_proj: u64,  // [1664, 6656] BF16
    // Raw ModelOpt W4A16 NVFP4 weights
    pub w_qkv_data: u64,     // [6144, 3328]
    pub w_qkv_scale: u64,    // [6144, 416]
    pub w_o_data: u64,       // [6656, 2048]
    pub w_o_scale: u64,      // [6656, 256]
    pub w_gu_data: u64,      // [39936, 3328]
    pub w_gu_scale: u64,     // [39936, 416]
    pub w_down_data: u64,    // [6656, 9984]
    pub w_down_scale: u64,   // [6656, 1248]
}

impl Default for GlimmerDfLayerOffsets {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Embedded DFlash-2 drafter header section (`824 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerDFlash2Offsets {
    pub present: u32,
    pub block_size: u32,         // 16
    pub mask_token_id: u32,      // 201,818
    pub selector_rank: u32,      // 256
    pub selector_top_k: u32,     // 16
    pub target_layers: [u32; DF_NUM_TAPS], // [1, 13, 25, 37, 49] (captured post-layer)
    pub fc_s2: f32,
    pub _pad: u32,
    pub fc_data: u64,            // [6656, 16640] NVFP4
    pub fc_scale: u64,           // [6656, 2080] FP8
    pub hidden_norm: u64,        // [6656] FP32
    pub final_norm: u64,         // [6656] FP32
    pub sel_hidden_proj: u64,    // [256, 6656] BF16
    pub sel_pred_codebook: u64,  // [202048, 256] BF16
    pub sel_succ_codebook: u64,  // [202048, 256] BF16
    pub layers: [GlimmerDfLayerOffsets; DF_NUM_LAYERS],
}

impl Default for GlimmerDFlash2Offsets {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Fixed binary header at byte 0 of `muse-glimmer-1.5-30b-nvfp4-df2.chaosbin`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub vocab_size: u32,
    pub num_layers: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub sliding_window: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub eom_token_id: u32,
    pub eot_token_id: u32,
    pub rope_theta: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub embed_s2: f32,
    pub lm_head_s2: f32,
    pub vram_file_off: u64,
    pub vram_total_bytes: u64,
    pub embed_file_off: u64,    // Optional host Region B BF16 embed table (0 if GPU-only)
    pub embed_total_bytes: u64,
    // Global target weights inside Region A (GDDR7)
    pub embed_data_off: u64,    // [202048, 3328] NVFP4
    pub embed_scale_off: u64,   // [202048, 416] FP8
    pub final_norm_off: u64,    // [6656] FP32 (standard non-centered)
    pub lm_head_data_off: u64,  // [202048, 3328] NVFP4
    pub lm_head_scale_off: u64, // [202048, 416] FP8
    pub _reserved: [u64; 7],
    pub dflash2: GlimmerDFlash2Offsets,
    pub layers: [GlimmerLayerOffsets; NUM_LAYERS],
}

impl GlimmerHeader {
    pub const SIZE: usize = size_of::<Self>();

    pub fn from_bytes(bytes: &[u8]) -> Option<&Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        if bytes[0..8] != MODEL_MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
        if ver != MODEL_VERSION {
            return None;
        }
        // SAFETY: `GlimmerHeader` is `#[repr(C)]` POD with validated magic/version and length.
        let hdr = unsafe { &*(bytes.as_ptr() as *const Self) };
        if hdr.num_layers == 0
            || hdr.num_layers as usize > NUM_LAYERS
            || hdr.hidden_size as usize != HIDDEN_SIZE
            || hdr.intermediate_size as usize != INTERMEDIATE_SIZE
            || hdr.vocab_size as usize != VOCAB_SIZE
        {
            return None;
        }
        Some(hdr)
    }

    #[inline]
    pub const fn embed_bytes(&self) -> usize {
        (self.hidden_size as usize) * 2
    }

    #[inline]
    pub const fn has_dflash2(&self) -> bool {
        (self.flags & FLAG_HAS_DFLASH2) != 0 && self.dflash2.present != 0
    }
}

/// Canonical Muse-Glimmer `sm_120a` kernel indices matching `tools/build_kernels.py` `GLIMMER_KERNEL_NAMES`.
#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlKernelId {
    EmbedLookupNvfp4 = 0,
    Bf16ToF32Norm = 1,
    RmsNorm = 2,
    PostNormAddPreNorm = 3,
    TapCopy = 4,
    QuantNvfp4 = 5,
    Nvfp4Matvec = 6,
    Nvfp4GemmN32 = 7,
    Nvfp4GemmPf = 8,
    SwigluQuantNvfp4 = 9,
    Nvfp4W4a16GemmB16 = 10,
    QkNormRopeCache = 11,
    GqaDecodeSplitk = 12,
    GqaReduceGate = 13,
    GqaPrefill = 14,
    MbQkNormRopeCache = 15,
    MbGqaDecode = 16,
    LmHeadSample1Nvfp4 = 17,
    LmHeadSample2 = 18,
    MbLmHeadSample1Nvfp4 = 19,
    DfInitBlock = 20,
    DfConv2ProjPre = 21,
    DfConv2PostAddNorm = 22,
    DfQkRopeRing = 23,
    DfWindowGqa = 24,
    DfTop16Stage1Nvfp4 = 25,
    DfTop16Stage2 = 26,
    DfHiddenProjBf16 = 27,
    DfPairScores = 28,
    DfSelectWalk = 29,
    DfCheckAccept = 30,
    KvCopy = 31,
    Nvfp4GemmN64 = 32,
    Nvfp4GemmN16 = 33,
    QuantNvfp4ToQ2 = 34,
    Q2QuantX = 35,
    LmHeadScreen1Q2 = 36,
    LmHeadRescoreNvfp4 = 37,
    DfConv2Apply = 38,
    VisInitMeta = 39,
    VisBf16Gemm = 40,
    VisPosLnPrePerm = 41,
    VisLayerNormQuant = 42,
    VisQuantMxfp8 = 43,
    VisMxfp8Gemm = 44,
    VisRope2d = 45,
    VisMha = 46,
    VisW4a16Gemm = 47,
    VisPostOps = 48,
    MbVerGqa = 49,
    GqaVerSplitk = 50,
    DfTreeBuild = 51,
    DfTreeAccept = 52,
    TreeKvCompact = 53,
    PenUpdate = 54,
    Nvfp4GemmMb64 = 55,
    MbDfAcceptPack = 56,
}

impl GlKernelId {
    /// True when this `sm_120a` shader executes `griddepcontrol.wait` (`ACQBULK`)
    /// before reading any producer-written VRAM buffer (PDL safe).
    #[inline]
    pub const fn is_pdl_consumer(self) -> bool {
        !matches!(
            self,
            Self::EmbedLookupNvfp4
                | Self::Bf16ToF32Norm
                | Self::KvCopy
                | Self::QuantNvfp4ToQ2
                | Self::VisInitMeta
        )
    }
}

pub type GlKernelBundle<'a> = crate::bundle::KernelBundle<'a, NUM_KERNELS>;

#[inline]
pub fn parse_kernel_bundle(raw: &[u8]) -> Option<GlKernelBundle<'_>> {
    crate::bundle::KernelBundle::parse(raw, &KERNEL_MAGIC, KERNEL_VERSION)
}

/// Fixed offsets inside the Ring-0 Glimmer activation scratch arena (`384 MiB`, sized for `B <= 512`).
pub mod scratch {
    /// 384 MiB total scratch arena (`B <= 512` activations + DFlash-2 draft buffers).
    pub const ARENA_BYTES: u64 = 384 * 1024 * 1024;

    pub const SCALARS: u64 = 0x0000_0000;
    pub const SCALAR_POS: u64 = SCALARS;               // u32 (starting position of current batch)
    pub const SCALAR_BATCH: u64 = SCALARS + 4;         // u32 (1..=512)
    pub const SCALAR_INV_TEMP: u64 = SCALARS + 8;      // f32 (0.0 = greedy argmax)
    pub const SCALAR_SEED: u64 = SCALARS + 16;         // u64
    pub const SCALAR_OUT_TOK: u64 = SCALARS + 24;      // u32[16] (24..88, bit 31 = non-finite sentinel)
    pub const SCALAR_SAMPLE_CNT: u64 = SCALARS + 88;   // u32 (1..=16)
    pub const SCALAR_ACTIVE_SLOT: u64 = SCALARS + 92;  // u32 (active slot 0..7)
    pub const SCALAR_DF_CTX_LEN: u64 = SCALARS + 96;   // u32 (committed tokens in DFlash-2 ring)
    pub const SCALAR_DF_ACCEPT: u64 = SCALARS + 100;   // u32 (accepted count 1..=16)
    pub const SCALAR_DF_ANCHOR: u64 = SCALARS + 104;   // u32 (current anchor token ID)
    pub const SCALAR_DF_BATCH_16: u64 = SCALARS + 108; // u32 (constant 16)
    pub const SCALAR_DF_BATCH_15: u64 = SCALARS + 112; // u32 (constant 15)
    pub const SCALAR_DF_COMMIT_B: u64 = SCALARS + 116; // u32 (tokens to commit to DFlash ring)
    pub const SCALAR_DF_COMMIT_POS: u64 = SCALARS + 120; // u32 (start pos of DFlash ring commit)
    pub const SCALAR_SLOT_IDS: u64 = SCALARS + 128;    // u32[16] (128..192)
    pub const SCALAR_SLOT_POS: u64 = SCALARS + 192;    // u32[16] (192..256)
    pub const SCALAR_SLOT_INV_TEMP: u64 = SCALARS + 256; // f32[16] (256..320)
    pub const SCALAR_SLOT_SEED: u64 = SCALARS + 320;   // u64[16] (320..448)
    pub const SCALAR_DRAFT_IDS: u64 = SCALARS + 448;   // u32[16] (448..512: [anchor, d0..d14])
    pub const SCALAR_TOK_IDS: u64 = SCALARS + 512;     // u32[512] (512..2560: input token IDs for GPU lookup)
    pub const SCALAR_MB_VER_SLOTS: u64 = SCALARS + 2560; // u32[64] (2560..2816: per-token active slot ID for MB DFlash-2 verify)
    pub const SCALAR_MB_VER_POS: u64 = SCALARS + 2816;   // u32[64] (2816..3072: per-token KV position for MB DFlash-2 verify)
    pub const SCALAR_DF_BATCH_32: u64 = SCALARS + 3072;  // u32 (constant 32 for B=32 Bilinear Lattice Draft Tree)
    pub const SCALAR_TREE_TOK: u64 = SCALARS + 3136;     // u32[32] (3136..3264: draft token IDs for tree nodes 0..31)
    pub const SCALAR_TREE_PARENT: u64 = SCALARS + 3264;  // u32[32] (3264..3392: parent node idx 0..31)
    pub const SCALAR_TREE_DEPTH: u64 = SCALARS + 3392;   // u32[32] (3392..3520: depth 0..15)
    pub const SCALAR_TREE_ANC_MASK: u64 = SCALARS + 3520;// u32[32] (3520..3648: 32-bit ancestor mask including self)
    pub const SCALAR_TREE_ACCEPT_PATH: u64 = SCALARS + 3648; // u32[16] (3648..3712: accepted tree node indices)
    pub const SCALAR_TREE_OUT_TOK: u64 = SCALARS + 3712; // u32[32] (3712..3840: raw target LM-head output tokens for 32 nodes)
    pub const SCALAR_TREE_SEED: u64 = SCALARS + 3840;    // u64[32] (3840..4096: per-node ZE RNG seed)
    pub const SCALAR_TREE_INV_TEMP: u64 = SCALARS + 4096;// f32[32] (4096..4224: per-node inv_temp)
    pub const SCALAR_TREE_EMIT_TOK: u64 = SCALARS + 4224;// u32[32] (4224..4352: up to 32 emitted accepted tokens)
    pub const SCALAR_TREE_ACCEPT_PATH_32: u64 = SCALARS + 4352; // u32[32] (4352..4480: up to 32 accepted node indices)
    pub const SCALAR_SUFFIX_LEN: u64 = SCALARS + 4480;   // u32 (0..=24 host suffix/numeric/grammar draft length)
    pub const SCALAR_SUFFIX_TOK: u64 = SCALARS + 4484;   // u32[24] (4484..4580: host suffix token IDs)
    pub const SCALAR_RA_LEN: u64 = SCALARS + 4608;       // u32 (0..=6 ReAnchor rejected-suffix length)
    pub const SCALAR_RA_ANCHOR: u64 = SCALARS + 4612;    // u32 (ReAnchor anchor token ID)
    pub const SCALAR_RA_POS: u64 = SCALARS + 4616;       // u32 (RoPE start pos of rejected suffix)
    pub const SCALAR_RA_SRC_START: u64 = SCALARS + 4620; // u32 (first rejected spine node in DF_TAPS[32..63])
    pub const SCALAR_DF_BATCH_31: u64 = SCALARS + 4624;  // u32 (constant 31 for dual-block ReAnchor Q2 LM-head)
    pub const SCALAR_MB_LANE_B: u64 = SCALARS + 4640;    // u32[4] (4640..4656: per-lane batch 16|0 for MB Split-K GQA)
    // Per-slot sampling config (32 B each):
    //   [0..4] top_p (f32), [4..8] min_p (f32), [8..12] top_k (u32),
    //   [12..16] presence_penalty (f32), [16..20] frequency_penalty (f32),
    //   [20..24] _pad (u32), [24..32] pen_slot_ptr (u64, 0 = penalty disabled)
    pub const SCALAR_SAMP_CFG: u64 = SCALARS + 4672;      // 32 B (4672..4704: active slot / tree16)
    pub const SCALAR_SLOT_SAMP_CFG: u64 = SCALARS + 4704; // 16 * 32 B (4704..5216: per-lane MB)
    pub const SCALAR_PEN_UPD_MODE: u64 = SCALARS + 5216;  // u32 (0 = zero slot, 1 = increment tokens)
    pub const SCALAR_PEN_UPD_SLOT: u64 = SCALARS + 5220;  // u32 (active slot id)
    pub const SCALAR_PEN_UPD_CNT: u64 = SCALARS + 5224;   // u32 (0..=16 token count)
    pub const SCALAR_PEN_UPD_TOKS: u64 = SCALARS + 5232;  // u32[16] (5232..5296)
    // Batched paired-32 + multi-lane MB-DF16 Phase 3 scalars (5296..5604):
    pub const SCALAR_MB_OUT_TOK: u64 = SCALARS + 5296;    // u32[64] (5296..5552: 4 lanes x 16 target tokens)
    pub const SCALAR_SAMPLE_CNT_HI: u64 = SCALARS + 5552; // u32 (16 or 32 for upper pair lanes 2..3)
    pub const SCALAR_MB_COMMIT_SLOT: u64 = SCALARS + 5556;// u32[4] (5556..5572: per-lane active slot ID)
    pub const SCALAR_MB_COMMIT_B: u64 = SCALARS + 5572;   // u32[4] (5572..5588: per-lane accept count)
    pub const SCALAR_MB_COMMIT_POS: u64 = SCALARS + 5588; // u32[4] (5588..5604: per-lane start pos)
    // Batched Phase 1 paired-30 DFlash-2 draft scalars (5604..5912):
    pub const SCALAR_MB_DRAFT_IDS: u64 = SCALARS + 5604;    // u32[64] (5604..5860: 4 lanes x 16 draft tokens)
    pub const SCALAR_MB_DF_ANCHOR: u64 = SCALARS + 5860;    // u32[4]  (5860..5876: per-lane anchor token)
    pub const SCALAR_MB_DF_POS: u64 = SCALARS + 5876;       // u32[4]  (5876..5892: per-lane pos & ctx_len)
    pub const SCALAR_MB_DF_SLOT: u64 = SCALARS + 5892;      // u32[4]  (5892..5908: per-lane active slot ID)
    pub const SCALAR_MB_DF_Q2_CNT_HI: u64 = SCALARS + 5908; // u32     (15 for L=3, 30 for L=4)
    pub const SCALAR_MB_DF_Q2_CNT: u64 = SCALARS + 5912;    // u32     (15*L: 30, 45, or 60 draft tokens in 1 Q2 sweep)
    pub const SCALAR_MB_COMMIT_TOTAL: u64 = SCALARS + 5916; // u32     (sum(acc[0..L]) in L..=64 for single-pass commit)
    pub const SCALAR_MB_COMMIT_SRC_ROW: u64 = SCALARS + 5920;  // u32[64] (5920..6176: packed DF_TAPS source row indices)
    pub const SCALAR_MB_COMMIT_SLOT_ROW: u64 = SCALARS + 6176; // u32[64] (6176..6432: per-packed-row active slot ID)
    pub const SCALAR_MB_COMMIT_POS_ROW: u64 = SCALARS + 6432;  // u32[64] (6432..6688: per-packed-row KV position)
    // DScale + CoRe-Draft dynamic verify-length (DVL) packed tile map (`CHGLKERN` v14, 6688..6736):
    //   [0] total_b (32|48|64), [1] tile_lanes (nibble t->lane), [2] tile_offs (nibble t->off/8),
    //   [3] l_cnt (2..=4), [4..8] lane_base[0..4], [8..12] lane_k[0..4] (8|16|0).
    pub const SCALAR_MB_DVL_HDR: u64 = SCALARS + 6688;   // u32[12] (48 B, 6688..6736)
    pub const SCALAR_MB_TILE_MAP: u64 = SCALARS + 6692;  // u32[2]  (tile_lanes, tile_offs)
    // Dedicated DFlash-2 draft-body row count (32 for L<=2, 48|64 for L=3..4) so DVL-32 verify
    // never truncates lanes 2..3 inside the 5-layer draft body (`v0.18.0`, CHGLKERN v15).
    pub const SCALAR_MB_DF_BODY_B: u64 = SCALARS + 6736; // u32     (32|48|64)
    // Per-lane MB-DF16 host suffix + PMI slot metadata (`CHGLKERN` v20, 4 * 64 B = 256 B):
    //   [li*16 + 0] = (slen & 0xFF) | (high_conf << 8) | ((slot_id & 3) << 16),
    //   [li*16 + 1..16] = host suffix/numeric/grammar token IDs[0..15].
    pub const SCALAR_MB_SUFFIX: u64 = SCALARS + 6752;    // u32[64] (6752..7008)

    // Target activation buffers (all sized for B <= 512, 64 KiB aligned)
    pub const EMBED_BF16: u64 = 0x0001_0000;           // 6.50 MiB  [512, 6656] BF16 (host upload)
    pub const RES: u64 = 0x0070_0000;                  // 13.0 MiB  [512, 6656] FP32 residual stream
    pub const NORM_OUT: u64 = 0x0140_0000;             // 13.0 MiB  [512, 6656] FP32 normalized input
    pub const ACT_NVFP4_DATA: u64 = 0x0210_0000;       // 8.50 MiB  [512, 16640] E2M1 (fits H=6656, inter=19968, and fc=33280!)
    pub const ACT_NVFP4_SC: u64 = 0x0298_0000;         // 1.25 MiB  [512, 2080] FP8 E4M3FN
    pub const ACT_NVFP4_S2: u64 = 0x02AC_0000;         // 4 KiB     [512] FP32 dynamic per-token x_s2
    pub const QKVG_OUT: u64 = 0x02B0_0000;             // 17.0 MiB  [512, 8704] FP32 (Q|K|V|Gate)
    pub const Q_ROT: u64 = 0x03C0_0000;                // 8.00 MiB  [512, 4096] FP32 (post QK-norm + RoPE)
    pub const ATTN_OUT: u64 = 0x0440_0000;             // 8.00 MiB  [512, 4096] FP32 (post GQA + sigmoid gate)
    pub const DELTA: u64 = 0x04C0_0000;                // 13.0 MiB  [512, 6656] FP32 (o_proj or down_proj output)
    pub const GATE_UP_OUT: u64 = 0x0590_0000;          // 78.0 MiB  [512, 39936] FP32 (fused Gate|Up)
    pub const FFN_ACT: u64 = 0x0A70_0000;              // 39.0 MiB  [512, 19968] FP32 (SiLU(Gate)*Up for W4A16 B=1)
    pub const SPLITK_PARTIAL: u64 = 0x0CE0_0000;       // 16.0 MiB  [16, 32, 32, 130] FP32 (GQA split-K partials)
    pub const SAMPLE_VALS: u64 = 0x0DE0_0000;          // 256 KiB   [16, 1024, 4] FP32 (top-4/CTA for trunc)
    pub const SAMPLE_IDS: u64 = 0x0DE4_0000;           // 256 KiB   [16, 1024, 4] u32

    // DFlash-2 scratch buffers (sized for B <= 512 context commit, B_df = 32 dual-block ReAnchor draft)
    pub const DF_TAPS: u64 = 0x0DF0_0000;              // 65.0 MiB  [512, 5 * 6656 = 33280] FP32 target taps
    pub const DF_CTX: u64 = 0x1200_0000;               // 13.0 MiB  [512, 6656] FP32 projected + normed target ctx
    pub const DF_X: u64 = 0x12D0_0000;                 // 1.00 MiB  [32, 6656] FP32 draft block residual (baseline + ReAnchor)
    pub const DF_XN: u64 = 0x12E0_0000;                // 1.00 MiB  [32, 6656] FP32 draft normed
    pub const DF_CONV_COEFF: u64 = 0x12F0_0000;        // 256 KiB   [32, 1664] FP32 dynamic 2-tap conv coefficients
    pub const DF_CONV_OUT: u64 = 0x12F4_0000;          // 1.00 MiB  [32, 6656] FP32 pre-convolved input
    pub const DF_QKV: u64 = 0x1304_0000;               // 12.0 MiB  [512, 6144] FP32 (Q|K|V for draft or K|V for ctx commit)
    pub const DF_Q_ROT: u64 = 0x13C4_0000;             // 0.50 MiB  [32, 4096] FP32
    pub const DF_K_BLK: u64 = 0x13CC_0000;             // 128 KiB   [32, 1024] FP32 (current block K for bidirectional self-attn)
    pub const DF_V_BLK: u64 = 0x13CE_0000;             // 128 KiB   [32, 1024] FP32 (current block V for bidirectional self-attn)
    pub const DF_ATTN_OUT: u64 = 0x13D0_0000;          // 0.50 MiB  [32, 4096] FP32
    pub const DF_SUB_OUT: u64 = 0x13D8_0000;           // 1.00 MiB  [32, 6656] FP32 (o_proj or down_proj output)
    pub const DF_GATE_UP: u64 = 0x13E8_0000;           // 5.00 MiB  [32, 39936] FP32
    pub const DF_FFN_ACT: u64 = 0x1438_0000;           // 2.50 MiB  [32, 19968] FP32
    pub const DF_TOP16_STAGE1_VAL: u64 = 0x1460_0000;  // 1.00 MiB  [15, 680, 16] FP32
    pub const DF_TOP16_STAGE1_ID: u64 = 0x1470_0000;   // 1.00 MiB  [15, 680, 16] u32
    pub const DF_CAND_VAL: u64 = 0x1480_0000;          // 64 KiB    [32, 16] FP32 (2,048 B)
    pub const DF_CAND_ID: u64 = 0x1481_0000;           // 64 KiB    [32, 16] u32 (2,048 B)
    pub const DF_SEL_H: u64 = 0x1482_0000;             // 64 KiB    [32, 256] FP32 (32,768 B)
    pub const DF_PAIR_SCORES: u64 = 0x1483_0000;       // 64 KiB    [32, 16, 16] FP32 (32,768 B)
    // Basalt Q2 LM-head proxy scratch buffers (~512 KiB total, 64 KiB aligned)
    pub const Q2_X_I8: u64 = 0x1484_0000;              // 128 KiB   [208, 16, 8] int32 (106,496 B)
    pub const Q2_X_D: u64 = 0x1486_0000;               // 16 KiB    [208, 16] FP32 (13,312 B)
    pub const Q2_X_SUM: u64 = 0x1486_4000;             // 16 KiB    [208, 16] FP32 (13,312 B)
    pub const Q2_X_BAD: u64 = 0x1486_8000;             // 64 B      [16] u32 (NaN/Inf flag per slot)
    pub const Q2_CAND_VAL: u64 = 0x1487_0000;          // 128 KiB   [16, 680 * 2] FP32 (87,040 B)
    pub const Q2_CAND_ID: u64 = 0x1489_0000;           // 128 KiB   [16, 680 * 2] u32 (87,040 B)
    pub const DF_CONV_PART: u64 = 0x148B_0000;         // 1.00 MiB  [2, 4, 16, 1664] FP32 Split-K partials (851,968 B)
    // Basalt Q2 32-column scratch for B=32 Bilinear Lattice Draft Tree & Dual-Block ReAnchor (~1.4 MiB)
    pub const Q2_X32_I8: u64 = 0x149B_0000;            // 256 KiB   [208, 32, 8] int32 (212,992 B)
    pub const Q2_X32_D: u64 = 0x149F_0000;             //  32 KiB   [208, 32] FP32 (26,624 B)
    pub const Q2_X32_SUM: u64 = 0x149F_8000;           //  32 KiB   [208, 32] FP32 (26,624 B)
    pub const Q2_X32_BAD: u64 = 0x14A0_0000;           // 128 B     [32] u32
    pub const Q2_CAND32_VAL: u64 = 0x14A1_0000;        // 512 KiB   [32, 1020 * 2] FP32 (261,120 B)
    pub const Q2_CAND32_ID: u64 = 0x14A9_0000;         // 512 KiB   [32, 1020 * 2] u32 (261,120 B)
    // ReAnchor (arXiv:2610.26531) temporary rejected-suffix context scratch (~1.31 MiB)
    pub const DF_RA_TAPS: u64 = 0x14B1_0000;           // 1.00 MiB  [6, 5 * 6656] FP32 (798,720 B)
    pub const DF_RA_CTX: u64 = 0x14C1_0000;            // 256 KiB   [6, 6656] FP32 (159,744 B)
    pub const DF_RA_KV: u64 = 0x14C5_0000;             //  64 KiB   [5, 6, 2112 B] FP8 E4M3FN KV (63,360 B)
    // Basalt Q2 64-column scratch + batched 4-lane DFlash-2 draft scratch (~8.2 MiB, 64 KiB aligned)
    pub const Q2_X64_I8: u64 = 0x14C6_0000;            // 512 KiB   [208, 64, 8] int32 (425,984 B)
    pub const Q2_X64_D: u64 = 0x14CE_0000;             //  64 KiB   [208, 64] FP32 (53,248 B)
    pub const Q2_X64_SUM: u64 = 0x14CF_0000;           //  64 KiB   [208, 64] FP32 (53,248 B)
    pub const Q2_X64_BAD: u64 = 0x14D0_0000;           //   4 KiB   [64] u32 (256 B)
    pub const Q2_CAND64_VAL: u64 = 0x14D1_0000;        //   1 MiB   [64, 1020 * 2] FP32 (522,240 B)
    pub const Q2_CAND64_ID: u64 = 0x14E1_0000;         //   1 MiB   [64, 1020 * 2] u32 (522,240 B)
    pub const MB_DF_CAND_VAL: u64 = 0x14F1_0000;       //   4 KiB   [60, 16] FP32 (3,840 B)
    pub const MB_DF_CAND_ID: u64 = 0x14F1_1000;        //   4 KiB   [60, 16] u32 (3,840 B)
    pub const MB_DF_CONV_COEFF: u64 = 0x14F2_0000;     // 512 KiB   [64, 1664] FP32 (425,984 B)
    pub const MB_DF_CONV_OUT: u64 = 0x14FA_0000;       //   2 MiB   [64, 6656] FP32 (1,703,936 B)
    pub const MB_DF_CONV_PART: u64 = 0x151A_0000;      //   2 MiB   [4, 2, 16, 1664] FP32 (851,968 B)
    pub const MB_DF_K_BLK: u64 = 0x153A_0000;          // 256 KiB   [64, 1024] FP32 (262,144 B)
    pub const MB_DF_V_BLK: u64 = 0x153E_0000;          // 256 KiB   [64, 1024] FP32 (262,144 B)
    // Session-local DForkTree bigram/trigram PMI hash tables (v0.20.0, 4 slots x 4096 x 8 B = 128 KiB)
    pub const DF_PMI_TABLE: u64 = 0x1542_0000;         // 128 KiB   [4, 4096] u64 (131,072 B)
    // End of scratch used: 0x1544_0000 (~340.25 MiB) < 384 MiB (0x1800_0000)
}

/// Meta Muse Glimmer 1.5 50-layer Ring-0 ViT (`muse_glimmer_vision` + `vision_adapter` + `vision_projection`)
/// fixed 256-byte-aligned GDDR7 weight layout (~1.62 GiB) and scratch offsets (reusing `scratch::ARENA_BYTES`
/// from `0x0001_0000` so ViT scratch consumes 0 bytes of extra VRAM).
pub mod gl_vis {
    pub const PATCH_SIZE: usize = 14;
    pub const PATCH_TEMPORAL: usize = 2;
    pub const SPATIAL_MERGE: usize = 2;
    pub const WINDOW_PATCHES: usize = 32;
    pub const POS_SIDE: usize = 32;
    pub const POS_TABLE_LEN: usize = POS_SIDE * POS_SIDE; // 1,024
    pub const PATCH_DIM: usize = PATCH_TEMPORAL * 3 * PATCH_SIZE * PATCH_SIZE; // 1,176
    pub const PATCH_DIM_PAD: usize = 1216; // 19 * 64 (exact BF16 TC tile multiple)
    pub const HIDDEN: usize = 1536;
    pub const HEADS: usize = 16;
    pub const HEAD_DIM: usize = 96;
    pub const INTER: usize = 8960;
    pub const DEPTH: usize = 50;
    pub const MERGER_IN: usize = HIDDEN * SPATIAL_MERGE * SPATIAL_MERGE; // 6,144
    pub const ADAPTER_HIDDEN: usize = 4096;
    pub const OUT_HIDDEN: usize = super::HIDDEN_SIZE; // 6,656
    pub const MAX_PATCHES: usize = 4096; // up to 64x64 patches (896x896 px -> 1024 tokens, 13.0 MiB output)
    pub const MAX_MERGED: usize = MAX_PATCHES / (SPATIAL_MERGE * SPATIAL_MERGE); // 1,024

    /// Bitmask of the 13 `full_attention` layers in `vision_config.layer_types`:
    /// `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49]`. All other 37 layers use `window_attention`.
    pub const FULL_ATTN_MASK: u64 = (1u64 << 3)
        | (1u64 << 7)
        | (1u64 << 11)
        | (1u64 << 15)
        | (1u64 << 19)
        | (1u64 << 23)
        | (1u64 << 27)
        | (1u64 << 31)
        | (1u64 << 35)
        | (1u64 << 39)
        | (1u64 << 43)
        | (1u64 << 47)
        | (1u64 << 49);

    #[inline]
    pub const fn is_full_attn_layer(layer_idx: usize) -> bool {
        layer_idx < DEPTH && ((FULL_ATTN_MASK >> layer_idx) & 1) != 0
    }

    const fn align256(x: u64) -> u64 {
        (x + 255) & !255
    }

    // Packed GDDR7 weight buffer layout (native MXFP8 + W4A16_NVFP4 + BF16; LayerNorm/bias/pos_table FP32)
    pub const W_PATCH_W: u64 = 0; // [1536, 1216] BF16
    pub const W_POS_TABLE: u64 = align256(W_PATCH_W + (HIDDEN * PATCH_DIM_PAD * 2) as u64); // [1024, 1536] FP32
    pub const W_LN_PRE_W: u64 = align256(W_POS_TABLE + (POS_TABLE_LEN * HIDDEN * 4) as u64); // [1536] FP32
    pub const W_LN_PRE_B: u64 = align256(W_LN_PRE_W + (HIDDEN * 4) as u64); // [1536] FP32
    pub const W_FC1_S2: u64 = align256(W_LN_PRE_B + (HIDDEN * 4) as u64); // [50] FP32
    pub const W_BLOCKS_BASE: u64 = align256(W_FC1_S2 + (DEPTH * 4) as u64);

    // Per-layer block offsets (all 50 layers identical schema)
    pub const BLK_NORM1_W: u64 = 0; // [1536] FP32
    pub const BLK_NORM1_B: u64 = align256(BLK_NORM1_W + (HIDDEN * 4) as u64); // [1536] FP32
    pub const BLK_QKV_DATA: u64 = align256(BLK_NORM1_B + (HIDDEN * 4) as u64); // [4608, 1536] FP8 E4M3
    pub const BLK_QKV_SC: u64 = align256(BLK_QKV_DATA + (3 * HIDDEN * HIDDEN) as u64); // [4608, 48] UE8M0
    pub const BLK_QKV_BIAS: u64 = align256(BLK_QKV_SC + (3 * HIDDEN * (HIDDEN / 32)) as u64); // [4608] FP32
    pub const BLK_PROJ_DATA: u64 = align256(BLK_QKV_BIAS + (3 * HIDDEN * 4) as u64); // [1536, 1536] FP8 E4M3
    pub const BLK_PROJ_SC: u64 = align256(BLK_PROJ_DATA + (HIDDEN * HIDDEN) as u64); // [1536, 48] UE8M0
    pub const BLK_PROJ_BIAS: u64 = align256(BLK_PROJ_SC + (HIDDEN * (HIDDEN / 32)) as u64); // [1536] FP32
    pub const BLK_NORM2_W: u64 = align256(BLK_PROJ_BIAS + (HIDDEN * 4) as u64); // [1536] FP32
    pub const BLK_NORM2_B: u64 = align256(BLK_NORM2_W + (HIDDEN * 4) as u64); // [1536] FP32
    pub const BLK_FC1_DATA: u64 = align256(BLK_NORM2_B + (HIDDEN * 4) as u64); // [8960, 768] E2M1 U8
    pub const BLK_FC1_SC: u64 = align256(BLK_FC1_DATA + (INTER * (HIDDEN / 2)) as u64); // [8960, 96] FP8 E4M3
    pub const BLK_FC1_BIAS: u64 = align256(BLK_FC1_SC + (INTER * (HIDDEN / 16)) as u64); // [8960] FP32
    pub const BLK_FC2_DATA: u64 = align256(BLK_FC1_BIAS + (INTER * 4) as u64); // [1536, 8960] FP8 E4M3
    pub const BLK_FC2_SC: u64 = align256(BLK_FC2_DATA + (HIDDEN * INTER) as u64); // [1536, 280] UE8M0
    pub const BLK_FC2_BIAS: u64 = align256(BLK_FC2_SC + (HIDDEN * (INTER / 32)) as u64); // [1536] FP32
    pub const BLK_STRIDE: u64 = align256(BLK_FC2_BIAS + (HIDDEN * 4) as u64);

    pub const W_LN_POST_W: u64 = W_BLOCKS_BASE + (DEPTH as u64) * BLK_STRIDE; // [1536] FP32
    pub const W_LN_POST_B: u64 = align256(W_LN_POST_W + (HIDDEN * 4) as u64); // [1536] FP32
    pub const W_ADAPTER_FC1: u64 = align256(W_LN_POST_B + (HIDDEN * 4) as u64); // [4096, 6144] BF16
    pub const W_ADAPTER_FC2: u64 = align256(W_ADAPTER_FC1 + (ADAPTER_HIDDEN * MERGER_IN * 2) as u64); // [4096, 4096] BF16
    pub const W_VISION_PROJ: u64 = align256(W_ADAPTER_FC2 + (ADAPTER_HIDDEN * ADAPTER_HIDDEN * 2) as u64); // [6656, 4096] BF16
    pub const WEIGHTS_TOTAL_BYTES: u64 =
        align256(W_VISION_PROJ + (OUT_HIDDEN * ADAPTER_HIDDEN * 2) as u64);

    // Scratch offsets inside `scratch::ARENA_BYTES` (384 MiB), starting above `0x0001_0000`
    // so persistent text scalars at `0x0000_0000..0x0000_FFFF` are never touched.
    pub const S_SCALARS: u64 = 0x0001_0000;      // [0]=n_patches, [1]=grid_h, [2]=grid_w, [3]=n_merged
    pub const S_SCALAR_NPATCHES: u64 = S_SCALARS;
    pub const S_SCALAR_GRID_H: u64 = S_SCALARS + 4;
    pub const S_SCALAR_GRID_W: u64 = S_SCALARS + 8;
    pub const S_SCALAR_NMERGED: u64 = S_SCALARS + 12;
    pub const S_WIN_IDX: u64 = 0x0001_1000;      // 16 KiB   u32[4096]
    pub const S_REV_IDX: u64 = 0x0001_5000;      // 16 KiB   u32[4096]
    pub const S_WIN_BOUNDS: u64 = 0x0001_9000;   // 32 KiB   u32[4096 * 2] (w_start, w_end)
    pub const S_ROPE_POS: u64 = 0x0002_1000;     // 32 KiB   u32[4096 * 2] (w+1, h+1)
    pub const S_PATCHES_BF16: u64 = 0x0005_0000; // 10 MiB   [4096, 1216] BF16 (9.5 MiB)
    pub const S_PATCHES_F32: u64 = 0x00A5_0000;  // 20 MiB   [4096, 1216] FP32 (19.0 MiB)
    pub const S_X: u64 = 0x01E5_0000;            // 24 MiB   [4096, 1536] FP32 (24.0 MiB)
    pub const S_X_ALT: u64 = 0x0365_0000;        // 24 MiB   [4096, 1536] FP32 (24.0 MiB)
    pub const S_ACT_FP8: u64 = 0x04E5_0000;      // 36 MiB   [4096, 8960] E4M3FN (35.0 MiB)
    pub const S_ACT_SC: u64 = 0x0725_0000;       //  2 MiB   [4096, 280] UE8M0 (1.1 MiB)
    pub const S_QKV: u64 = 0x0745_0000;          // 72 MiB   [4096, 4608] FP32 (72.0 MiB)
    // Post-ViT buffers aliased cleanly onto S_QKV (72 MiB):
    pub const S_MERGED: u64 = S_QKV;             // 24 MiB   [1024, 6144] FP32
    pub const S_ADAPT1: u64 = S_QKV + 0x0180_0000; // 16 MiB [1024, 4096] FP32
    pub const S_ADAPT2: u64 = S_QKV + 0x0280_0000; // 16 MiB [1024, 4096] FP32
    pub const S_ATTN_OUT: u64 = 0x0BC5_0000;     // 28 MiB   [4096, 1536] FP32 (24 MiB); reused as S_PROJ_F32 (26 MiB)
    pub const S_PROJ_F32: u64 = S_ATTN_OUT;      // 26 MiB   [1024, 6656] FP32
    pub const S_FFN_MID: u64 = 0x0D85_0000;      // 140 MiB  [4096, 8960] FP32 (140.0 MiB)
    pub const S_OUT_BF16: u64 = 0x1645_0000;     // 14 MiB   [1024, 6656] BF16 (13.0 MiB)
    pub const S_END: u64 = 0x1725_0000;          // 370.3 MiB < 384 MiB (scratch::ARENA_BYTES)
}

// ---------------------------------------------------------------------------
// Kernel parameter structs (strictly aligned to CUDA C++ kernel ABI)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlEmbedLookupNvfp4 {
    pub out_f32: u64,
    pub tok_ids: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub batch_ptr: u64,
    pub w_s2: f32,
    pub apply_norm: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlBf16ToF32Norm {
    pub out_f32: u64,
    pub in_bf16: u64,
    pub batch_ptr: u64,
    pub apply_norm: u32,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlRmsNorm {
    pub out_f32: u64,
    pub x_f32: u64,
    pub w_f32: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
    pub eps: f32,
    pub split_k_cnt: u32,
    pub split_k_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlPostNormAddPreNorm {
    pub res_inout: u64,
    pub h_out: u64,
    pub delta_in: u64,
    pub w_post: u64,
    pub w_pre: u64,
    pub batch_ptr: u64,
    pub out_data: u64,
    pub out_scales: u64,
    pub out_s2: u64,
    pub hidden_size: u32,
    pub eps_post: f32,
    pub eps_pre: f32,
    pub write_h_out: u32,
    pub split_k_cnt: u32,
    pub split_k_stride: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlTapCopy {
    pub taps_out: u64,
    pub res_in: u64,
    pub batch_ptr: u64,
    pub slot_idx: u32,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlQuantNvfp4 {
    pub out_data: u64,
    pub out_scales: u64,
    pub out_s2: u64,
    pub x_f32: u64,
    pub batch_ptr: u64,
    pub k_in: u32,
    pub x_stride: u32,
    pub src_idx_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlNvfp4Matvec {
    pub out_f32: u64,
    pub x_f32: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub batch_ptr: u64,
    pub n_out: u32,
    pub k_in: u32,
    pub w_s2: f32,
    pub out_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlNvfp4Gemm {
    pub out_f32: u64,
    pub x_data: u64,
    pub x_scales: u64,
    pub x_s2: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub batch_ptr: u64,
    pub n_out: u32,
    pub k_in: u32,
    pub w_s2: f32,
    pub out_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlSwigluQuantNvfp4 {
    pub out_f32: u64,
    pub out_data: u64,
    pub out_scales: u64,
    pub out_s2: u64,
    pub gate_up_f32: u64,
    pub batch_ptr: u64,
    pub inter_size: u32,
    pub write_nvfp4: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlNvfp4W4a16GemmB16 {
    pub out_f32: u64,
    pub x_f32: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub batch_ptr: u64,
    pub n_out: u32,
    pub k_in: u32,
    pub w_s2: f32,
    pub out_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlQkNormRopeCache {
    pub q_rot_out: u64,
    pub kv_cache_layer: u64,
    pub qkvg_in: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub active_slot_ptr: u64,
    pub slot_kv_stride: u64,
    pub tree_depth_ptr: u64, // 0 = linear KV write; non-zero = tree RoPE depth & direct write to tree_kv_layer[r]
    pub is_swa: u32,
    pub swa_window: u32,
    pub rope_inv_step: f32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlGqaDecodeSplitk {
    pub partial_out: u64,
    pub q_rot: u64,
    pub kv_cache_layer: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub active_slot_ptr: u64,
    pub slot_kv_stride: u64,
    pub is_swa: u32,
    pub swa_window: u32,
    pub num_splits: u32,
    pub attn_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlGqaReduceGate {
    pub attn_out: u64,
    pub partial_in: u64,
    pub qkvg_in: u64,
    pub batch_ptr: u64,
    pub num_splits: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlGqaVerSplitk {
    pub partial_out: u64,
    pub q_rot: u64,
    pub kv_cache_layer: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub active_slot_ptr: u64,
    pub slot_kv_stride: u64,
    pub tree_kv_layer: u64, // non-zero in B=32 tree mode: dedicated 32-row KV scratch for this layer
    pub tree_anc_ptr: u64,  // non-zero in B=32 tree mode: u32[32] ancestor bitmasks including self
    pub num_splits: u32,
    pub is_swa: u32,
    pub swa_window: u32,
    pub attn_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfTreeBuild {
    pub tree_tok: u64,
    pub tree_parent: u64,
    pub tree_depth: u64,
    pub tree_anc_mask: u64,
    pub tree_seed: u64,
    pub tree_inv_temp: u64,
    pub scores_in: u64,
    pub cand_ids: u64,
    pub anchor_ptr: u64,
    pub inv_temp_ptr: u64,
    pub seed_ptr: u64,
    pub ra_meta_ptr: u64,
    pub suffix_meta_ptr: u64,
    pub out_mult: f32,
    pub softcap: f32,
    pub num_slots: u32,
    pub _pad: u32,
    pub samp_cfg_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfTreeAccept {
    pub tree_tok: u64,
    pub tree_parent: u64,
    pub target_out_tok: u64,
    pub out_tok_emit: u64,
    pub accept_path: u64,
    pub pos_ptr: u64,
    pub accept_out: u64,
    pub anchor_out: u64,
    pub commit_b_out: u64,
    pub commit_pos_out: u64,
    pub ctx_len_inout: u64,
    pub ra_meta_out: u64,
    pub tree_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlTreeKvCompact {
    pub swa_slots: u64,
    pub swa_tree_kv: u64,
    pub glb_slots: u64,
    pub glb_tree_kv: u64,
    pub df_taps_dst: u64,
    pub df_taps_src: u64,
    pub df_ra_taps_dst: u64,
    pub ra_meta_ptr: u64,
    pub accept_path: u64,
    pub accept_out: u64,
    pub commit_pos_ptr: u64,
    pub active_slot_ptr: u64,
    pub glb_slot_stride: u64,
    pub glb_layer_stride: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlGqaPrefill {
    pub attn_out: u64,
    pub q_rot: u64,
    pub kv_cache_layer: u64,
    pub qkvg_in: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub active_slot_ptr: u64,
    pub slot_kv_stride: u64,
    pub out_data: u64,
    pub out_scales: u64,
    pub out_s2: u64,
    pub is_swa: u32,
    pub swa_window: u32,
    pub attn_scale: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlMbQkNormRopeCache {
    pub q_rot_out: u64,
    pub kv_cache_layer: u64,
    pub qkvg_in: u64,
    pub slot_ids_ptr: u64,
    pub slot_pos_ptr: u64,
    pub batch_ptr: u64,
    pub slot_kv_stride: u64,
    pub is_swa: u32,
    pub swa_window: u32,
    pub rope_inv_step: f32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlMbGqaDecode {
    pub attn_out: u64,
    pub q_rot: u64,
    pub kv_cache_layer: u64,
    pub qkvg_in: u64,
    pub slot_ids_ptr: u64,
    pub slot_pos_ptr: u64,
    pub batch_ptr: u64,
    pub slot_kv_stride: u64,
    pub is_swa: u32,
    pub swa_window: u32,
    pub attn_scale: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlLmHeadSample1 {
    pub out_vals: u64,
    pub out_ids: u64,
    pub x_f32: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub batch_ptr: u64,
    pub sample_cnt_ptr: u64,
    pub inv_temp_ptr: u64,
    pub seed_ptr: u64,
    pub w_s2: f32,
    pub out_mult: f32,
    pub softcap: f32,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub grid_x: u32,
    pub samp_cfg_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlLmHeadSample2 {
    pub out_tok: u64,
    pub in_vals: u64,
    pub in_ids: u64,
    pub sample_cnt_ptr: u64,
    pub inv_temp_ptr: u64,
    pub seed_ptr: u64,
    pub samp_cfg_ptr: u64,
    pub grid_x: u32,
    pub is_mb: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlMbLmHeadSample1 {
    pub out_vals: u64,
    pub out_ids: u64,
    pub x_f32: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub batch_ptr: u64,
    pub inv_temp_arr: u64,
    pub seed_arr: u64,
    pub w_s2: f32,
    pub out_mult: f32,
    pub softcap: f32,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub grid_x: u32,
    pub samp_cfg_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfInitBlock {
    pub x_out: u64,
    pub anchor_ptr: u64,
    pub ra_meta_ptr: u64,
    pub embed_data: u64,
    pub embed_scales: u64,
    pub embed_s2: f32,
    pub mask_token_id: u32,
    pub hidden_size: u32,
    pub block_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfConv2ProjPre {
    pub coeff_part: u64,
    pub x_in: u64,
    pub proj_bf16: u64,
    pub hidden_size: u32,
    pub block_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfConv2Apply {
    pub conv_out: u64,
    pub coeff_out: u64,
    pub coeff_part: u64,
    pub x_in: u64,
    pub base_bf16: u64,
    pub out_data: u64,
    pub out_scales: u64,
    pub out_s2: u64,
    pub hidden_size: u32,
    pub block_size: u32,
    pub split_k_cnt: u32,
    pub write_nvfp4: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfConv2PostAddNorm {
    pub res_inout: u64,
    pub h_out: u64,
    pub sub_in: u64,
    pub coeff_in: u64,
    pub base_bf16: u64,
    pub norm_w: u64,
    pub hidden_size: u32,
    pub block_size: u32,
    pub eps: f32,
    pub write_h_out: u32,
    pub split_k_cnt: u32,
    pub split_k_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfQkRopeRing {
    pub q_rot_out: u64,
    pub k_blk_out: u64,
    pub v_blk_out: u64,
    pub ring_layer: u64,
    pub qkv_in: u64,
    pub q_norm_w: u64,
    pub k_norm_w: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub active_slot_ptr: u64,
    pub ring_slot_stride: u64,
    pub ra_len_ptr: u64,
    pub commit_only: u32,
    pub qkv_stride: u32,
    pub rope_inv_step: f32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfWindowGqa {
    pub attn_out: u64,
    pub q_rot: u64,
    pub k_blk: u64,
    pub v_blk: u64,
    pub ring_layer: u64,
    pub ctx_len_ptr: u64,
    pub active_slot_ptr: u64,
    pub ring_slot_stride: u64,
    pub ra_kv_layer: u64,
    pub ra_len_ptr: u64,
    pub block_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfTop16Stage1 {
    pub out_vals: u64,
    pub out_ids: u64,
    pub x_f32: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub w_s2: f32,
    pub out_mult: f32,
    pub softcap: f32,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub num_slots: u32, // 15
    pub grid_x: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfTop16Stage2 {
    pub out_vals: u64,
    pub out_ids: u64,
    pub in_vals: u64,
    pub in_ids: u64,
    pub num_slots: u32,
    pub grid_x: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfHiddenProjBf16 {
    pub out_f32: u64,
    pub x_f32: u64,
    pub w_bf16: u64,
    pub num_slots: u32,
    pub hidden_size: u32,
    pub rank: u32,
    pub lane_idx: u32,
    pub dvl_hdr_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfPairScores {
    pub scores_out: u64,
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub sel_h: u64,
    pub pred_cb_bf16: u64,
    pub succ_cb_bf16: u64,
    pub anchor_ptr: u64,
    pub num_slots: u32,
    pub rank: u32,
    pub lane_idx: u32,
    pub _pad: u32,
    pub dvl_hdr_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfSelectWalk {
    pub draft_ids_out: u64,
    pub scores_in: u64,
    pub cand_ids: u64,
    pub anchor_ptr: u64,
    pub inv_temp_ptr: u64, // Zero Entropy Spec (arXiv:2612.25280): 0 = greedy, else target inv_temp
    pub seed_ptr: u64,     // Zero Entropy Spec: exact target RNG seed
    pub out_mult: f32,
    pub softcap: f32,
    pub num_slots: u32,
    pub lane_idx: u32,     // lane index (0..3) when `dvl_hdr_ptr != 0`
    pub samp_cfg_ptr: u64,
    pub dvl_hdr_ptr: u64,  // optional SCALAR_MB_DVL_HDR (0 = standard single-lane walk)
    pub pmi_table_ptr: u64,   // optional DF_PMI_TABLE base (0 = PMI disabled)
    pub suffix_meta_ptr: u64, // optional per-lane [len|flags|(slot<<16), tok0..tok14]
}

/// DScale (`arxiv:2609.37532`) + CoRe-Draft (`arxiv:2612.06332`) dynamic verify-length layout
/// for multi-batch DFlash-2 (`L = 2..=4`), aligned to `Q_TILE = 8` rows so `L = 3..4` lanes with
/// moderate acceptance pack into `B = 32` (`g_mb_verify16_b32`, half the verify rows & Q2 sweeps).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MbDvlLayout {
    pub total_b: u32,
    pub tile_lanes: u32,
    pub tile_offs: u32,
    pub l_cnt: u32,
    pub lane_base: [u32; 4],
    pub lane_k: [u32; 4],
}

/// DForkTree (`arxiv:2611.12356`) session-local GPU n-gram PMI table geometry (`v0.20.0`).
/// 4 active slots x 4,096 u64 entries = 128 KiB (32 KiB/slot -> L1/L2-resident on GA102).
pub const DF_PMI_SLOTS: usize = 4;
pub const DF_PMI_ENTRIES: usize = 4096;
pub const DF_PMI_SLOT_BYTES: usize = DF_PMI_ENTRIES * 8;

/// SplitMix64 hash matching `gl_df_pmi_mix64` in `kernels/glimmer_sm86.cu` bit-for-bit.
#[inline]
pub const fn df_pmi_mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Pack a bigram `(b, c)` into a collision-free 64-bit key (vocab `< 2^18` fits in 20 bits/token).
#[inline]
pub const fn df_pmi_bigram_key(b: u32, c: u32) -> u64 {
    (((b as u64) & 0xF_FFFF) << 20) | ((c as u64) & 0xF_FFFF)
}

/// Pack a trigram `(a, b, c)` into a collision-free 64-bit key (bit 63 distinguishes trigrams).
#[inline]
pub const fn df_pmi_trigram_key(a: u32, b: u32, c: u32) -> u64 {
    (1u64 << 63)
        | (((a as u64) & 0xF_FFFF) << 40)
        | (((b as u64) & 0xF_FFFF) << 20)
        | ((c as u64) & 0xF_FFFF)
}

/// Encode `(hash, pmi_q8)` into a non-zero 64-bit table entry (`[63..16]=tag48`, `[15..0]=pmi_q8`).
#[inline]
pub const fn df_pmi_pack_entry(h: u64, pmi_q8: u16) -> u64 {
    let tag = h & !0xFFFFu64;
    let safe_tag = if tag == 0 { 0x0001_0000u64 } else { tag };
    safe_tag | (pmi_q8 as u64)
}

/// Closed-form truncated-geometric expected committed tokens `E[min(A, k)] = e * (1 - (1 - 1/e)^k)`
/// for a lane with uncensored mean acceptance `ema` (`A >= 1`). Uses a pure multiply-chain (`no_std`).
#[inline]
pub fn expected_commit_geom(ema: f32, k: u32) -> f32 {
    if k <= 1 {
        return k as f32;
    }
    let e = ema.clamp(1.0, 24.0);
    if e <= 1.0001 {
        return 1.0;
    }
    let p = 1.0 - 1.0 / e;
    let pk = match k {
        8 => {
            let p2 = p * p;
            let p4 = p2 * p2;
            p4 * p4
        }
        16 => {
            let p2 = p * p;
            let p4 = p2 * p2;
            let p8 = p4 * p4;
            p8 * p8
        }
        _ => {
            let mut res = 1.0f32;
            let mut base = p;
            let mut exp = k;
            while exp > 0 {
                if (exp & 1) != 0 {
                    res *= base;
                }
                base *= base;
                exp >>= 1;
            }
            res
        }
    };
    e * (1.0 - pk)
}

/// Closed-loop online speculative verification budget model (`LightSpec`, `arxiv:2612.17465`).
/// Tracks separate measured GPU step-time EMAs for `L=3` (`B=32/48`) and `L=4` (`B=32/48/64`)
/// MB-DF16 verify shapes, uses exact truncated-geometric `E[min(A, k)]`, and probes a near-tied
/// runner-up bucket (`>= 90%` of winner) every 32 steps to keep timing EMAs calibrated.
#[derive(Clone, Copy, Debug)]
pub struct LightSpecCostModel {
    pub l3_b32_ns_ema: f32,
    pub l3_b48_ns_ema: f32,
    pub l4_b32_ns_ema: f32,
    pub l4_b48_ns_ema: f32,
    pub l4_b64_ns_ema: f32,
    pub l3_steps: u32,
    pub l4_steps: u32,
}

impl Default for LightSpecCostModel {
    fn default() -> Self {
        Self::new()
    }
}

impl LightSpecCostModel {
    pub const fn new() -> Self {
        // Initial priors calibrated to GA102 RTX 3090 (375 W, mclk+1800 / gpc+195, CHGLKERN v19).
        Self {
            l3_b32_ns_ema: 35_000_000.0,
            l3_b48_ns_ema: 41_000_000.0,
            l4_b32_ns_ema: 37_000_000.0,
            l4_b48_ns_ema: 42_000_000.0,
            l4_b64_ns_ema: 47_000_000.0,
            l3_steps: 0,
            l4_steps: 0,
        }
    }

    /// Update the measured GPU latency EMA for `(l_cnt, total_b)`,
    /// preserving monotonicity `b32 <= b48 (<= b64)` within each `l_cnt` group.
    pub fn observe(&mut self, l_cnt: usize, total_b: u32, dt_ns: u64) {
        if dt_ns < 5_000_000 || dt_ns > 500_000_000 {
            return;
        }
        let obs = dt_ns as f32;
        const ALPHA: f32 = 0.20;
        if l_cnt == 3 {
            if total_b <= 32 {
                self.l3_b32_ns_ema = (1.0 - ALPHA) * self.l3_b32_ns_ema + ALPHA * obs;
                if self.l3_b48_ns_ema < self.l3_b32_ns_ema {
                    self.l3_b48_ns_ema = self.l3_b32_ns_ema;
                }
            } else {
                self.l3_b48_ns_ema = (1.0 - ALPHA) * self.l3_b48_ns_ema + ALPHA * obs;
                if self.l3_b32_ns_ema > self.l3_b48_ns_ema {
                    self.l3_b32_ns_ema = self.l3_b48_ns_ema;
                }
            }
        } else if l_cnt >= 4 {
            if total_b <= 32 {
                self.l4_b32_ns_ema = (1.0 - ALPHA) * self.l4_b32_ns_ema + ALPHA * obs;
                if self.l4_b48_ns_ema < self.l4_b32_ns_ema {
                    self.l4_b48_ns_ema = self.l4_b32_ns_ema;
                }
                if self.l4_b64_ns_ema < self.l4_b48_ns_ema {
                    self.l4_b64_ns_ema = self.l4_b48_ns_ema;
                }
            } else if total_b <= 48 {
                self.l4_b48_ns_ema = (1.0 - ALPHA) * self.l4_b48_ns_ema + ALPHA * obs;
                if self.l4_b48_ns_ema < self.l4_b32_ns_ema {
                    self.l4_b32_ns_ema = self.l4_b48_ns_ema;
                }
                if self.l4_b64_ns_ema < self.l4_b48_ns_ema {
                    self.l4_b64_ns_ema = self.l4_b48_ns_ema;
                }
            } else {
                self.l4_b64_ns_ema = (1.0 - ALPHA) * self.l4_b64_ns_ema + ALPHA * obs;
                if self.l4_b48_ns_ema > self.l4_b64_ns_ema {
                    self.l4_b48_ns_ema = self.l4_b64_ns_ema;
                }
                if self.l4_b32_ns_ema > self.l4_b48_ns_ema {
                    self.l4_b32_ns_ema = self.l4_b48_ns_ema;
                }
            }
        }
    }

    /// Select the `Q_TILE=8`-aligned DVL layout maximizing `sum_i E[min(A_i, k_i)] / ns`:
    /// - `L <= 2`: always `full_width(L)` (`16 + 16 = 32` already fits `B=32`).
    /// - `L == 3`: compare `B=32` (`16+8+8`, highest-EMA lane gets 16) vs `B=48` (`16+16+16`).
    /// - `L == 4`: compare `B=32` (`8+8+8+8`) vs `B=48` (`16+16+8+8`, top-2 lanes get 16) vs `B=64` (`16*4`).
    /// Every 32nd step for a given `L`, probes the runner-up bucket if within 10% of the winner.
    pub fn choose(&mut self, l_cnt: usize, acc_emas: &[f32; 4]) -> MbDvlLayout {
        let l = l_cnt.clamp(1, 4);
        if l <= 2 {
            return MbDvlLayout::full_width(l);
        }
        let exp_toks = |lane_k: &[u32; 4]| -> f32 {
            let mut s = 0.0f32;
            for i in 0..l {
                s += expected_commit_geom(acc_emas[i], lane_k[i]);
            }
            s
        };
        if l == 3 {
            let mut hi = 0usize;
            for i in 1..3 {
                if acc_emas[i] > acc_emas[hi] {
                    hi = i;
                }
            }
            let mut k32 = [8u32, 8, 8, 0];
            k32[hi] = 16;
            let k48 = [16u32, 16, 16, 0];
            let v32 = exp_toks(&k32) / self.l3_b32_ns_ema.max(1.0);
            let v48 = exp_toks(&k48) / self.l3_b48_ns_ema.max(1.0);
            self.l3_steps = self.l3_steps.wrapping_add(1);
            let probe = (self.l3_steps & 31) == 0;
            let pick = if v48 > v32 {
                if probe && v32 >= 0.90 * v48 { k32 } else { k48 }
            } else if probe && v48 >= 0.90 * v32 {
                k48
            } else {
                k32
            };
            return MbDvlLayout::from_lane_k(3, pick);
        }
        // L == 4: rank indices by descending acceptance EMA.
        let mut order = [0usize, 1, 2, 3];
        for i in 0..4 {
            for j in (i + 1)..4 {
                if acc_emas[order[j]] > acc_emas[order[i]] {
                    order.swap(i, j);
                }
            }
        }
        let k32 = [8u32, 8, 8, 8];
        let mut k48 = [8u32, 8, 8, 8];
        k48[order[0]] = 16;
        k48[order[1]] = 16;
        let k64 = [16u32, 16, 16, 16];

        let v32 = exp_toks(&k32) / self.l4_b32_ns_ema.max(1.0);
        let v48 = exp_toks(&k48) / self.l4_b48_ns_ema.max(1.0);
        let v64 = exp_toks(&k64) / self.l4_b64_ns_ema.max(1.0);
        let mut cands = [(v32, k32), (v48, k48), (v64, k64)];
        if cands[1].0 > cands[0].0 {
            cands.swap(0, 1);
        }
        if cands[2].0 > cands[0].0 {
            cands.swap(0, 2);
        }
        if cands[2].0 > cands[1].0 {
            cands.swap(1, 2);
        }
        self.l4_steps = self.l4_steps.wrapping_add(1);
        let probe = (self.l4_steps & 31) == 0;
        let pick = if probe && cands[1].0 >= 0.90 * cands[0].0 {
            cands[1].1
        } else {
            cands[0].1
        };
        MbDvlLayout::from_lane_k(4, pick)
    }
}

impl MbDvlLayout {
    /// Ceiling-reactive acceptance EMA threshold below which an 8-token DVL slice avoids wasted
    /// verify rows while keeping high-acceptance bursts at full 16 tokens (`arxiv:2608.30427`).
    pub const DVL8_EMA_THRESH: f32 = 7.2;

    /// Build a standard full-width `16` tokens/lane layout (`total_b = l_cnt * 16`).
    pub fn full_width(l_cnt: usize) -> Self {
        let l = l_cnt.clamp(1, 4);
        let mut lane_k = [0u32; 4];
        for k in lane_k.iter_mut().take(l) {
            *k = DF_BLOCK_SIZE as u32;
        }
        Self::from_lane_k(l, lane_k)
    }

    /// Select an `8`-row-tile-aligned DVL layout from per-lane acceptance EMAs:
    /// - `L = 2`: `16 + 16 = 32` (always fits `B = 32`).
    /// - `L = 3`: if the two lowest-EMA lanes are `< DVL8_EMA_THRESH`, pack `16 + 8 + 8 = 32`
    ///   (giving the highest-EMA lane full 16); else `16 + 16 + 16 = 48`.
    /// - `L = 4`: if all 4 lanes are `< DVL8_EMA_THRESH`, pack `8 + 8 + 8 + 8 = 32`; else `64`.
    pub fn choose(l_cnt: usize, acc_emas: &[f32; 4]) -> Self {
        let l = l_cnt.clamp(1, 4);
        if l <= 2 {
            return Self::full_width(l);
        }
        if l == 3 {
            let mut hi = 0usize;
            for i in 1..3 {
                if acc_emas[i] > acc_emas[hi] {
                    hi = i;
                }
            }
            let others_low = (0..3)
                .filter(|&i| i != hi)
                .all(|i| acc_emas[i] < Self::DVL8_EMA_THRESH);
            if others_low {
                let mut lane_k = [8u32, 8, 8, 0];
                lane_k[hi] = 16;
                return Self::from_lane_k(3, lane_k);
            }
            return Self::full_width(3);
        }
        if acc_emas.iter().all(|&e| e < Self::DVL8_EMA_THRESH) {
            return Self::from_lane_k(4, [8, 8, 8, 8]);
        }
        Self::full_width(4)
    }

    fn from_lane_k(l: usize, lane_k: [u32; 4]) -> Self {
        let mut lane_base = [0u32; 4];
        let mut tile_lanes = 0u32;
        let mut tile_offs = 0u32;
        let mut cur_row = 0u32;
        let mut cur_tile = 0u32;
        for li in 0..l {
            lane_base[li] = cur_row;
            let k = lane_k[li];
            let n_tiles = k / 8;
            for t in 0..n_tiles {
                tile_lanes |= (li as u32) << (cur_tile * 4);
                tile_offs |= t << (cur_tile * 4);
                cur_tile += 1;
            }
            cur_row += k;
        }
        Self {
            total_b: cur_row,
            tile_lanes,
            tile_offs,
            l_cnt: l as u32,
            lane_base,
            lane_k,
        }
    }

    pub fn encode_bytes(&self) -> [u8; 48] {
        let mut b = [0u8; 48];
        let words: [u32; 12] = [
            self.total_b,
            self.tile_lanes,
            self.tile_offs,
            self.l_cnt,
            self.lane_base[0],
            self.lane_base[1],
            self.lane_base[2],
            self.lane_base[3],
            self.lane_k[0],
            self.lane_k[1],
            self.lane_k[2],
            self.lane_k[3],
        ];
        for (i, w) in words.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        b
    }
}

/// Memoryless geometric ceiling-aware acceptance EMA update: when a lane hits a truncated
/// verify cap `k_i < 16`, substitute `E[A | A >= k_i] = k_i + max(ema - 1, 1)` so the EMA
/// tracks the uncensored geometric mean without oscillation spikes.
#[inline]
pub fn update_df_acc_ema(ema: f32, acc: u32, k_i: u32) -> f32 {
    let obs = if k_i < (DF_BLOCK_SIZE as u32) && acc >= k_i {
        let tail = if ema > 2.0 { ema - 1.0 } else { 1.0 };
        ((k_i as f32) + tail).min(24.0)
    } else {
        acc as f32
    };
    0.70 * ema + 0.30 * obs
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlDfCheckAccept {
    pub draft_ids: u64,
    pub target_out_tok: u64,
    pub pos_ptr: u64,
    pub accept_out: u64,
    pub anchor_out: u64,
    pub commit_b_out: u64,
    pub commit_pos_out: u64,
    pub ctx_len_inout: u64,
    pub block_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlMbDfAcceptPack {
    pub mb_draft_ids: u64,
    pub mb_out_tok: u64,
    pub mb_df_slot: u64,
    pub mb_df_pos: u64,
    pub batch_ptr: u64,
    pub mb_accept_out: u64,
    pub total_commit_b_out: u64,
    pub commit_src_row_out: u64,
    pub commit_slot_out: u64,
    pub commit_pos_out: u64,
    pub slot0_ctx_len_inout: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlKvCopy {
    pub dst: u64,
    pub src: u64,
    pub num_u32: u64,
    pub dvl_hdr_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlQuantNvfp4ToQ2 {
    pub wq_out: u64,
    pub sc_out: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub w_s2: f32,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlQ2QuantX {
    pub q2_xi: u64,
    pub q2_xd: u64,
    pub q2_xs: u64,
    pub q2_bad: u64,
    pub x_f32: u64,
    pub batch_ptr: u64,
    pub sample_cnt_ptr: u64,
    pub fixed_cnt: u32,
    pub is_tail: u32,
    pub hidden_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlLmHeadScreen1Q2 {
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub q2_xi: u64,
    pub q2_xd: u64,
    pub q2_xs: u64,
    pub wq: u64,
    pub sc: u64,
    pub sample_cnt_ptr: u64,
    pub inv_temp_ptr: u64,
    pub seed_ptr: u64,
    pub out_mult: f32,
    pub softcap: f32,
    pub fixed_cnt: u32,
    pub mode: u32, // 0=target scalar, 1=mb per-slot, 2=df_top16 raw, 3=tree16 per-node
    pub num_tiles: u32,
    pub grid_x: u32,
    pub samp_cfg_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlLmHeadRescoreNvfp4 {
    pub out_a: u64, // mode 0/1/3: out_tok; mode 2: out_vals
    pub out_b: u64, // mode 2: out_ids
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub x_f32: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub q2_bad: u64,
    pub batch_ptr: u64,
    pub sample_cnt_ptr: u64,
    pub inv_temp_ptr: u64,
    pub seed_ptr: u64,
    pub w_s2: f32,
    pub out_mult: f32,
    pub softcap: f32,
    /// Packed `(fixed_cnt & 0xFF) | ((is_tail & 1) << 8) | ((mode & 0xF) << 16) | ((grid_x & 0xFFF) << 20)`.
    pub flags_grid: u32,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub samp_cfg_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlPenUpdate {
    pub pen_counts: u64,
    pub mode_ptr: u64,
    pub slot_ptr: u64,
    pub cnt_ptr: u64,
    pub toks_ptr: u64,
    pub vocab_size: u32,
    pub slot_stride: u32,
}

#[inline]
pub const fn pack_gl_rescore_flags(fixed_cnt: u32, is_tail: u32, mode: u32, grid_x: u32) -> u32 {
    (fixed_cnt & 0xFF) | ((is_tail & 1) << 8) | ((mode & 0xF) << 16) | ((grid_x & 0xFFF) << 20)
}

// ---------------------------------------------------------------------------
// Ring-0 Muse-Glimmer Vision (`muse_glimmer_vision`) kernel parameter structs
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlVisInitMeta {
    pub win_idx: u64,
    pub rev_idx: u64,
    pub win_bounds: u64,
    pub rope_pos: u64,
    pub scalars: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlVisBf16Gemm {
    pub out: u64,
    pub x: u64,
    pub w: u64,
    pub batch_ptr: u64,
    pub n_out: u32,
    pub k_in: u32,
    pub flags: u32, // bit 0 = exact erf GELU
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlVisPosLnPrePerm {
    pub out_x: u64,
    pub patch_out: u64,
    pub pos_table: u64,
    pub ln_w: u64,
    pub ln_b: u64,
    pub win_idx: u64,
    pub scalars: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlVisLayerNormQuant {
    pub out_a: u64,
    pub out_sc: u64,
    pub x_in: u64,
    pub ln_w: u64,
    pub ln_b: u64,
    pub gather_idx: u64,
    pub rows_ptr: u64,
    pub mode: u32, // 0=f32, 1=mxfp8, 2=gather(rev_idx)+f32
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlVisQuantMxfp8 {
    pub out_data: u64,
    pub out_scales: u64,
    pub x: u64,
    pub batch_ptr: u64,
    pub k_in: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlVisMxfp8Gemm {
    pub out: u64,
    pub x_data: u64,
    pub x_scales: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub bias: u64,
    pub batch_ptr: u64,
    pub n_out: u32,
    pub k_in_flags: u32, // low 31 bits = k_in; bit 31 = add_resid
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlVisRope2d {
    pub qkv: u64,
    pub rope_pos: u64,
    pub n_patches_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlVisMha {
    pub out: u64,
    pub qkv: u64,
    pub win_bounds: u64,
    pub n_patches_ptr: u64,
    pub use_window: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlVisW4a16Gemm {
    pub out: u64,
    pub x: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub bias: u64,
    pub s2_ptr: u64,
    pub batch_ptr: u64,
    pub n_out: u32,
    pub k_in_flags: u32, // low 31 bits = k_in; bit 31 = exact erf GELU
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlVisPostOps {
    pub dst: u64,
    pub src: u64,
    pub scalars: u64,
    pub mode: u32, // 0=pixel_shuffle, 1=perception_norm_to_bf16, 2=patches_bf16_to_f32
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGlMbVerGqa {
    pub attn_out: u64,
    pub q_rot: u64,
    pub kv_cache_layer: u64,
    pub qkvg_in: u64,
    pub slot_pos_ptr: u64,
    pub batch_ptr: u64,
    pub slot_ids_ptr: u64,
    pub slot_kv_stride: u64,
    pub out_data: u64,
    pub out_scales: u64,
    pub out_s2: u64,
    pub is_swa: u32,
    pub swa_window: u32,
    pub attn_scale: f32,
    pub _pad: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_header_sizes_and_alignment() {
        assert_eq!(size_of::<GlimmerLayerOffsets>(), 120);
        assert_eq!(size_of::<GlimmerDfLayerOffsets>(), 144);
        assert_eq!(size_of::<GlimmerDFlash2Offsets>(), 824);
        assert_eq!(GlimmerHeader::SIZE, 7288);
        assert!(scratch::DF_CONV_PART + 512 * 1024 <= scratch::ARENA_BYTES);
        assert!(gl_vis::S_END <= scratch::ARENA_BYTES);
        assert_eq!(gl_vis::WEIGHTS_TOTAL_BYTES % 256, 0);
        assert_eq!(gl_vis::FULL_ATTN_MASK.count_ones(), 13);
        assert!(gl_vis::is_full_attn_layer(3));
        assert!(gl_vis::is_full_attn_layer(49));
        assert!(!gl_vis::is_full_attn_layer(0));
        assert!(!gl_vis::is_full_attn_layer(48));
        // Every CB0 param struct MUST fit in 128 bytes (`CB0_STRIDE - CB0_OFF_PARAM_BASE`).
        assert!(size_of::<PGlQuantNvfp4ToQ2>() <= 128);
        assert!(size_of::<PGlQ2QuantX>() <= 128);
        assert!(size_of::<PGlLmHeadScreen1Q2>() <= 128);
        assert!(size_of::<PGlLmHeadRescoreNvfp4>() <= 128);
        assert!(size_of::<PGlPostNormAddPreNorm>() <= 128);
        assert!(size_of::<PGlGqaPrefill>() <= 128);
        assert!(size_of::<PGlRmsNorm>() <= 128);
        assert!(size_of::<PGlDfConv2ProjPre>() <= 128);
        assert!(size_of::<PGlDfConv2Apply>() <= 128);
        assert!(size_of::<PGlDfConv2PostAddNorm>() <= 128);
        assert!(size_of::<PGlLmHeadSample1>() <= 128);
        assert!(size_of::<PGlLmHeadSample2>() <= 128);
        assert!(size_of::<PGlMbLmHeadSample1>() <= 128);
        assert!(size_of::<PGlVisInitMeta>() <= 128);
        assert!(size_of::<PGlVisBf16Gemm>() <= 128);
        assert!(size_of::<PGlVisPosLnPrePerm>() <= 128);
        assert!(size_of::<PGlVisLayerNormQuant>() <= 128);
        assert!(size_of::<PGlVisQuantMxfp8>() <= 128);
        assert!(size_of::<PGlVisMxfp8Gemm>() <= 128);
        assert!(size_of::<PGlVisRope2d>() <= 128);
        assert!(size_of::<PGlVisMha>() <= 128);
        assert!(size_of::<PGlVisW4a16Gemm>() <= 128);
        assert!(size_of::<PGlVisPostOps>() <= 128);
        assert!(size_of::<PGlDfQkRopeRing>() <= 128);
        assert!(size_of::<PGlDfWindowGqa>() <= 128);
        assert!(size_of::<PGlDfSelectWalk>() <= 128);
        assert_eq!(size_of::<PGlKvCopy>(), 32);
        assert_eq!(size_of::<PGlDfHiddenProjBf16>(), 48);
        assert_eq!(size_of::<PGlDfPairScores>(), 80);
        // Prefill Split-K=3 w_o/w_down partials (39 MiB) & g_df_commit_pf FP16 taps (32.5 MiB) fit in GATE_UP_OUT (78 MiB).
        assert!(scratch::GATE_UP_OUT + (3 * GL_MAX_BATCH * HIDDEN_SIZE * 4) as u64 <= scratch::FFN_ACT);
        assert!(scratch::GATE_UP_OUT + (GL_MAX_BATCH * 5 * HIDDEN_SIZE * 2) as u64 <= scratch::FFN_ACT);
        // Decode Split-K=5 Nvfp4GemmMb64 dfh.fc partials (8.125 MiB) fit in DF_CTX (13 MiB).
        assert!(scratch::DF_CTX + (5 * 64 * HIDDEN_SIZE * 4) as u64 <= scratch::DF_X);
        assert!(size_of::<PGlMbVerGqa>() <= 128);
        assert!(size_of::<PGlGqaReduceGate>() <= 128);
        assert!(size_of::<PGlGqaVerSplitk>() <= 128);
        assert!(size_of::<PGlDfInitBlock>() <= 128);
        assert!(size_of::<PGlDfTreeBuild>() <= 128);
        assert!(size_of::<PGlDfTreeAccept>() <= 128);
        assert!(size_of::<PGlTreeKvCompact>() <= 128);
        assert!(size_of::<PGlPenUpdate>() <= 128);
        assert!(scratch::SCALAR_MB_DF_Q2_CNT_HI + 4 <= scratch::EMBED_BF16);
        assert!(scratch::SCALAR_MB_DVL_HDR + 48 <= scratch::EMBED_BF16);
        assert!(scratch::SCALAR_MB_DF_BODY_B + 4 <= scratch::EMBED_BF16);
        assert!(scratch::SCALAR_MB_SUFFIX + 256 <= scratch::EMBED_BF16);
        assert!(scratch::SAMPLE_VALS + (GL_MAX_SAMPLE_BATCH * (LM_HEAD_GRID as usize) * 4 * 4) as u64 <= scratch::SAMPLE_IDS);
        assert!(scratch::SAMPLE_IDS + (GL_MAX_SAMPLE_BATCH * (LM_HEAD_GRID as usize) * 4 * 4) as u64 <= scratch::DF_TAPS);
        assert!(scratch::ACT_NVFP4_DATA + (GL_MAX_BATCH * 5 * HIDDEN_SIZE / 2) as u64 <= scratch::ACT_NVFP4_SC);
        assert!(scratch::ACT_NVFP4_SC + (GL_MAX_BATCH * 5 * HIDDEN_SIZE / 16) as u64 <= scratch::ACT_NVFP4_S2);
        // Per-layer-amax W4A16 dfh.fc (CHGLKERN v21): 5*512 s2 floats in ACT_NVFP4_S2,
        // 32.5 MiB prefill FP16 taps in FFN_ACT (39 MiB), 65 MiB Split-K=5 partials in GATE_UP_OUT (78 MiB).
        assert!(scratch::ACT_NVFP4_S2 + (GL_MAX_BATCH * 5 * 4) as u64 <= scratch::QKVG_OUT);
        assert!(scratch::FFN_ACT + (GL_MAX_BATCH * 5 * HIDDEN_SIZE * 2) as u64 <= scratch::SPLITK_PARTIAL);
        assert!(scratch::GATE_UP_OUT + (5 * GL_MAX_BATCH * HIDDEN_SIZE * 4) as u64 <= scratch::FFN_ACT);
        assert!(scratch::DF_PMI_TABLE + (DF_PMI_SLOTS * DF_PMI_SLOT_BYTES) as u64 <= scratch::ARENA_BYTES);
        assert!(scratch::DF_X + (32 * HIDDEN_SIZE * 4) as u64 <= scratch::DF_XN);
        assert!(scratch::DF_XN + (32 * HIDDEN_SIZE * 4) as u64 <= scratch::DF_CONV_COEFF);
        assert!(scratch::DF_CONV_COEFF + (32 * DF_CONV_PROJ_DIM * 4) as u64 <= scratch::DF_CONV_OUT);
        assert!(scratch::DF_CONV_OUT + (32 * HIDDEN_SIZE * 4) as u64 <= scratch::DF_QKV);
        assert!(scratch::DF_QKV + (GL_MAX_BATCH * DF_QKV_DIM * 4) as u64 <= scratch::DF_Q_ROT);
        assert!(scratch::DF_Q_ROT + (32 * DF_Q_DIM * 4) as u64 <= scratch::DF_K_BLK);
        assert!(scratch::DF_K_BLK + (32 * DF_KV_DIM * 4) as u64 <= scratch::DF_V_BLK);
        assert!(scratch::DF_V_BLK + (32 * DF_KV_DIM * 4) as u64 <= scratch::DF_ATTN_OUT);
        assert!(scratch::DF_ATTN_OUT + (32 * DF_Q_DIM * 4) as u64 <= scratch::DF_SUB_OUT);
        assert!(scratch::DF_SUB_OUT + (32 * HIDDEN_SIZE * 4) as u64 <= scratch::DF_GATE_UP);
        assert!(scratch::DF_GATE_UP + (32 * GATE_UP_DIM * 4) as u64 <= scratch::DF_FFN_ACT);
        assert!(scratch::DF_FFN_ACT + (32 * INTERMEDIATE_SIZE * 4) as u64 <= scratch::DF_TOP16_STAGE1_VAL);
        assert!(scratch::DF_CONV_PART + (2 * 4 * 16 * DF_CONV_PROJ_DIM * 4) as u64 <= scratch::Q2_X32_I8);
        assert!(scratch::DF_RA_TAPS + (6 * 5 * HIDDEN_SIZE * 4) as u64 <= scratch::DF_RA_CTX);
        assert!(scratch::DF_RA_CTX + (6 * HIDDEN_SIZE * 4) as u64 <= scratch::DF_RA_KV);
        assert!(scratch::DF_RA_KV + (DF_NUM_LAYERS * 6 * DF_KV_ROW_BYTES) as u64 <= scratch::ARENA_BYTES);
    }

    #[test]
    fn mb_dvl_layout_packs_low_accept_l3_l4_into_b32_and_expands_on_ceiling() {
        let l2 = MbDvlLayout::choose(2, &[4.0, 4.0, 0.0, 0.0]);
        assert_eq!(l2.total_b, 32);
        assert_eq!(l2.lane_k, [16, 16, 0, 0]);
        assert_eq!(l2.tile_lanes, 0x0000_1100);
        assert_eq!(l2.tile_offs, 0x0000_1010);

        let l3 = MbDvlLayout::choose(3, &[5.0, 10.5, 5.5, 0.0]);
        assert_eq!(l3.total_b, 32);
        assert_eq!(l3.lane_k, [8, 16, 8, 0]);
        assert_eq!(l3.lane_base, [0, 8, 24, 0]);
        assert_eq!(l3.tile_lanes, 0x0000_2110);
        assert_eq!(l3.tile_offs, 0x0000_0100);

        let l4_pack = MbDvlLayout::choose(4, &[5.2, 6.1, 4.7, 6.8]);
        assert_eq!(l4_pack.total_b, 32);
        assert_eq!(l4_pack.lane_k, [8, 8, 8, 8]);
        assert_eq!(l4_pack.lane_base, [0, 8, 16, 24]);
        assert_eq!(l4_pack.tile_lanes, 0x0000_3210);
        assert_eq!(l4_pack.tile_offs, 0x0000_0000);

        let boosted = update_df_acc_ema(5.2, 8, 8);
        assert!(boosted > MbDvlLayout::DVL8_EMA_THRESH);
        let l4_full = MbDvlLayout::choose(4, &[boosted, 6.1, 4.7, 6.8]);
        assert_eq!(l4_full.total_b, 64);
        assert_eq!(l4_full.lane_k, [16, 16, 16, 16]);
        assert_eq!(l4_full.tile_lanes, 0x3322_1100);
        assert_eq!(l4_full.tile_offs, 0x1010_1010);
    }

    #[test]
    fn lightspec_closed_loop_dvl_picks_b32_b48_or_b64_by_measured_throughput() {
        let mut m = LightSpecCostModel::new();
        // Exact truncated-geometric expectation sanity (e=3.0 vs e=7.5).
        let e3_k8 = expected_commit_geom(3.0, 8);
        let e3_k16 = expected_commit_geom(3.0, 16);
        assert!(e3_k8 > 2.85 && e3_k8 < 2.92);
        assert!(e3_k16 > 2.98 && e3_k16 <= 3.0);
        let e75_k8 = expected_commit_geom(7.5, 8);
        let e75_k16 = expected_commit_geom(7.5, 16);
        assert!(e75_k8 > 5.05 && e75_k8 < 5.18);
        assert!(e75_k16 > 6.70 && e75_k16 < 6.80);

        // Low acceptance (e=3.0 across all 4 lanes) -> B=32 (8+8+8+8) wins.
        let low4 = m.choose(4, &[3.0, 3.0, 3.0, 3.0]);
        assert_eq!(low4.total_b, 32);
        assert_eq!(low4.lane_k, [8, 8, 8, 8]);

        // Mixed 4way ([7.5, 7.5, 3.0, 3.0]) -> B=48 (16+16+8+8) beats both B=32 and B=64.
        let mixed4 = m.choose(4, &[7.5, 7.5, 3.0, 3.0]);
        assert_eq!(mixed4.total_b, 48);
        assert_eq!(mixed4.lane_k, [16, 16, 8, 8]);
        assert_eq!(mixed4.lane_base, [0, 16, 32, 40]);

        // High acceptance across all 4 lanes (e=7.5) -> B=64 (16*4) wins (no Jensen lock-in!).
        let hi4 = m.choose(4, &[7.5, 7.5, 7.5, 7.5]);
        assert_eq!(hi4.total_b, 64);
        assert_eq!(hi4.lane_k, [16, 16, 16, 16]);

        // Split L=3 vs L=4 EMAs: slow L=4 B=64 observations do not distort L=3 B=48 decisions.
        for _ in 0..10 {
            m.observe(4, 32, 30_000_000);
            m.observe(4, 48, 42_000_000);
            m.observe(4, 64, 70_000_000);
        }
        assert!(m.l4_b32_ns_ema <= m.l4_b48_ns_ema && m.l4_b48_ns_ema <= m.l4_b64_ns_ema);
        assert_eq!(m.choose(4, &[7.5, 7.5, 7.5, 7.5]).total_b, 32);
        assert_eq!(m.choose(3, &[7.5, 7.5, 7.5, 0.0]).total_b, 48);

        // 1-in-32 exploration probe picks runner-up when within 10% of winner, not when >10% worse.
        let mut p = LightSpecCostModel::new();
        for step in 1..=31 {
            let pick = p.choose(4, &[7.5, 7.5, 7.5, 7.5]);
            assert_eq!(pick.total_b, 64, "step {step} should pick winner B=64");
        }
        // On step 32, B=48 is within ~1.6% of B=64 -> probe fires!
        assert_eq!(p.choose(4, &[7.5, 7.5, 7.5, 7.5]).total_b, 48);
        // When e=3.0, runner-up B=48 is >10% below B=32 -> probe stays on B=32!
        p.l4_steps = 31;
        assert_eq!(p.choose(4, &[3.0, 3.0, 3.0, 3.0]).total_b, 32);
    }
}
