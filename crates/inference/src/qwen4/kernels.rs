//! Clean-room `CHQ4KERN` kernel bundle parser, scratch VRAM layout, and
//! `#[repr(C)]` CUDA 13.5 `sm_120a` `c[0x0][0x380..]` parameter structs.

use core::mem::size_of;

pub use crate::bundle::KernelMeta;
use crate::ipc::MAX_BATCH_SLOTS;

pub const KERNEL_MAGIC: [u8; 8] = *b"CHQ4KERN";
pub const KERNEL_VERSION: u32 = 1;
pub const NUM_KERNELS: usize = 124;

/// DFlash2 draft-vocabulary head mapping (`64 chunks x 657 cols = 42,048` rows).
pub const DF2_DRAFT_VOCAB_N: usize = 42_048;
pub const DF2_BASE_VOCAB_N: usize = 40_960;
pub const DF2_SPEC_VOCAB_START: u32 = 248_044;
pub const DF2_SPEC_VOCAB_N: usize = 64;
pub const DF2_CTX_RING_OFFSET: usize = DF2_BASE_VOCAB_N + DF2_SPEC_VOCAB_N; // 41,024
pub const DF2_CTX_RING_N: usize = DF2_DRAFT_VOCAB_N - DF2_CTX_RING_OFFSET;   // 1,024

/// Canonical kernel indices matching `tools/build_kernels.py` `KERNEL_NAMES`.
#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelId {
    InitResHc = 0,
    Bf16ToF32 = 1,
    HcNorm = 2,
    Bf16Matvec = 3,
    HcDownInject = 4,
    HcUpMix = 5,
    Bf16MatvecHcCombine = 6,
    PleFused = 7,
    GdnInProj = 8,
    GdnConvSilu = 9,
    GdnDeltaRule = 10,
    QsaQkvProj = 11,
    QsaQkRopeCache = 12,
    QsaGqaDecode = 13,
    MoeRouterTopk8 = 14,
    MoeNvfp4GateUp = 15,
    MoeNvfp4DownHc = 16,
    SharedGateUpSilu = 17,
    SampleStage1 = 18,
    SampleStage2 = 19,
    BInitResHc = 20,
    BHcNorm = 21,
    BBf16Gemm = 22,
    BHcDownInject = 23,
    BHcUpMix = 24,
    BBf16GemmHcCombine = 25,
    BPleFused = 26,
    BGdnInProj = 27,
    BGdnConvSilu = 28,
    BGdnDeltaRule = 29,
    BQsaQkvProj = 30,
    BQsaQkRopeCache = 31,
    BQsaGqaPrefill = 32,
    BMoeRouterTopk8 = 33,
    BMoeNvfp4GateUp = 34,
    BMoeNvfp4DownHc = 35,
    BSharedGateUpSilu = 36,
    I8Matvec = 37,
    BQuantI8 = 38,
    BTapCopy = 39,
    GdnCommitConvAll = 40,
    GdnCommitSAll = 41,
    PleCommitConv = 42,
    DfInitBlock = 43,
    DfRmsNormQuant = 44,
    DfConv2PreQuant = 45,
    DfConv2PostAdd = 46,
    DfQkRopeRing = 47,
    DfWindowGqa = 48,
    DfSwigluQuant = 49,
    DfTop16Stage2 = 50,
    BI8Gemm1W = 51,
    B8I8GemmHead = 52,
    BArgmaxS1 = 53,
    BArgmaxS2 = 54,
    BMoeGroupExperts = 55,
    BMoeReduceHc = 56,
    LoopCopyHc = 57,
    LoopEntryPrep = 58,
    LoopEntryFinish = 59,
    LoopMixerStage1 = 60,
    LoopMixerFinish = 61,
    MbPleFused = 62,
    MbGdnConvSilu = 63,
    MbGdnDeltaRule = 64,
    MbQsaQkRopeCache = 65,
    MbQsaGqaDecode = 66,
    MbArgmaxS1 = 67,
    MbGdnCommitConvAll = 68,
    MbGdnCommitSAll = 69,
    MbPleCommitConv = 70,
    MbDfInitBlock = 71,
    MbDfQkRopeRing = 72,
    MbDfWindowGqa = 73,
    MbDfSelectPath = 74,
    TcI8Gemm = 75,
    TcBf16Gemm = 76,
    PHcMixQuant = 77,
    PMoeGroupCsr = 78,
    PMoeNvfp4GateUp = 79,
    PMoeNvfp4DownAcc = 80,
    PMoeAddHc = 81,
    PQsaGqaPrefill = 82,
    PGdnChunk64Prep = 83,
    PGdnChunk64Recur = 84,
    PGdnChunk64Out = 85,
    BI8Gemm1WMapped = 86,
    DfTop16Stage1Mapped = 87,
    DfPairScores = 88,
    DfSelectWalk = 89,
    QuantI8ToNvfp4 = 90,
    BNvfp4Gemm1W = 91,
    BNvfp4Swiglu1W = 92,
    DfCheckAccept = 93,
    MbDfCheckAccept = 94,
    TcI8GemmMapped = 95,
    TcNvfp4Gemm = 96,
    TcNvfp4Swiglu = 97,
    VitBf16ToF32 = 98,
    VitPosAdd = 99,
    VitLayerNorm = 100,
    VitTcGemm = 101,
    VitFlashAttn = 102,
    VitF32ToBf16 = 103,
    LoraDownR16 = 104,
    LoraUpAddR16 = 105,
    TcLoraDownR16 = 106,
    TcLoraUpAddR16 = 107,
    B8MoeNvfp4GateUp = 108,
    B8MoeNvfp4DownHc = 109,
    LoopCopyNormHc = 110,
    TcBf16SplitKReduce = 111,
    LoopMixerStage2 = 112,
    PQsaGqaPrefillReduce = 113,
    GdnSSnapFp8 = 114,
    GdnInProjNvfp4 = 115,
    GdnOutProjNvfp4Hc = 116,
    BGdnInProjNvfp4 = 117,
    BGdnOutProjNvfp4Hc = 118,
    PfNvfp4Gemm = 119,
    PGdnChunk64RecurV48 = 120,
    QsaHiDraftScore = 121,
    HiDraftTopk24 = 122,
    DfHiDraftXfer = 123,
}

impl KernelId {
    /// True when this `sm_120a` shader executes `griddepcontrol.wait` (`ACQBULK`)
    /// before reading any producer-written VRAM buffer, making it safe to launch
    /// early via Blackwell QMD v5.0 Programmatic Dependent Launch (PDL).
    #[inline]
    pub const fn is_pdl_consumer(self) -> bool {
        matches!(
            self,
            Self::BHcNorm
                | Self::BHcDownInject
                | Self::BHcUpMix
                | Self::BBf16Gemm
                | Self::BBf16GemmHcCombine
                | Self::BGdnInProj
                | Self::BGdnConvSilu
                | Self::BGdnDeltaRule
                | Self::BQsaQkvProj
                | Self::BQsaQkRopeCache
                | Self::BQsaGqaPrefill
                | Self::QsaGqaDecode
                | Self::BMoeRouterTopk8
                | Self::BMoeNvfp4GateUp
                | Self::BMoeNvfp4DownHc
                | Self::B8MoeNvfp4GateUp
                | Self::B8MoeNvfp4DownHc
                | Self::BSharedGateUpSilu
                | Self::BMoeGroupExperts
                | Self::BMoeReduceHc
                | Self::MbPleFused
                | Self::MbGdnConvSilu
                | Self::MbGdnDeltaRule
                | Self::MbQsaQkRopeCache
                | Self::MbQsaGqaDecode
                | Self::BI8Gemm1W
                | Self::BI8Gemm1WMapped
                | Self::BArgmaxS1
                | Self::BArgmaxS2
                | Self::MbArgmaxS1
                | Self::DfInitBlock
                | Self::DfRmsNormQuant
                | Self::DfConv2PreQuant
                | Self::DfConv2PostAdd
                | Self::DfQkRopeRing
                | Self::DfWindowGqa
                | Self::DfTop16Stage1Mapped
                | Self::DfTop16Stage2
                | Self::DfPairScores
                | Self::DfSelectWalk
                | Self::MbDfInitBlock
                | Self::MbDfQkRopeRing
                | Self::MbDfWindowGqa
                | Self::MbDfSelectPath
                | Self::BNvfp4Gemm1W
                | Self::BNvfp4Swiglu1W
                | Self::TcI8GemmMapped
                | Self::TcNvfp4Gemm
                | Self::TcNvfp4Swiglu
                | Self::VitPosAdd
                | Self::VitLayerNorm
                | Self::VitTcGemm
                | Self::VitFlashAttn
                | Self::VitF32ToBf16
                | Self::LoopCopyHc
                | Self::LoopCopyNormHc
                | Self::LoopEntryPrep
                | Self::LoopEntryFinish
                | Self::LoopMixerStage1
                | Self::LoopMixerStage2
                | Self::LoopMixerFinish
                | Self::LoraDownR16
                | Self::LoraUpAddR16
                | Self::TcLoraDownR16
                | Self::TcLoraUpAddR16
                | Self::BInitResHc
                | Self::BQuantI8
                | Self::BTapCopy
                | Self::PleFused
                | Self::BPleFused
                | Self::DfSwigluQuant
                | Self::TcI8Gemm
                | Self::TcBf16Gemm
                | Self::TcBf16SplitKReduce
                | Self::PHcMixQuant
                | Self::PMoeGroupCsr
                | Self::PMoeNvfp4GateUp
                | Self::PMoeNvfp4DownAcc
                | Self::PMoeAddHc
                | Self::PQsaGqaPrefill
                | Self::PQsaGqaPrefillReduce
                | Self::PGdnChunk64Prep
                | Self::PGdnChunk64Recur
                | Self::PGdnChunk64Out
                | Self::BGdnInProjNvfp4
                | Self::BGdnOutProjNvfp4Hc
                | Self::PfNvfp4Gemm
                | Self::PGdnChunk64RecurV48
        )
    }
}

/// Parsed `CHQ4KERN` bundle referencing raw SASS code inside `-initrd`.
pub type KernelBundle<'a> = crate::bundle::KernelBundle<'a, NUM_KERNELS>;

#[inline]
pub fn parse_kernel_bundle(raw: &[u8]) -> Option<KernelBundle<'_>> {
    crate::bundle::KernelBundle::parse(raw, &KERNEL_MAGIC, KERNEL_VERSION)
}

/// Fixed offsets inside the single 48 MiB GDDR7 activation scratch arena.
/// Sized for up to `hidden_size=2560`, `hc_dim=10240`, `qsa_q_gate=12288`, `num_experts=512`, `top_k=10`.
pub mod scratch {
    pub const ARENA_BYTES: u64 = 48 * 1024 * 1024;

    // --- Scalars & Single-Token Decode Arena (0x0000_0000..0x003F_FFFF) ---
    pub const EMBED_BF16: u64 = 0x0000_0000;      // 8 KiB  [<=2560] BF16
    pub const SCALARS: u64 = 0x0000_4000;         // 256 B scalar control block
    pub const SCALAR_POS: u64 = SCALARS;          // u32
    pub const SCALAR_INV_TEMP: u64 = SCALARS + 4; // f32
    pub const SCALAR_SEED: u64 = SCALARS + 8;     // u64
    pub const SCALAR_OUT_TOK: u64 = SCALARS + 16; // u32
    pub const SCALAR_BATCH: u64 = SCALARS + 20;   // u32
    pub const SCALAR_VERIFY_MODE: u64 = SCALARS + 24; // u32 (0=normal prefill, 1=verify save-only)
    pub const SCALAR_ACCEPT_LEN: u64 = SCALARS + 28;  // u32 (1..=8)
    pub const SCALAR_DF_BATCH: u64 = SCALARS + 32;    // u32 (fixed 7 or 8 for DFlash2 draft/select)
    pub const SCALAR_DF_ANCHOR_ID: u64 = SCALARS + 36;// u32
    pub const SCALAR_DF_BATCH_8: u64 = SCALARS + 40;  // u32 (constant 8)
    pub const SCALAR_DF_BATCH_7: u64 = SCALARS + 44;  // u32 (constant 7)
    pub const SCALAR_ONE: u64 = SCALARS + 48;         // u32 (constant 1)
    pub const SCALAR_ROPE_DELTA: u64 = SCALARS + 52;  // i32 (mRoPE decode offset: rope_pos = pos + delta)
    pub const SCALAR_MROPE_MODE: u64 = SCALARS + 56;  // u32 (0 = 1D pos+delta, 1 = 3D MROPE_POS)
    pub const GDN_SNAP_DESC: u64 = 0x0000_4100;       // 32 B GdnSnapDesc for FP8 GDN S prefix snapshots
    pub const MB_DESC: u64 = 0x0000_4400;             // 720 B MbBatchDesc for multi-slot batching

    pub const RES_HC: u64 = 0x0001_0000;          // 64 KiB [4, <=2560] F32
    pub const X_NORM: u64 = 0x0002_0000;          // 64 KiB [4, <=2560] F32
    pub const HC_LO: u64 = 0x0003_0000;           // 4 KiB  [<=512] F32
    pub const HC_GATE: u64 = 0x0003_1000;         // 64 KiB [4, <=2560] F32
    pub const HC_INJECT: u64 = 0x0004_1000;       // 4 KiB  [4] F32
    pub const CUR: u64 = 0x0004_2000;             // 16 KiB [<=2560] F32

    pub const PLE_EMB: u64 = 0x0004_6000;         // 16 KiB [<=2560] F32
    pub const PLE_K_RAW: u64 = 0x0004_A000;       // 64 KiB [<=10240] F32
    pub const PLE_V: u64 = 0x0005_A000;           // 16 KiB [<=2560] F32

    pub const QKV: u64 = 0x0006_0000;             // 64 KiB [<=12288] F32
    pub const Z_BUF: u64 = 0x0007_0000;           // 32 KiB [<=6144] F32
    pub const A_BUF: u64 = 0x0007_8000;           // 4 KiB  [<=48] F32
    pub const B_BUF: u64 = 0x0007_9000;           // 4 KiB  [<=48] F32
    pub const QSA_GATE: u64 = 0x0008_8000;        // 32 KiB [<=6144] F32
    pub const QSA_K_RAW: u64 = 0x0009_0000;       // 4 KiB  [512] F32
    pub const QSA_V_RAW: u64 = 0x0009_1000;       // 4 KiB  [512] F32

    pub const ROUTER_LOGITS: u64 = 0x0009_2000;   // 4 KiB  [<=512] F32
    pub const TOP_IDS: u64 = 0x0009_3000;         // 4 KiB  [<=16] U32
    pub const TOP_WEIGHTS: u64 = 0x0009_4000;     // 4 KiB  [<=16] F32
    pub const MOE_ACT: u64 = 0x0009_8000;         // 64 KiB [<=16, <=640] F32
    pub const SH_SCALAR: u64 = 0x000A_9000;       // 4 KiB  [1] F32
    pub const SH_OUT: u64 = 0x000A_A000;          // 16 KiB [<=2560] F32

    pub const SAMPLE_VALS: u64 = 0x000B_0000;     // 4 KiB  [256] F32
    pub const SAMPLE_IDS: u64 = 0x000B_1000;      // 4 KiB  [256] U32
    pub const X_NORM_I8: u64 = 0x000B_2000;       // 16 KiB [4, <=2560] S8
    pub const X_NORM_SC: u64 = 0x000B_6000;       // 4 KiB  [4] F32
    pub const CUR_I8: u64 = 0x000B_7000;          // 4 KiB  [<=2560] S8
    pub const CUR_SC: u64 = 0x000B_8000;          // 4 KiB  [<=160] F32
    pub const ATTN_MID_I8: u64 = 0x000B_9000;     // 8 KiB  [<=6144] S8
    pub const ATTN_MID_SC: u64 = 0x000B_B000;     // 4 KiB  [<=48] F32
    pub const SH_MID_I8: u64 = 0x000B_C000;       // 4 KiB  [<=640] S8
    pub const SH_MID_SC: u64 = 0x000B_D000;       // 4 KiB  [<=40] F32
    pub const LOGITS: u64 = 0x0010_0000;          // ~1 MiB [248320] F32

    // --- Batched Prefill / Multi-Slot Arena (B <= 32, 0x0040_0000..0x027F_FFFF) ---
    pub const B_PAIRS_BF16: u64 = 0x0040_0000;    // 512 KiB [32, <=5120] BF16 (embed + ple pairs)
    pub const B_RES_HC: u64 = 0x0048_0000;        // 1.5 MiB [32, <=10240] F32
    pub const B_X_NORM: u64 = 0x0060_0000;        // 1.5 MiB [32, <=10240] F32
    pub const B_HC_LO: u64 = 0x0078_0000;         // 64 KiB  [32, <=512] F32
    pub const B_HC_INJECT: u64 = 0x0079_0000;     // 4 KiB   [32, 4] F32
    pub const B_CUR: u64 = 0x007A_0000;           // 512 KiB [32, <=2560] F32

    pub const B_PLE_EMB: u64 = 0x0082_0000;       // 512 KiB [32, <=2560] F32
    pub const B_PLE_K_RAW: u64 = 0x008A_0000;     // 1.5 MiB [32, <=10240] F32
    pub const B_PLE_V: u64 = 0x00A2_0000;         // 512 KiB [32, <=2560] F32

    pub const B_QKV: u64 = 0x00AA_0000;           // 2 MiB   [32, <=12288] F32
    pub const B_Z_BUF: u64 = 0x00CA_0000;         // 1 MiB   [32, <=6144] F32
    pub const B_A_BUF: u64 = 0x00DA_0000;         // 8 KiB   [32, <=48] F32
    pub const B_B_BUF: u64 = 0x00DA_2000;         // 8 KiB   [32, <=48] F32
    pub const B_QSA_GATE: u64 = 0x00EB_0000;      // 1 MiB   [32, <=6144] F32
    pub const B_QSA_K_RAW: u64 = 0x00FB_0000;     // 64 KiB  [32, 512] F32
    pub const B_QSA_V_RAW: u64 = 0x00FC_0000;     // 64 KiB  [32, 512] F32

    pub const B_ROUTER_LOGITS: u64 = 0x00FD_0000; // 128 KiB [32, <=512] F32
    pub const B_TOP_IDS: u64 = 0x00FF_0000;       // 8 KiB   [32, <=16] U32
    pub const B_TOP_WEIGHTS: u64 = 0x00FF_2000;   // 8 KiB   [32, <=16] F32
    pub const B_MOE_ACT: u64 = 0x0100_0000;       // 1 MiB   [32, <=10, <=640] F16/F32
    pub const B_SH_MID: u64 = 0x0110_0000;        // 128 KiB [32, <=640] F32
    pub const B_SH_SCALAR: u64 = 0x0112_0000;     // 4 KiB   [32] F32
    pub const B_SH_OUT: u64 = 0x0113_0000;        // 512 KiB [32, <=2560] F32
    pub const B_X_NORM_I8: u64 = 0x011B_0000;     // 512 KiB [32, <=10240] S8
    pub const B_X_NORM_SC: u64 = 0x0123_0000;     // 4 KiB   [32, 4] F32
    pub const B_CUR_I8: u64 = 0x0124_0000;        // 128 KiB [32, <=2560] S8
    pub const B_CUR_SC: u64 = 0x0126_0000;        // 4 KiB   [32] F32
    pub const B_ATTN_MID_I8: u64 = 0x0127_0000;   // 256 KiB [32, <=6144] S8
    pub const B_ATTN_MID_SC: u64 = 0x012B_0000;   // 8 KiB   [32, <=48] F32
    pub const B_SH_MID_I8: u64 = 0x012C_0000;     // 32 KiB  [32, <=640] S8
    pub const B_SH_MID_SC: u64 = 0x012D_0000;     // 4 KiB   [32] F32
    pub const B_MOE_EXP_IDS: u64 = 0x012E_0000;   // 4 KiB   [<=512] U32
    pub const B_MOE_EXP_COUNTS: u64 = 0x012E_1000;// 4 KiB   [<=512] U32
    pub const B_MOE_ACTIVE_CNT: u64 = 0x012E_2000;// 4 KiB   [1] U32
    pub const B_MOE_EXP_PAIRS: u64 = 0x012F_0000; // 64 KiB  [<=512, 32] U32
    pub const B_MOE_X_H16: u64 = 0x0130_0000;     // 256 KiB [32, <=2560] F16 (scaled 0.25x)
    pub const B_MOE_PARTIAL: u64 = 0x0134_0000;   // 4 MiB   [32, <=10, <=2560] F32
    pub const B_CUR_SC_P16: u64 = 0x0174_0000;    // 32 KiB  [32, <=160] F32 (per-16 scales for B_CUR_I8)

    // --- Looped-Qwen4 Workspace & Mixer Scratch (0x0180_0000..0x0213_0000) ---
    pub const LOOP_ANCHOR: u64 = 0x0180_0000;     // 1.5 MiB [32, <=10240] F32
    pub const LOOP_S_PREV: u64 = 0x0198_0000;     // 1.5 MiB [32, <=10240] F32
    pub const LOOP_S_HAT: u64 = 0x01B0_0000;      // 1.5 MiB [32, <=10240] F32
    pub const LOOP_CAT: u64 = 0x01C8_0000;        // 3 MiB   [32, <=20480] F32
    pub const LOOP_MID: u64 = 0x01F8_0000;        // 128 KiB [32, <=256] F32
    pub const LOOP_DELTA: u64 = 0x01FA_0000;      // 1.5 MiB [32, <=10240] F32
    pub const LOOP_A_RMS: u64 = 0x0212_0000;      // 4 KiB   [32, 4] F32
    pub const MROPE_POS: u64 = 0x0213_0000;       // 48 KiB  [4096, 3] U32 (pos_t, pos_h, pos_w)
    // --- Looped-Qwen3.8 Rank-16 LoRA Scratch (0x0214_0000..0x0219_0000) ---
    pub const LORA_Z: u64 = 0x0214_0000;          // 32 KiB  [<=16 slots, 32, 16] F32
    pub const LORA_SH_GATE: u64 = 0x0215_0000;    // 128 KiB [32, <=1024] F32
    pub const LORA_SH_UP: u64 = 0x0217_0000;      // 128 KiB [32, <=1024] F32
    // 14 MiB Split-K GQA FlashDecoding partials: [0..12 MiB] O[slot][256] F32, [12 MiB..] (m, l)[slot] F32
    pub const QSA_SPLIT_PARTIAL: u64 = 0x0220_0000;
}

/// Fixed offsets inside the GDDR7 DFlash2 + Verify workspace arena (B <= 32, MAX_BATCH_SLOTS = 8).
/// `K_RING` starts at `RING_BASE` (`0x0B80_0000`); `V_RING` follows immediately at
/// `RING_BASE + align_up(5 * hdr.df2_ring_layer_stride(), 1 MiB)`.
pub mod df {
    pub const RING_BASE: u64 = 0x0B80_0000;

    pub const GDN_PARAM_PTRS: u64 = 0x0000_0000;   // 2 KiB  [<=64, 2] U64 (T=3 / active)
    pub const GDN_PARAM_PTRS_T1: u64 = 0x0000_0800;// 2 KiB  [<=64, 2] U64 (T=1)
    pub const MASK_BF16: u64 = 0x0000_1000;        // 8 KiB  [<=2560] BF16
    pub const OUT_ARGMAX: u64 = 0x0000_B000;       // 4 KiB  [32] U32
    pub const DRAFT_IDS: u64 = 0x0000_C000;        // 4 KiB  [8, 8] U32
    pub const CAND_VALS: u64 = 0x0000_D000;        // 4 KiB  [32, 16] F32
    pub const CAND_IDS: u64 = 0x0000_E000;         // 4 KiB  [32, 16] U32
    pub const SEL_G: u64 = 0x0001_0000;            // 32 KiB [32, 256] F32
    pub const PART_VALS: u64 = 0x0002_0000;        // 128 KiB [32, 64, 16] F32
    pub const PART_IDS: u64 = 0x0004_0000;         // 128 KiB [32, 64, 16] U32

    pub const TAPS: u64 = 0x0006_0000;             // 1.75 MiB [32, <=12800] F32
    pub const TAPS_I8: u64 = 0x0022_0000;          // 512 KiB  [32, <=12800] S8
    pub const TAPS_SC: u64 = 0x002A_0000;          // 4 KiB    [32] F32
    pub const CTX_F32: u64 = 0x002B_0000;          // 512 KiB  [32, <=2560] F32
    pub const CTX_I8: u64 = 0x0033_0000;           // 128 KiB  [32, <=2560] S8
    pub const CTX_SC: u64 = 0x0035_0000;           // 4 KiB    [32] F32

    pub const X: u64 = 0x0036_0000;                // 512 KiB  [32, <=2560] F32
    pub const XN: u64 = 0x003E_0000;               // 512 KiB  [32, <=2560] F32
    pub const XN_I8: u64 = 0x0046_0000;            // 128 KiB  [32, <=2560] S8
    pub const XN_SC: u64 = 0x0048_0000;            // 4 KiB    [32] F32
    pub const DYN: u64 = 0x0049_0000;              // 128 KiB  [32, <=640] F32
    pub const CONV_I8: u64 = 0x004B_0000;          // 128 KiB  [32, <=4096] S8
    pub const CONV_SC: u64 = 0x004D_0000;          // 4 KiB    [32] F32
    pub const Q_RAW: u64 = 0x004E_0000;            // 512 KiB  [32, <=4096] F32
    pub const Q_ROT: u64 = 0x0056_0000;            // 512 KiB  [32, <=4096] F32
    pub const K_RAW: u64 = 0x005E_0000;            // 128 KiB  [32, <=1024] F32
    pub const V_RAW: u64 = 0x0060_0000;            // 128 KiB  [32, <=1024] F32
    pub const ATTN_OUT: u64 = 0x0062_0000;         // 512 KiB  [32, <=4096] F32
    pub const TMP: u64 = 0x006A_0000;              // 512 KiB  [32, <=2560] F32
    pub const GATE: u64 = 0x0072_0000;             // 1 MiB    [32, <=7680] F32
    pub const H_I8: u64 = 0x0092_0000;             // 256 KiB  [32, <=7680] S8
    pub const H_SC: u64 = 0x0096_0000;             // 4 KiB    [32] F32

    pub const PLE_BACKUP: u64 = 0x0098_0000;       // 3 MiB    [8, 9, <=10240] F32
    pub const PLE_GVN_SAVE: u64 = 0x00C8_0000;     // 1.5 MiB  [32, <=10240] F32
    pub const GDN_SAVE_AB: u64 = 0x00E0_0000;      // 1 MiB    [<=54, 32, <=96] F32
    pub const GDN_SAVE_CONV_IN: u64 = 0x00F0_0000; // 68 MiB   [<=54, 32, <=10240] F32
    pub const GDN_SAVE_QKV: u64 = 0x0530_0000;     // 68 MiB   [<=54, 32, <=10240] F32
    pub const LOGITS_B8: u64 = 0x0970_0000;        // 32 MiB   [32, 248320] F32
    pub const DRAFT_ROW_IDS: u64 = 0x0B70_0000;    // 256 KiB  [42048] U32 (40960 base + 64 spec + 1024 ctx ring)
    pub const PAIR_DOTS: u64 = 0x0B74_0000;        // 16 KiB   [7, 16, 16] F32
    pub const ANCHOR_BF16: u64 = 0x0B75_0000;      // 64 KiB   [8, <=2560] BF16 (up to 8 anchors for MB-DF2)
    pub const HIDRAFT_SEL: u64 = 0x0B76_0000;      // 4 KiB    [8, 32] U32 ([count, far_pages, pages[0..24]])
    pub const HIDRAFT_DESC: u64 = 0x0B76_1000;     // 4 KiB    HiDraftXferDesc for k_df_hidraft_xfer
}

#[inline]
pub fn param_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((val as *const T) as *const u8, size_of::<T>()) }
}

// --- Single-token decode parameter structs ---

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PInitResHc {
    pub res_hc: u64,
    pub embed_bf16: u64,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBf16ToF32 {
    pub dst: u64,
    pub src: u64,
    pub n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PHcNorm {
    pub x_norm: u64,
    pub x_norm_i8: u64,
    pub x_norm_sc: u64,
    pub res_hc: u64,
    pub w_bf16: u64,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBf16Matvec {
    pub out: u64,
    pub w: u64,
    pub x: u64,
    pub m: u32,
    pub k: u32,
    pub scale: f32,
    pub act_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PHcDownInject {
    pub lo_out: u64,
    pub inject_out: u64,
    pub w_down: u64,
    pub w_inject: u64,
    pub x_norm: u64,
    pub x_norm_i8: u64,
    pub x_norm_sc: u64,
    pub hidden_size: u32,
    pub hc_lowrank: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PHcUpMix {
    pub cur: u64,
    pub cur_i8: u64,
    pub cur_sc: u64,
    pub w_up: u64,
    pub lo: u64,
    pub x_norm: u64,
    pub hidden_size: u32,
    pub hc_lowrank: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBf16MatvecHcCombine {
    pub res_hc: u64,
    pub w: u64,
    pub x_i8: u64,
    pub x_scales: u64,
    pub inject: u64,
    pub k: u32,
    pub head_shift: u32,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPleFused {
    pub res_hc: u64,
    pub ple_k_raw: u64,
    pub ple_v: u64,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    pub conv_w: u64,
    pub conv_state: u64,
    pub pos_ptr: u64,
    pub hidden_size: u32,
    pub inv_sqrt_h: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnInProj {
    pub out_qkv: u64,
    pub out_z: u64,
    pub out_a: u64,
    pub out_b: u64,
    pub w_qkv: u64,
    pub w_z: u64,
    pub w_a: u64,
    pub w_b: u64,
    pub x: u64,
    pub x_i8: u64,
    pub x_sc_ptr: u64,
    pub hidden_size: u32,
    pub gdn_qkv: u32,
    pub gdn_v_dim: u32,
    pub gdn_v_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnConvSilu {
    pub qkv: u64,
    pub conv_w: u64,
    pub conv_state: u64,
    pub gdn_qkv: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnDeltaRule {
    pub out_i8: u64,
    pub out_sc: u64,
    pub qkv: u64,
    pub z: u64,
    pub a_in: u64,
    pub b_in: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub norm_w: u64,
    pub state_s: u64,
    pub gdn_k_heads: u32,
    pub gdn_v_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQsaQkvProj {
    pub out_q: u64,
    pub out_k: u64,
    pub out_v: u64,
    pub w_q: u64,
    pub w_k: u64,
    pub w_v: u64,
    pub x_i8: u64,
    pub x_sc_ptr: u64,
    pub hidden_size: u32,
    pub q_rows: u32,
    pub kv_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQsaQkRopeCache {
    pub q_out: u64,
    pub gate_out: u64,
    pub kv_pool: u64,
    pub block_table: u64,
    pub q_gate_raw: u64,
    pub k_raw: u64,
    pub v_raw: u64,
    pub q_norm_w: u64,
    pub k_norm_w: u64,
    pub pos_ptr: u64,
    pub max_blocks: u32,
    pub q_heads: u32,
    pub rope_delta_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQsaGqaDecode {
    pub attn_out_i8: u64,
    pub attn_out_sc: u64,
    pub partial_buf: u64,
    pub gate: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub q_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMoeRouterTopk8 {
    pub top_ids: u64,
    pub top_weights: u64,
    pub logits: u64,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMoeNvfp4GateUp {
    pub act_out: u64,
    pub gate_base: u64,
    pub up_base: u64,
    pub x: u64,
    pub top_ids: u64,
    pub hidden_size: u32,
    pub moe_inter: u32,
    pub num_experts: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMoeNvfp4DownHc {
    pub res_hc: u64,
    pub down_base: u64,
    pub act_in: u64,
    pub top_ids: u64,
    pub top_weights: u64,
    pub sh_out: u64,
    pub sh_scalar: u64,
    pub inject: u64,
    pub hidden_size: u32,
    pub moe_inter: u32,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PSharedGateUpSilu {
    pub out_mid_i8: u64,
    pub out_mid_sc: u64,
    pub out_scalar: u64,
    pub w_gate: u64,
    pub w_up: u64,
    pub w_sh_gate: u64,
    pub x: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub hidden_size: u32,
    pub shared_inter: u32,
    pub lora_gate: u64,
    pub lora_up: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PSampleStage1 {
    pub block_vals: u64,
    pub block_ids: u64,
    pub logits: u64,
    pub vocab: u32,
    pub _pad: u32,
    pub inv_temp_ptr: u64,
    pub seed_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PSampleStage2 {
    pub out_token: u64,
    pub block_vals: u64,
    pub block_ids: u64,
}

// --- Batched prefill (B <= 16) parameter structs ---

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBInitResHc {
    pub res_hc: u64,
    pub ple_emb: u64,
    pub pairs_bf16: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBHcNorm {
    pub x_norm: u64,
    pub x_norm_i8: u64,
    pub x_norm_sc: u64,
    pub res_hc: u64,
    pub w_bf16: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBBf16Gemm {
    pub out: u64,
    pub w: u64,
    pub x: u64,
    pub m: u32,
    pub k: u32,
    pub scale: f32,
    pub act_mode: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBHcDownInject {
    pub lo_out: u64,
    pub inject_out: u64,
    pub w_down: u64,
    pub w_inject: u64,
    pub x_norm: u64,
    pub x_norm_i8: u64,
    pub x_norm_sc: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
    pub hc_lowrank: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBHcUpMix {
    pub cur: u64,
    pub cur_i8: u64,
    pub cur_sc_p16: u64,
    pub w_up: u64,
    pub lo: u64,
    pub x_norm: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
    pub hc_lowrank: u32,
    pub moe_x_fp4: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBBf16GemmHcCombine {
    pub res_hc: u64,
    pub w: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub inject: u64,
    pub k: u32,
    pub head_shift: u32,
    pub batch_ptr: u64,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBPleFused {
    pub res_hc: u64,
    pub ple_k_raw: u64,
    pub ple_v: u64,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    pub conv_w: u64,
    pub conv_state: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub verify_mode_ptr: u64,
    pub conv_backup: u64,
    pub ple_gvn_save: u64,
    pub hidden_size: u32,
    pub inv_sqrt_h: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBGdnInProj {
    pub out_qkv: u64,
    pub out_z: u64,
    pub out_a: u64,
    pub out_b: u64,
    pub w_qkv: u64,
    pub w_z: u64,
    pub w_a: u64,
    pub w_b: u64,
    pub x: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
    pub gdn_qkv: u32,
    pub gdn_v_dim: u32,
    pub gdn_v_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBGdnConvSilu {
    pub qkv: u64,
    pub conv_w: u64,
    pub conv_state: u64,
    pub batch_ptr: u64,
    pub verify_mode_ptr: u64,
    pub save_conv_in: u64,
    pub save_qkv: u64,
    pub gdn_qkv: u32,
    pub gdn_idx: u32,
    pub desc: u64,
    pub gdn_k_heads: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<PBGdnConvSilu>() <= 128);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBGdnDeltaRule {
    pub out_i8: u64,
    pub out_sc: u64,
    pub qkv: u64,
    pub z: u64,
    pub a_in: u64,
    pub b_in: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub norm_w: u64,
    pub state_s: u64,
    pub batch_ptr: u64,
    pub verify_mode_ptr: u64,
    pub save_ab: u64,
    pub gdn_qkv: u32,
    pub gdn_k_heads: u32,
    pub gdn_v_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBQsaQkvProj {
    pub out_q: u64,
    pub out_k: u64,
    pub out_v: u64,
    pub w_q: u64,
    pub w_k: u64,
    pub w_v: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
    pub q_rows: u32,
    pub kv_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBQsaQkRopeCache {
    pub q_out: u64,
    pub gate_out: u64,
    pub kv_pool: u64,
    pub block_table: u64,
    pub q_gate_raw: u64,
    pub k_raw: u64,
    pub v_raw: u64,
    pub q_norm_w: u64,
    pub k_norm_w: u64,
    pub pos_ptr: u64,
    pub max_blocks: u32,
    pub q_heads: u32,
    pub batch_ptr: u64,
    pub rope_delta_ptr: u64,
    pub mrope_pos: u64,
    pub mrope_mode_ptr: u64,
    pub desc: u64,
}
const _: () = assert!(core::mem::size_of::<PBQsaQkRopeCache>() <= 128);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBQsaGqaPrefill {
    pub partial_buf: u64,
    pub q: u64,
    pub kv_pool: u64,
    pub block_table: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub max_blocks: u32,
    pub q_heads: u32,
    pub q_per_kv: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBMoeRouterTopk8 {
    pub top_ids: u64,
    pub top_weights: u64,
    pub logits: u64,
    pub batch_ptr: u64,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBMoeGroupExperts {
    pub exp_ids: u64,
    pub exp_counts: u64,
    pub exp_pairs: u64,
    pub active_cnt: u64,
    pub x_h16: u64,
    pub x_f32: u64,
    pub top_ids: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBMoeNvfp4GateUp {
    pub act_out_h16: u64,
    pub gate_base: u64,
    pub up_base: u64,
    pub x_h16: u64,
    pub exp_ids: u64,
    pub exp_counts: u64,
    pub exp_pairs: u64,
    pub active_cnt: u64,
    pub hidden_size: u32,
    pub moe_inter: u32,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBMoeNvfp4DownHc {
    pub partial_out: u64,
    pub down_base: u64,
    pub act_in_h16: u64,
    pub exp_ids: u64,
    pub exp_counts: u64,
    pub exp_pairs: u64,
    pub active_cnt: u64,
    pub top_weights: u64,
    pub hidden_size: u32,
    pub moe_inter: u32,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBMoeReduceHc {
    pub res_hc: u64,
    pub partial_in: u64,
    pub top_weights: u64,
    pub sh_out: u64,
    pub sh_scalar: u64,
    pub inject: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBSharedGateUpSilu {
    pub out_mid: u64,
    pub out_scalar: u64,
    pub w_gate: u64,
    pub w_up: u64,
    pub w_sh_gate: u64,
    pub x: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
    pub shared_inter: u32,
    pub lora_gate: u64,
    pub lora_up: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PI8Matvec {
    pub out: u64,
    pub w: u64,
    pub x_i8: u64,
    pub x_sc_ptr: u64,
    pub m: u32,
    pub k: u32,
    pub scale: f32,
    pub act_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBI8Gemm {
    pub out: u64,
    pub w: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub m: u32,
    pub k: u32,
    pub scale: f32,
    pub act_mode: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBQuantI8 {
    pub dst_i8: u64,
    pub dst_sc: u64,
    pub src: u64,
    pub n: u32,
    pub _pad: u32,
    pub batch_ptr: u64,
}

// --- DFlash2 + Verify parameter structs (kernels 41..54) ---

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBTapCopy {
    pub df_taps: u64,
    pub src: u64,
    pub slot: u32,
    pub hidden_size: u32,
    pub batch_ptr: u64,
    pub tap_hc_mean: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnCommitConvAll {
    pub gdn_conv_base: u64,
    pub save_conv_in_base: u64,
    pub accept_len_ptr: u64,
    pub gdn_qkv: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnCommitSAll {
    pub gdn_s_base: u64,
    pub save_qkv_base: u64,
    pub save_ab_base: u64,
    pub gdn_param_ptrs: u64,
    pub accept_len_ptr: u64,
    pub gdn_qkv: u32,
    pub gdn_k_heads: u32,
    pub gdn_v_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPleCommitConv {
    pub conv_state: u64,
    pub conv_backup: u64,
    pub ple_gvn_save: u64,
    pub pos_ptr: u64,
    pub accept_len_ptr: u64,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfInitBlock {
    pub x_out: u64,
    pub anchor_bf16: u64,
    pub mask_bf16: u64,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfRmsNormQuant {
    pub y_f32: u64,
    pub y_i8: u64,
    pub y_sc: u64,
    pub src: u64,
    pub w_bf16: u64,
    pub row_offset: u32,
    pub hidden_size: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfConv2PreQuant {
    pub y_i8: u64,
    pub y_sc: u64,
    pub z: u64,
    pub dyn_in: u64,
    pub base_k: u64,
    pub hidden_size: u32,
    pub block_size: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfConv2PostAdd {
    pub x: u64,
    pub z: u64,
    pub dyn_in: u64,
    pub base_k: u64,
    pub hidden_size: u32,
    pub block_size: u32,
    pub batch_ptr: u64,
    pub y_f32: u64,
    pub y_i8: u64,
    pub y_sc: u64,
    pub norm_w: u64,
    pub norm_row_offset: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfQkRopeRing {
    pub q_out: u64,
    pub k_ring: u64,
    pub v_ring: u64,
    pub q_in: u64,
    pub k_in: u64,
    pub v_in: u64,
    pub q_norm_w: u64,
    pub k_norm_w: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub has_q: u32,
    pub df_q_heads: u32,
    pub df_kv_heads: u32,
    pub rope_inv_step: f32,
    pub desc: u64,
    pub df_layer_idx: u32,
    pub df_ring_layer_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfWindowGqa {
    pub attn_out: u64,
    pub partial_buf: u64,
    pub q: u64,
    pub k_ring: u64,
    pub v_ring: u64,
    pub pos_ptr: u64,
    pub df_q_heads: u32,
    pub df_kv_heads: u32,
    pub is_causal: u32,
    pub block_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfSwigluQuant {
    pub h_i8: u64,
    pub h_sc: u64,
    pub gate: u64,
    pub up: u64,
    pub df_inter: u32,
    pub _pad: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfTop16Stage2 {
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub out_argmax: u64,
    pub part_vals: u64,
    pub part_ids: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBArgmaxS1 {
    pub part_vals: u64,
    pub part_ids: u64,
    pub logits: u64,
    pub batch_ptr: u64,
    pub inv_temp_ptr: u64,
    pub seed_ptr: u64,
    pub pos_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBArgmaxS2 {
    pub out_argmax: u64,
    pub part_vals: u64,
    pub part_ids: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoopCopyHc {
    pub dst: u64,
    pub src: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoopEntryPrep {
    pub cat_out: u64,
    pub s_hat_out: u64,
    pub anchor_rms_out: u64,
    pub anchor: u64,
    pub s_prev: u64,
    pub norm_a_1p: u64,
    pub norm_s_1p: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoopEntryFinish {
    pub res_hc: u64,
    pub anchor: u64,
    pub s_hat: u64,
    pub delta: u64,
    pub anchor_rms: u64,
    pub gs_tanh: u64,
    pub gm_tanh: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoopMixerStage1 {
    pub partials: u64,
    pub w_a: u64,
    pub x: u64,
    pub x_scale_vec: u64,
    pub batch_ptr: u64,
    pub rank: u32,
    pub k: u32,
}
const _: () = assert!(size_of::<PLoopMixerStage1>() == 48);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoopMixerStage2 {
    pub dst: u64,
    pub w_b: u64,
    pub partials: u64,
    pub gamma_tanh: u64,
    pub one_plus_dkappa_tanh: u64,
    pub batch_ptr: u64,
    pub hc_dim: u32,
    pub rank: u32,
    pub split_k: u32,
    pub fuse_finish: u32,
}
const _: () = assert!(size_of::<PLoopMixerStage2>() == 64);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoopMixerFinish {
    pub res_hc: u64,
    pub delta: u64,
    pub gamma_tanh: u64,
    pub one_plus_dkappa_tanh: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoraDownR16 {
    pub z_base: u64,
    pub x_ptr: u64,
    pub x_sc: u64,
    pub w_a: [u64; 4],
    pub batch_ptr: u64,
    pub z_slot_stride: u64,
    pub k: u32,
    pub sc_group_size: u32,
    pub count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoraUpAddR16 {
    pub out: [u64; 4],
    pub w_b: [u64; 4],
    pub z_base: u64,
    pub hc_inj: u64,
    pub batch_ptr: u64,
    pub z_slot_stride: u64,
    pub n: [u32; 4],
    pub mode: u32,
    pub count: u32,
}

/// Multi-slot continuous batch + DFlash2 descriptor placed at `scratch::MB_DESC` (688 B).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MbBatchDesc {
    pub batch_size: u32,
    pub tokens_per_lane: u32,
    pub verify_mode: u32,
    pub _pad0: u32,
    pub pos: [u32; MAX_BATCH_SLOTS],
    pub kv_max_blocks: [u32; MAX_BATCH_SLOTS],
    pub accept_len: [u32; MAX_BATCH_SLOTS],
    pub anchor_id: [u32; MAX_BATCH_SLOTS],
    pub inv_temp: [f32; MAX_BATCH_SLOTS],
    pub seed: [u64; MAX_BATCH_SLOTS],
    pub gdn_s_base: [u64; MAX_BATCH_SLOTS],
    pub gdn_conv_base: [u64; MAX_BATCH_SLOTS],
    pub ple_conv_base: [u64; MAX_BATCH_SLOTS],
    pub kv_block_table: [u64; MAX_BATCH_SLOTS],
    pub kv_pool_base: [u64; MAX_BATCH_SLOTS],
    pub df_k_ring_base: [u64; MAX_BATCH_SLOTS],
    pub df_v_ring_base: [u64; MAX_BATCH_SLOTS],
    pub rope_delta: [i32; MAX_BATCH_SLOTS],
}

const _: () = {
    assert!(size_of::<MbBatchDesc>() == 720);
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbPleFused {
    pub res_hc: u64,
    pub ple_k_raw: u64,
    pub ple_v: u64,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    pub conv_w: u64,
    pub desc: u64,
    pub conv_backup: u64,
    pub ple_gvn_save: u64,
    pub hidden_size: u32,
    pub inv_sqrt_h: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbGdnConvSilu {
    pub qkv: u64,
    pub conv_w: u64,
    pub desc: u64,
    pub save_conv_in: u64,
    pub save_qkv: u64,
    pub gdn_idx: u32,
    pub gdn_qkv: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbGdnDeltaRule {
    pub out_i8: u64,
    pub out_sc: u64,
    pub qkv: u64,
    pub z: u64,
    pub a_in: u64,
    pub b_in: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub norm_w: u64,
    pub desc: u64,
    pub save_ab: u64,
    pub gdn_idx: u32,
    pub gdn_qkv: u32,
    pub gdn_k_heads: u32,
    pub gdn_v_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbQsaQkRopeCache {
    pub q_out: u64,
    pub gate_out: u64,
    pub q_gate_raw: u64,
    pub k_raw: u64,
    pub v_raw: u64,
    pub q_norm_w: u64,
    pub k_norm_w: u64,
    pub desc: u64,
    pub qsa_idx: u32,
    pub q_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbQsaGqaDecode {
    pub attn_out_i8: u64,
    pub attn_out_sc: u64,
    pub partial_buf: u64,
    pub q: u64,
    pub gate: u64,
    pub desc: u64,
    pub qsa_idx: u32,
    pub q_heads: u32,
    pub q_per_kv: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbArgmaxS1 {
    pub part_vals: u64,
    pub part_ids: u64,
    pub logits: u64,
    pub desc: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbGdnCommitConvAll {
    pub save_conv_in_base: u64,
    pub desc: u64,
    pub gdn_qkv: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbGdnCommitSAll {
    pub save_qkv_base: u64,
    pub save_ab_base: u64,
    pub gdn_param_ptrs: u64,
    pub desc: u64,
    pub gdn_qkv: u32,
    pub gdn_k_heads: u32,
    pub gdn_v_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbPleCommitConv {
    pub conv_backup: u64,
    pub ple_gvn_save: u64,
    pub desc: u64,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbDfInitBlock {
    pub x_out: u64,
    pub anchors_bf16: u64,
    pub mask_bf16: u64,
    pub desc: u64,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbDfQkRopeRing {
    pub q_out: u64,
    pub q_in: u64,
    pub k_in: u64,
    pub v_in: u64,
    pub q_norm_w: u64,
    pub k_norm_w: u64,
    pub desc: u64,
    pub ring_layer_off: u64,
    pub has_q: u32,
    pub commit_only: u32,
    pub df_q_heads: u32,
    pub df_kv_heads: u32,
    pub rope_inv_step: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbDfWindowGqa {
    pub attn_out: u64,
    pub partial_buf: u64,
    pub q: u64,
    pub desc: u64,
    pub ring_layer_off: u64,
    pub df_q_heads: u32,
    pub df_kv_heads: u32,
    pub is_causal: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbDfSelectPath {
    pub draft_ids: u64,
    pub desc: u64,
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub sel_g: u64,
    pub pred_cb: u64,
    pub succ_cb: u64,
}

// --- High-Throughput Tensor Core Prefill Kernels (B <= 2048, kernels 79..86) ---

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PTcI8Gemm {
    pub out: u64,
    pub res_hc: u64,
    pub inject: u64,
    pub w: u64,
    pub x: u64,
    pub x_sc: u64,
    pub batch_ptr: u64,
    pub m: u32,
    pub k: u32,
    pub sc_block: u32,
    pub act_mode: u32,
    pub hc_combine: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PTcBf16Gemm {
    pub out: u64,
    pub w: u64,
    pub x: u64,
    pub batch_ptr: u64,
    pub m: u32,
    pub k: u32,
    pub act_mode: u32,
    pub scale: f32,
    pub x_scale_vec: u64,
}
const _: () = assert!(size_of::<PTcBf16Gemm>() <= 128);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PTcBf16SplitKReduce {
    pub out: u64,
    pub partials: u64,
    pub batch_ptr: u64,
    pub m: u32,
    pub split_k: u32,
    pub act_mode: u32,
    pub scale: f32,
    pub dst_bf16: u32,
}
const _: () = assert!(size_of::<PTcBf16SplitKReduce>() <= 128);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPHcMixQuant {
    pub cur: u64,
    pub cur_i8: u64,
    pub cur_sc: u64,
    pub moe_x_h16: u64,
    pub gate: u64,
    pub x_norm: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPMoeGroupCsr {
    pub exp_offsets: u64,
    pub active_ids: u64,
    pub active_cnt: u64,
    pub exp_pairs: u64,
    pub top_ids: u64,
    pub batch_ptr: u64,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPMoeNvfp4GateUp {
    pub act_out_h16: u64,
    pub gate_base: u64,
    pub up_base: u64,
    pub x_h16: u64,
    pub exp_offsets: u64,
    pub active_ids: u64,
    pub active_cnt: u64,
    pub exp_pairs: u64,
    pub hidden_size: u32,
    pub moe_inter: u32,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPMoeNvfp4DownAcc {
    pub moe_acc: u64,
    pub down_base: u64,
    pub act_in_h16: u64,
    pub top_weights: u64,
    pub exp_offsets: u64,
    pub active_ids: u64,
    pub active_cnt: u64,
    pub exp_pairs: u64,
    pub hidden_size: u32,
    pub moe_inter: u32,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPMoeAddHc {
    pub res_hc: u64,
    pub moe_acc: u64,
    pub sh_out: u64,
    pub sh_scalar: u64,
    pub inject: u64,
    pub batch_ptr: u64,
    pub hidden_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPQsaGqaPrefill {
    pub attn_out_i8: u64,
    pub attn_out_sc: u64,
    pub q: u64,
    pub gate: u64,
    pub kv_pool: u64,
    pub block_table: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub max_blocks: u32,
    pub q_heads: u32,
    pub q_per_kv: u32,
    pub qsa_idx: u32,
    pub desc: u64,
    pub kv_token_bytes: u32,
    pub gate_interleaved: u32,
    pub partial_buf: u64,
    pub partial_slots: u32,
    pub max_splits_cap: u32,
}
const _: () = assert!(size_of::<PPQsaGqaPrefill>() <= 128);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPQsaGqaPrefillReduce {
    pub attn_out_i8: u64,
    pub attn_out_sc: u64,
    pub partial_buf: u64,
    pub gate: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub q_heads: u32,
    pub q_per_kv: u32,
    pub partial_slots: u32,
    pub max_splits_cap: u32,
    pub gate_interleaved: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<PPQsaGqaPrefillReduce>() <= 128);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPGdnChunk64Prep {
    pub w_out: u64,
    pub u_out: u64,
    pub g_cum: u64,
    pub qkv: u64,
    pub a_in: u64,
    pub b_in: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub batch_ptr: u64,
    pub gdn_qkv: u32,
    pub gdn_k_heads: u32,
    pub gdn_v_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPGdnChunk64Recur {
    pub state_s: u64,
    pub u_vnew: u64,
    pub o_inter: u64,
    pub w_in: u64,
    pub qkv: u64,
    pub g_cum: u64,
    pub batch_ptr: u64,
    pub gdn_qkv: u32,
    pub gdn_k_heads: u32,
    pub gdn_v_heads: u32,
    pub gdn_idx: u32,
    pub desc: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPGdnChunk64Out {
    pub out_i8: u64,
    pub out_sc: u64,
    pub out_fp4: u64,
    pub qkv: u64,
    pub z: u64,
    pub v_new: u64,
    pub o_inter: u64,
    pub g_cum: u64,
    pub norm_w: u64,
    pub batch_ptr: u64,
    pub gdn_qkv: u32,
    pub gdn_k_heads: u32,
    pub gdn_v_heads: u32,
}

// --- Stage 1 (v0.6.0): DFlash2 Turbo parameter structs ---

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBI8Gemm1WMapped {
    pub out: u64,
    pub w: u64,
    pub row_ids: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub m_mapped: u32,
    pub m_full: u32,
    pub k: u32,
    pub scale: f32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfTop16Stage1Mapped {
    pub part_vals: u64,
    pub part_ids: u64,
    pub logits: u64,
    pub row_ids: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfPairScores {
    pub pair_dots: u64,
    pub anchor_id_ptr: u64,
    pub cand_ids: u64,
    pub sel_g: u64,
    pub pred_cb: u64,
    pub succ_cb: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfSelectWalk {
    pub draft_ids: u64,
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub pair_dots: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQuantI8ToNvfp4 {
    pub dst: u64,
    pub src: u64,
    pub m: u32,
    pub k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBNvfp4Gemm1W {
    pub out: u64,
    pub w: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub m: u32,
    pub k: u32,
    pub scale: f32,
    pub _pad: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBNvfp4Swiglu1W {
    pub out: u64,
    pub w_gate: u64,
    pub w_up: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub m: u32,
    pub k: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfCheckAccept {
    pub accept_len_out: u64,
    pub df_batch_out: u64,
    pub out_argmax: u64,
    pub draft_ids: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbDfCheckAccept {
    pub desc: u64,
    pub out_argmax: u64,
    pub draft_ids: u64,
}

// --- Ring-0 Qwen4-VL Vision Encoder (`Qwen3VLVisionModel`, 27L / 1152H / 16 heads) ---

pub mod vis {
    pub const DEPTH: usize = 27;
    pub const HIDDEN: usize = 1152;
    pub const INTER: usize = 4304;
    pub const HEADS: usize = 16;
    pub const PATCH_DIM: usize = 1536; // 3 * 2 * 16 * 16
    pub const POS_SIDE: usize = 48;
    pub const POS_COUNT: usize = POS_SIDE * POS_SIDE; // 2304
    pub const MERGER_DIM: usize = HIDDEN * 4; // 4608
    pub const MAX_OUT_HIDDEN: usize = 4096; // supports 2048 (Qwen4-35B) and 2560 (Qwen3.8-Flash-Next)
    pub const MAX_PATCHES: u32 = 4096; // up to 1024x1024 -> 1024 merged vision tokens
    pub const MAX_MERGED: u32 = MAX_PATCHES / 4; // 1024

    const fn a256(x: u64) -> u64 {
        (x + 255) & !255
    }

    // Deterministic 256-byte-aligned BF16 vision weight blob layout in GDDR7 VRAM.
    pub const W_PATCH_W: u64 = 0;
    pub const W_PATCH_B: u64 = a256(W_PATCH_W + (HIDDEN * PATCH_DIM * 2) as u64);
    pub const W_POS_EMBED: u64 = a256(W_PATCH_B + (HIDDEN * 2) as u64);
    pub const W_BLOCKS_BASE: u64 = a256(W_POS_EMBED + (POS_COUNT * HIDDEN * 2) as u64);

    // Per-block relative offsets (27 identical blocks).
    pub const BLK_NORM1_W: u64 = 0;
    pub const BLK_NORM1_B: u64 = a256(BLK_NORM1_W + (HIDDEN * 2) as u64);
    pub const BLK_QKV_W: u64 = a256(BLK_NORM1_B + (HIDDEN * 2) as u64);
    pub const BLK_QKV_B: u64 = a256(BLK_QKV_W + (HIDDEN * 3 * HIDDEN * 2) as u64);
    pub const BLK_PROJ_W: u64 = a256(BLK_QKV_B + (HIDDEN * 3 * 2) as u64);
    pub const BLK_PROJ_B: u64 = a256(BLK_PROJ_W + (HIDDEN * HIDDEN * 2) as u64);
    pub const BLK_NORM2_W: u64 = a256(BLK_PROJ_B + (HIDDEN * 2) as u64);
    pub const BLK_NORM2_B: u64 = a256(BLK_NORM2_W + (HIDDEN * 2) as u64);
    pub const BLK_FC1_W: u64 = a256(BLK_NORM2_B + (HIDDEN * 2) as u64);
    pub const BLK_FC1_B: u64 = a256(BLK_FC1_W + (INTER * HIDDEN * 2) as u64);
    pub const BLK_FC2_W: u64 = a256(BLK_FC1_B + (INTER * 2) as u64);
    pub const BLK_FC2_B: u64 = a256(BLK_FC2_W + (HIDDEN * INTER * 2) as u64);
    pub const BLK_STRIDE: u64 = a256(BLK_FC2_B + (HIDDEN * 2) as u64);

    pub const W_MERGER_NORM_W: u64 = W_BLOCKS_BASE + (DEPTH as u64) * BLK_STRIDE;
    pub const W_MERGER_NORM_B: u64 = a256(W_MERGER_NORM_W + (HIDDEN * 2) as u64);
    pub const W_MERGER_FC1_W: u64 = a256(W_MERGER_NORM_B + (HIDDEN * 2) as u64);
    pub const W_MERGER_FC1_B: u64 = a256(W_MERGER_FC1_W + (MERGER_DIM * MERGER_DIM * 2) as u64);
    pub const W_MERGER_FC2_W: u64 = a256(W_MERGER_FC1_B + (MERGER_DIM * 2) as u64);

    pub const fn w_merger_fc2_b(out_hidden: usize) -> u64 {
        a256(W_MERGER_FC2_W + (out_hidden * MERGER_DIM * 2) as u64)
    }

    pub const fn weights_total_bytes(out_hidden: usize) -> u64 {
        a256(w_merger_fc2_b(out_hidden) + (out_hidden * 2) as u64)
    }

    // Dedicated 146 MiB ViT activation scratch arena in GDDR7 VRAM (for N <= 4096 patches, out_hidden <= 4096).
    pub const SCALARS: u64 = 0x0000_0000;       // [n_patches, n_merged, grid_h, grid_w] u32
    pub const SCALAR_N_PATCHES: u64 = SCALARS;
    pub const SCALAR_N_MERGED: u64 = SCALARS + 4;
    pub const ROPE_COS: u64 = 0x0000_1000;      // 1 MiB  [4096, 36] F32
    pub const ROPE_SIN: u64 = 0x0010_1000;      // 1 MiB  [4096, 36] F32
    pub const PATCHES_BF16: u64 = 0x0020_1000;  // 12 MiB [4096, 1536] BF16
    pub const X: u64 = 0x00E0_1000;             // 18 MiB [4096, 1152] F32
    pub const NORM: u64 = 0x0200_1000;          // 18 MiB [4096, 1152] F32
    pub const ATTN_OUT: u64 = 0x0320_1000;      // 18 MiB [4096, 1152] F32 (also final [1024, out_hidden] F32)
    pub const BIG: u64 = 0x0440_1000;           // 68 MiB [4096, 4304] F32 (patches_f32 / qkv / mlp / merger_mid)
    pub const OUT_BF16: u64 = 0x0880_1000;      // ~10 MiB [1024, out_hidden <= 4096] BF16
    pub const SCRATCH_TOTAL_BYTES: u64 = 0x0920_0000; // 146 MiB
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PVitBf16ToF32 {
    pub out: u64,
    pub in_bf16: u64,
    pub n_patches_ptr: u64,
    pub dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PVitPosAdd {
    pub x: u64,
    pub rope_cos: u64,
    pub rope_sin: u64,
    pub pos_embed: u64,
    pub scalars_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PVitLayerNorm {
    pub out: u64,
    pub x: u64,
    pub w: u64,
    pub b: u64,
    pub n_patches_ptr: u64,
    pub dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PVitTcGemm {
    pub out: u64,
    pub w: u64,
    pub bias: u64,
    pub x: u64,
    pub batch_ptr: u64,
    pub m: u32,
    pub k: u32,
    pub act_mode: u32,
    pub add_res: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PVitFlashAttn {
    pub out: u64,
    pub qkv: u64,
    pub rope_cos: u64,
    pub rope_sin: u64,
    pub n_patches_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PVitF32ToBf16 {
    pub out_bf16: u64,
    pub in_f32: u64,
    pub n_rows_ptr: u64,
    pub dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GdnSnapDesc {
    pub fp32_va: u64,
    pub fp8_va: u64,
    pub scale_va: u64,
    pub n_rows: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnSSnapFp8 {
    pub desc: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPfNvfp4Gemm {
    pub out: u64,
    pub res_hc: u64,
    pub inject: u64,
    pub w: u64,
    pub x_fp4: u64,
    pub batch_ptr: u64,
    pub m: u32,
    pub k: u32,
    pub hc_combine: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQsaHiDraftScore {
    pub partial_buf: u64,
    pub q: u64,
    pub kv_pool: u64,
    pub block_table: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub verify_mode_ptr: u64,
    pub desc: u64,
    pub qsa_idx: u32,
    pub max_blocks: u32,
    pub q_heads: u32,
    pub q_per_kv: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PHiDraftTopk24 {
    pub sel_out: u64,
    pub partial_buf: u64,
    pub pos_ptr: u64,
    pub verify_mode_ptr: u64,
    pub desc: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct HiDraftXferEntry {
    pub orig_page: u32,
    pub dst_vpage: u32,
    pub ring_page: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HiDraftXferDesc {
    pub df_k_ring_va: u64,
    pub df_v_ring_va: u64,
    pub stage_va: u64,
    pub df_ring_layer_stride: u32,
    pub df_kv_heads: u32,
    pub num_pages: u32,
    pub mode: u32,
    pub rope_inv_step: f32,
    pub _pad: u32,
    pub entries: [HiDraftXferEntry; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfHiDraftXfer {
    pub desc: u64,
}
