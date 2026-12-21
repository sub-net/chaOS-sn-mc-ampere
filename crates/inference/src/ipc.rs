//! Model-agnostic host<->guest IPC constants and engine identification.

pub const PREFILL_MAX_BATCH: usize = 32;
pub const MAX_BATCH_SLOTS: usize = 8;

/// `MsgType::TokenStep` mode flags (carried in `payload[4..8]`).
pub const STEP_MODE_PREFILL: u32 = 0;
pub const STEP_MODE_SAMPLE: u32 = 1;
pub const STEP_MODE_DF_MASK_INIT: u32 = 2;
pub const STEP_MODE_DF_DRAFT: u32 = 3;
pub const STEP_MODE_DF_VERIFY: u32 = 4;
pub const STEP_MODE_CACHE_SAVE: u32 = 5;
pub const STEP_MODE_CACHE_RESTORE: u32 = 6;
pub const STEP_MODE_CACHE_INFO: u32 = 7;
pub const STEP_MODE_SLOT_RESET: u32 = 8;
pub const STEP_MODE_SLOT_CACHE_RESTORE: u32 = 9;
pub const STEP_MODE_MB_STEP: u32 = 10;
pub const STEP_MODE_MB_DF_DRAFT: u32 = 11;
pub const STEP_MODE_MB_DF_VERIFY: u32 = 12;
pub const STEP_MODE_SLOT_PREFILL: u32 = 13;
pub const STEP_MODE_PF_STAGE: u32 = 14;
pub const STEP_MODE_PF_EXEC: u32 = 15;
pub const STEP_MODE_SET_MROPE: u32 = 16;
pub const STEP_MODE_VIS_UPLOAD: u32 = 17;
pub const STEP_MODE_VIS_STAGE: u32 = 18;
pub const STEP_MODE_VIS_EXEC: u32 = 19;
pub const STEP_MODE_CACHE_EXPORT_META: u32 = 20;
pub const STEP_MODE_CACHE_EXPORT_CHUNK: u32 = 21;
pub const STEP_MODE_CACHE_IMPORT_BEGIN: u32 = 22;
pub const STEP_MODE_CACHE_IMPORT_CHUNK: u32 = 23;
pub const STEP_MODE_CACHE_EVICT: u32 = 24;
pub const STEP_MODE_SET_CLK_OFFSETS: u32 = 25;
pub const STEP_MODE_HIDRAFT_EXPORT: u32 = 26;
pub const STEP_MODE_HIDRAFT_INSTALL: u32 = 27;
pub const STEP_MODE_EMBED_UPLOAD: u32 = 28;
pub const STEP_MODE_NC_SPEC4: u32 = 29;
pub const STEP_MODE_NC_MB_SPEC4: u32 = 30;
pub const STEP_MODE_GL_DF16: u32 = 31;
pub const STEP_MODE_GL_MB_DF16: u32 = 32;
pub const STEP_MODE_NC_DF16: u32 = 33;
pub const STEP_MODE_SET_POWER_LIMIT: u32 = 34;

/// Engine architecture booted inside the Ring-0 unikernel.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineKind {
    Qwen4 = 1,
    NemoChonk = 2,
    Glimmer = 3,
}

impl EngineKind {
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Qwen4),
            2 => Some(Self::NemoChonk),
            3 => Some(Self::Glimmer),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4",
            Self::NemoChonk => "nemochonk",
            Self::Glimmer => "glimmer",
        }
    }

    #[inline]
    pub const fn kernel_tar_name(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4_kernels.bin",
            Self::NemoChonk => "nemochonk_kernels.bin",
            Self::Glimmer => "glimmer_kernels.bin",
        }
    }
}
