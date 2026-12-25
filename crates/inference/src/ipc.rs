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
pub const STEP_MODE_GL_HYBRID_PF_DEC: u32 = 35;

/// Per-request sampling parameters carried over host<->guest IPC on session/slot reset & restore.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }
}

impl SamplingParams {
    /// Serialized tail byte size (`top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`).
    pub const EXTRA_BYTES: usize = 20;

    #[inline]
    pub fn has_penalty(self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }

    #[inline]
    pub fn write_extra(self, out: &mut [u8; Self::EXTRA_BYTES]) {
        out[0..4].copy_from_slice(&self.top_p.to_le_bytes());
        out[4..8].copy_from_slice(&self.top_k.to_le_bytes());
        out[8..12].copy_from_slice(&self.min_p.to_le_bytes());
        out[12..16].copy_from_slice(&self.presence_penalty.to_le_bytes());
        out[16..20].copy_from_slice(&self.frequency_penalty.to_le_bytes());
    }

    /// Decode `(temperature, extra_20_bytes)` with safe defaults when `extra` is absent.
    #[inline]
    pub fn decode(temperature: f32, extra: &[u8]) -> Self {
        let temperature = if temperature.is_finite() && temperature >= 0.0 {
            temperature
        } else {
            0.0
        };
        if extra.len() >= Self::EXTRA_BYTES {
            let top_p = f32::from_le_bytes(extra[0..4].try_into().unwrap());
            let top_k = u32::from_le_bytes(extra[4..8].try_into().unwrap());
            let min_p = f32::from_le_bytes(extra[8..12].try_into().unwrap());
            let presence_penalty = f32::from_le_bytes(extra[12..16].try_into().unwrap());
            let frequency_penalty = f32::from_le_bytes(extra[16..20].try_into().unwrap());
            Self {
                temperature,
                top_p: if top_p.is_finite() && top_p > 0.0 && top_p <= 1.0 {
                    top_p
                } else {
                    1.0
                },
                top_k,
                min_p: if min_p.is_finite() && (0.0..=1.0).contains(&min_p) {
                    min_p
                } else {
                    0.0
                },
                presence_penalty: if presence_penalty.is_finite() {
                    presence_penalty.clamp(-2.0, 2.0)
                } else {
                    0.0
                },
                frequency_penalty: if frequency_penalty.is_finite() {
                    frequency_penalty.clamp(-2.0, 2.0)
                } else {
                    0.0
                },
            }
        } else {
            Self {
                temperature,
                ..Self::default()
            }
        }
    }
}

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
