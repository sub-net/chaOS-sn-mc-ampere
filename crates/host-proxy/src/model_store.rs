//! Zero-pin `mmap` loader for `qwen4-35b-a3b-nvfp4.chaosbin` and Ring-0 `ivshmem`
//! bulk streaming + per-token PLE/embedding synthesis.

use std::fs::File;
use std::mem::size_of;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use chaos_ipc::{BULK_CHUNK_MAX, BULK_OFFSET, Message, MsgType, ShmLayout};
use inference::glimmer::{GlimmerHeader, MODEL_MAGIC as GLIMMER_MODEL_MAGIC};
use inference::ipc::{
    EngineKind, MAX_BATCH_SLOTS, PREFILL_MAX_BATCH, STEP_MODE_CACHE_EVICT,
    STEP_MODE_CACHE_EXPORT_CHUNK, STEP_MODE_CACHE_EXPORT_META, STEP_MODE_CACHE_IMPORT_BEGIN,
    STEP_MODE_CACHE_IMPORT_CHUNK, STEP_MODE_CACHE_INFO, STEP_MODE_CACHE_RESTORE,
    STEP_MODE_CACHE_SAVE, STEP_MODE_DF_DRAFT, STEP_MODE_DF_MASK_INIT, STEP_MODE_DF_VERIFY,
    STEP_MODE_EMBED_UPLOAD, STEP_MODE_GL_DF16, STEP_MODE_HIDRAFT_EXPORT,
    STEP_MODE_HIDRAFT_INSTALL, STEP_MODE_MB_DF_DRAFT, STEP_MODE_NC_SPEC4,
    STEP_MODE_MB_DF_VERIFY, STEP_MODE_MB_STEP, STEP_MODE_PF_EXEC, STEP_MODE_PF_STAGE,
    STEP_MODE_PREFILL, STEP_MODE_SAMPLE, STEP_MODE_SET_CLK_OFFSETS, STEP_MODE_SET_MROPE,
    STEP_MODE_SET_POWER_LIMIT, STEP_MODE_SLOT_CACHE_RESTORE, STEP_MODE_SLOT_PREFILL,
    STEP_MODE_SLOT_RESET, STEP_MODE_VIS_EXEC,
    STEP_MODE_VIS_STAGE, STEP_MODE_VIS_UPLOAD, SamplingParams,
};
use inference::nemochonk::{MODEL_MAGIC as NEMOCHONK_MODEL_MAGIC, NemoChonkHeader};
use inference::qwen4::format::{
    DF2_NUM_LAYERS, DF2_RING_CAP, DF2_WINDOW, ModelHeader, build_ple_lut, ple_lookup_bf16_bytes,
};
use crate::vision::{PreprocessedImage, VisionBackend};

/// Decoded reply from `STEP_MODE_SET_CLK_OFFSETS` (VBIOS bounds + applied offsets + optional GPCCLK ceiling).
#[derive(Debug, Clone, Copy, Default)]
pub struct ClockApplyResp {
    pub status: u32,
    pub mask: u32,
    pub gpc_applied_khz: i32,
    pub mclk_applied_khz: i32,
    pub gpc_min_khz: i32,
    pub gpc_max_khz: i32,
    pub mclk_min_khz: i32,
    pub mclk_max_khz: i32,
    pub gpc_max_applied_khz: u32,
    pub gpc_max_status: u32,
}

/// Advance rolling 2-token PLE n-gram context `(prev2, prev1)` across one token.
#[inline]
pub fn advance_ple(prev1: u32, cur: u32, eos_id: u32) -> (u32, u32) {
    if cur == eos_id {
        (eos_id, eos_id)
    } else {
        (prev1, cur)
    }
}

/// Build `(prev2, prev1, cur)` PLE triples for a slice of tokens, advancing `(prev2, prev1)`.
fn collect_ple_triples(
    tokens: &[u32],
    eos_id: u32,
    prev2: &mut u32,
    prev1: &mut u32,
) -> Vec<(u32, u32, u32)> {
    let mut triples = Vec::with_capacity(tokens.len());
    for &cur in tokens {
        triples.push((*prev2, *prev1, cur));
        (*prev2, *prev1) = advance_ple(*prev1, cur, eos_id);
    }
    triples
}

/// Fixed-capacity stack encoder for little-endian Ring-0 IPC command payloads (`<= 64 B`).
struct PayloadWriter {
    buf: [u8; 64],
    len: usize,
}

impl PayloadWriter {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [0u8; 64],
            len: 0,
        }
    }

    #[inline]
    fn push_bytes(&mut self, src: &[u8]) {
        let end = self.len + src.len();
        self.buf[self.len..end].copy_from_slice(src);
        self.len = end;
    }

    #[inline]
    fn u32(&mut self, v: u32) -> &mut Self {
        self.push_bytes(&v.to_le_bytes());
        self
    }

    #[inline]
    fn i32(&mut self, v: i32) -> &mut Self {
        self.push_bytes(&v.to_le_bytes());
        self
    }

    #[inline]
    fn u64(&mut self, v: u64) -> &mut Self {
        self.push_bytes(&v.to_le_bytes());
        self
    }

    #[inline]
    fn f32(&mut self, v: f32) -> &mut Self {
        self.push_bytes(&v.to_le_bytes());
        self
    }

    #[inline]
    fn sampling_extra(&mut self, s: SamplingParams) -> &mut Self {
        let mut extra = [0u8; SamplingParams::EXTRA_BYTES];
        s.write_extra(&mut extra);
        self.push_bytes(&extra);
        self
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

/// Little-endian reader over Ring-0 IPC reply payloads and output bulk slices.
#[derive(Clone, Copy)]
struct ReplySlice<'a>(&'a [u8]);

impl<'a> ReplySlice<'a> {
    #[inline]
    fn len(self) -> usize {
        self.0.len()
    }

    #[inline]
    fn u32_at(self, off: usize) -> u32 {
        u32::from_le_bytes(self.0[off..off + 4].try_into().unwrap())
    }

    #[inline]
    fn u64_at(self, off: usize) -> u64 {
        u64::from_le_bytes(self.0[off..off + 8].try_into().unwrap())
    }

    #[inline]
    fn u32_or(self, off: usize, default: u32) -> u32 {
        if self.0.len() >= off + 4 {
            self.u32_at(off)
        } else {
            default
        }
    }

    #[inline]
    fn u64_or(self, off: usize, default: u64) -> u64 {
        if self.0.len() >= off + 8 {
            self.u64_at(off)
        } else {
            default
        }
    }
}

#[derive(Debug, Clone)]
pub struct VisionSpan {
    pub start_idx: usize,
    pub num_tokens: usize,
    pub embeds_bf16: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct VisionPayload {
    pub spans: Vec<VisionSpan>,
    pub pos_thw: Vec<[u32; 3]>,
    pub rope_delta: i32,
}

#[derive(Debug, Clone)]
struct PrefixEntry {
    tokens: Vec<u32>,
    loop_depth: u32,
    prev2: u32,
    prev1: u32,
    last_used: u64,
    hits: u64,
    last_touch: Instant,
    is_system_prefix: bool,
    is_post_decode: bool,
    hidraft_pages: Vec<Arc<[u8]>>,
}

#[derive(Debug, Clone, Copy)]
pub struct PrefillResult {
    pub first_tok: u32,
    pub prefill_gpu_ns: u64,
    pub restore_ns: u64,
    pub cached_tokens: usize,
    pub prev2: u32,
    pub prev1: u32,
}

pub struct MappedModel {
    file: File,
    ptr: *const u8,
    len: usize,
    engine_kind: EngineKind,
    has_ple: bool,
    spec_draft_len: usize,
    header_len: usize,
    hidden_size: usize,
    vram_file_off: u64,
    vram_total_bytes: u64,
    ple_lut: [u16; 256],
    embed_bytes: usize,
    pair_bytes: usize,
    vocab_size: usize,
    embed_off: usize,
}

// SAFETY: `MappedModel` is an immutable read-only `MAP_SHARED` file mapping.
unsafe impl Send for MappedModel {}
unsafe impl Sync for MappedModel {}

impl MappedModel {
    pub fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = f
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len() as usize;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!(
                "mmap {} failed: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        let mut m = Self {
            file: f,
            ptr: ptr as *const u8,
            len,
            engine_kind: EngineKind::Qwen4,
            has_ple: false,
            spec_draft_len: 0,
            header_len: 0,
            hidden_size: 0,
            vram_file_off: 0,
            vram_total_bytes: 0,
            ple_lut: [0u16; 256],
            embed_bytes: 0,
            pair_bytes: 0,
            vocab_size: 0,
            embed_off: 0,
        };
        if len >= 8 && m.as_bytes()[0..8] == GLIMMER_MODEL_MAGIC {
            let (emb_off, emb_len, vram_off, vram_len, hs, eb, vs, has_df2) = match m.gl_header() {
                Some(h) => (
                    h.embed_file_off as usize,
                    h.embed_total_bytes as usize,
                    h.vram_file_off,
                    h.vram_total_bytes,
                    h.hidden_size as usize,
                    h.embed_bytes(),
                    h.vocab_size as usize,
                    h.has_dflash2(),
                ),
                None => {
                    return Err(format!(
                        "{} does not contain a valid CHGL4NV4 GlimmerHeader",
                        path.display()
                    ));
                }
            };
            if emb_off.saturating_add(emb_len) > len
                || (vram_off as usize).saturating_add(vram_len as usize) > len
            {
                return Err(format!(
                    "{} is truncated: file len={} < Region A/B end",
                    path.display(),
                    len
                ));
            }
            m.engine_kind = EngineKind::Glimmer;
            m.has_ple = false;
            m.spec_draft_len = if has_df2 { 15 } else { 0 };
            m.header_len = GlimmerHeader::SIZE;
            m.hidden_size = hs;
            m.vram_file_off = vram_off;
            m.vram_total_bytes = vram_len;
            m.embed_bytes = eb;
            m.pair_bytes = eb;
            m.vocab_size = vs;
            m.embed_off = emb_off;
            if emb_len > 0 {
                unsafe {
                    libc::madvise(
                        m.ptr.add(emb_off) as *mut libc::c_void,
                        emb_len,
                        libc::MADV_WILLNEED,
                    );
                }
            }
            return Ok(m);
        }
        if len >= 8 && m.as_bytes()[0..8] == NEMOCHONK_MODEL_MAGIC {
            let (emb_off, emb_len, vram_off, vram_len, hs, eb, vs, has_mtp) = match m.nc_header() {
                Some(h) => (
                    h.embed_file_off as usize,
                    h.embed_total_bytes as usize,
                    h.vram_file_off,
                    h.vram_total_bytes,
                    h.hidden_size as usize,
                    h.embed_bytes(),
                    h.vocab_size as usize,
                    h.has_mtp(),
                ),
                None => {
                    return Err(format!(
                        "{} does not contain a valid CHNC4MX4 NemoChonkHeader",
                        path.display()
                    ));
                }
            };
            if emb_off.saturating_add(emb_len) > len
                || (vram_off as usize).saturating_add(vram_len as usize) > len
            {
                return Err(format!(
                    "{} is truncated: file len={} < Region A/B end",
                    path.display(),
                    len
                ));
            }
            m.engine_kind = EngineKind::NemoChonk;
            m.has_ple = false;
            m.spec_draft_len = if has_mtp { 3 } else { 0 };
            m.header_len = NemoChonkHeader::SIZE;
            m.hidden_size = hs;
            m.vram_file_off = vram_off;
            m.vram_total_bytes = vram_len;
            m.embed_bytes = eb;
            m.pair_bytes = eb;
            m.vocab_size = vs;
            m.embed_off = emb_off;
            if emb_len > 0 {
                unsafe {
                    libc::madvise(
                        m.ptr.add(emb_off) as *mut libc::c_void,
                        emb_len,
                        libc::MADV_WILLNEED,
                    );
                }
            }
            return Ok(m);
        }
        let (
            ple_scale,
            emb_off,
            emb_len,
            ple_off,
            ple_len,
            eb,
            pb,
            vs,
            has_ple,
            spec_draft_len,
            hidden_size,
            vram_file_off,
            vram_total_bytes,
        ) = match m.header() {
            Some(h) => (
                h.ple_weight_scale,
                h.embed_tokens_file_off as usize,
                (h.vocab_size as usize).saturating_mul(h.embed_bytes()),
                h.ple_table_file_off as usize,
                (h.ple_table_rows as usize).saturating_mul(h.ple_head_dim()),
                h.embed_bytes(),
                h.pair_bytes(),
                h.vocab_size as usize,
                h.ple_table_rows > 0,
                if h.dflash2.present != 0 { 7 } else { 0 },
                h.hidden_size as usize,
                h.vram_file_off,
                h.vram_total_bytes,
            ),
            None => {
                return Err(format!(
                    "{} does not contain a valid CHQ4NVF4 or CHNC4MX4 ModelHeader",
                    path.display()
                ));
            }
        };
        if emb_off.saturating_add(emb_len) > len || ple_off.saturating_add(ple_len) > len {
            return Err(format!(
                "{} is truncated: file len={} < embed/ple table end",
                path.display(),
                len
            ));
        }
        m.has_ple = has_ple;
        m.spec_draft_len = spec_draft_len;
        m.header_len = size_of::<ModelHeader>();
        m.hidden_size = hidden_size;
        m.vram_file_off = vram_file_off;
        m.vram_total_bytes = vram_total_bytes;
        m.ple_lut = build_ple_lut(ple_scale);
        m.embed_bytes = eb;
        m.pair_bytes = pb;
        m.vocab_size = vs;
        m.embed_off = emb_off;
        // Pre-warm embed_tokens asynchronously; PLE readahead runs after Region A page cache is dropped.
        if emb_len > 0 {
            unsafe {
                libc::madvise(
                    m.ptr.add(emb_off) as *mut libc::c_void,
                    emb_len,
                    libc::MADV_WILLNEED,
                );
            }
        }
        // Disable 128 KiB sequential readahead on the 19 GiB random-access PLE n-gram table (32x less NVMe I/O on cold miss).
        if ple_len > 0 {
            unsafe {
                let ple_ptr = m.ptr.add(ple_off) as *mut libc::c_void;
                libc::madvise(ple_ptr, ple_len, libc::MADV_RANDOM);
                libc::madvise(ple_ptr, ple_len, libc::MADV_HUGEPAGE);
            }
        }
        Ok(m)
    }

    #[inline]
    pub fn read_region_a_chunk(&self, file_off: u64, dst: &mut [u8]) -> Result<(), String> {
        self.file
            .read_exact_at(dst, file_off)
            .map_err(|e| format!("pread Region A @ {file_off}: {e}"))
    }

    #[inline]
    pub fn advise_region_a_sequential(&self, file_off: u64, len: u64) {
        unsafe {
            libc::posix_fadvise(
                self.file.as_raw_fd(),
                file_off as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_SEQUENTIAL,
            );
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn header(&self) -> Option<&ModelHeader> {
        ModelHeader::from_bytes(self.as_bytes())
    }

    #[inline]
    pub fn nc_header(&self) -> Option<&NemoChonkHeader> {
        NemoChonkHeader::from_bytes(self.as_bytes())
    }

    #[inline]
    pub fn gl_header(&self) -> Option<&GlimmerHeader> {
        GlimmerHeader::from_bytes(self.as_bytes())
    }

    #[inline]
    pub const fn header_len(&self) -> usize {
        self.header_len
    }

    #[inline]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    #[inline]
    pub const fn vram_file_off(&self) -> u64 {
        self.vram_file_off
    }

    #[inline]
    pub const fn embed_bytes(&self) -> usize {
        self.embed_bytes
    }

    #[inline]
    pub const fn pair_bytes(&self) -> usize {
        self.pair_bytes
    }

    #[inline]
    pub const fn vram_total_bytes(&self) -> u64 {
        self.vram_total_bytes
    }

    /// Evict Region A (GDDR7 backbone) from the Linux page cache via `posix_fadvise`
    /// (not `madvise(MADV_DONTNEED)`, which only zaps PTEs on `MAP_SHARED`), then warm
    /// `embed_tokens` + `ple_table` if sufficient host RAM is available.
    pub fn release_backbone_page_cache(&self) {
        let off = self.vram_file_off;
        let len = self.vram_total_bytes;
        if (off as usize).saturating_add(len as usize) <= self.len {
            unsafe {
                libc::posix_fadvise(
                    self.file.as_raw_fd(),
                    off as libc::off_t,
                    len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        let emb_off = self.embed_off;
        let emb_len = self.vocab_size.saturating_mul(self.embed_bytes);
        if emb_len > 0 && emb_off.saturating_add(emb_len) <= self.len {
            unsafe {
                libc::madvise(
                    self.ptr.add(emb_off) as *mut libc::c_void,
                    emb_len,
                    libc::MADV_WILLNEED,
                );
            }
        }
        if let Some(hdr) = self.header() {
            let ple_off = hdr.ple_table_file_off as usize;
            let ple_len = (hdr.ple_table_rows as usize).saturating_mul(hdr.ple_head_dim());
            if ple_len > 0
                && ple_off.saturating_add(ple_len) <= self.len
                && let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo")
                && let Some(avail_kb) = meminfo
                    .lines()
                    .find(|l| l.starts_with("MemAvailable:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|s| s.parse::<usize>().ok())
            {
                let avail_bytes = avail_kb.saturating_mul(1024);
                let warm_total = emb_len.saturating_add(ple_len);
                if avail_bytes > warm_total.saturating_add(8 * 1024 * 1024 * 1024)
                    && let Ok(file) = self.file.try_clone()
                {
                    let emb_range = (emb_off as u64, emb_len as u64);
                    let ple_range = (ple_off as u64, ple_len as u64);
                    let _ = std::thread::Builder::new()
                        .name("ple-cache-warm".into())
                        .spawn(move || {
                            let t0 = Instant::now();
                            let mut buf = vec![0u8; 4 * 1024 * 1024];
                            let mut read_bytes = 0u64;
                            for (off0, len0) in [emb_range, ple_range] {
                                if len0 == 0 {
                                    continue;
                                }
                                let mut pos = off0;
                                let end = off0.saturating_add(len0);
                                while pos < end {
                                    let chunk = ((end - pos) as usize).min(buf.len());
                                    if file.read_exact_at(&mut buf[..chunk], pos).is_err() {
                                        break;
                                    }
                                    pos += chunk as u64;
                                    read_bytes += chunk as u64;
                                }
                            }
                            eprintln!(
                                "[cache] warmed embed+PLE ({:.2} GiB) into page cache in {:.2}s",
                                (read_bytes as f64) / 1_073_741_824.0,
                                t0.elapsed().as_secs_f64(),
                            );
                        });
                }
            }
        }
    }

    #[inline]
    pub const fn engine_kind(&self) -> EngineKind {
        self.engine_kind
    }

    #[inline]
    pub const fn has_ple(&self) -> bool {
        self.has_ple
    }

    #[inline]
    pub const fn spec_draft_len(&self) -> usize {
        self.spec_draft_len
    }

    #[inline]
    pub fn has_dflash2(&self) -> bool {
        self.header().is_some_and(|h| h.dflash2.present != 0)
    }

    #[inline]
    pub fn nc_has_dflash2(&self) -> bool {
        self.nc_header().is_some_and(|h| h.has_dflash2())
    }

    #[inline]
    pub fn hidraft_page_bytes(&self) -> usize {
        let kv = self
            .header()
            .map(|h| {
                if h.dflash2.num_kv_heads != 0 {
                    h.dflash2.num_kv_heads as usize
                } else {
                    2
                }
            })
            .unwrap_or(2);
        DF2_NUM_LAYERS * 2 * 64 * kv * 128
    }

    #[inline]
    pub fn has_loop_adapter(&self) -> bool {
        self.header().is_some_and(|h| h.loop_adapter.present != 0)
    }

    /// Raw BF16 token embedding table slice (`vocab_size * hidden_size * 2` bytes).
    #[inline]
    pub fn embed_table_bytes(&self) -> &[u8] {
        let len = self.vocab_size.saturating_mul(self.embed_bytes);
        let end = self.embed_off.saturating_add(len);
        let bytes = self.as_bytes();
        if len > 0 && end <= bytes.len() {
            &bytes[self.embed_off..end]
        } else {
            &[]
        }
    }

    /// Copy one raw BF16 embedding row (`hidden_size * 2` bytes) for `tok_id`.
    #[inline]
    pub fn fill_embed_only(&self, tok_id: u32, out_embed: &mut [u8]) {
        let bytes = self.as_bytes();
        let tok = (tok_id as usize).min(self.vocab_size - 1);
        let emb_off = self.embed_off + tok * self.embed_bytes;
        out_embed[0..self.embed_bytes].copy_from_slice(&bytes[emb_off..emb_off + self.embed_bytes]);
    }

    /// Build the `(embed_bf16, optional ple_bf16)` input row for one token.
    #[inline]
    pub fn fill_token_pair(&self, prev2: u32, prev1: u32, cur_tok: u32, out_pair: &mut [u8]) {
        let bytes = self.as_bytes();
        let eb = self.embed_bytes;
        let pb = self.pair_bytes;
        let tok = (cur_tok as usize).min(self.vocab_size - 1);
        let emb_off = self.embed_off + tok * eb;
        out_pair[0..eb].copy_from_slice(&bytes[emb_off..emb_off + eb]);

        if self.has_ple
            && pb > eb
            && let Some(hdr) = self.header()
        {
            ple_lookup_bf16_bytes(
                hdr,
                bytes,
                &self.ple_lut,
                prev2,
                prev1,
                cur_tok,
                &mut out_pair[eb..pb],
            );
        }
    }

    /// Fill multiple `(embed_bf16, ple_bf16)` pairs. Runs inline for small batches (`<= 16`, e.g.
    /// every speculative decode/verify round) to avoid OS thread-spawn overhead, and fans out
    /// across up to 8 scoped workers for large prefill chunks.
    pub fn fill_token_pairs_par(&self, triples: &[(u32, u32, u32)], out_bulk: &mut [u8]) {
        let pb = self.pair_bytes;
        let n = triples.len();
        if n <= 16 {
            for (k, &(p2, p1, cur)) in triples.iter().enumerate() {
                self.fill_token_pair(p2, p1, cur, &mut out_bulk[k * pb..(k + 1) * pb]);
            }
            return;
        }
        let n_threads = (n / 32).clamp(2, 8);
        let per = n.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut rest = out_bulk;
            for t_slice in triples.chunks(per) {
                let (mine, tail) = rest.split_at_mut(t_slice.len() * pb);
                rest = tail;
                s.spawn(move || {
                    for (k, &(p2, p1, cur)) in t_slice.iter().enumerate() {
                        self.fill_token_pair(p2, p1, cur, &mut mine[k * pb..(k + 1) * pb]);
                    }
                });
            }
        });
    }

    /// Fill `(embed_bf16, ple_bf16)` pairs starting at prompt index `base_idx`, overriding
    /// the embedding half (`0..eb`) with pre-encoded BF16 vision embeddings for any token
    /// falling inside `spans`.
    pub fn fill_token_pairs_par_with_vision(
        &self,
        triples: &[(u32, u32, u32)],
        base_idx: usize,
        spans: &[VisionSpan],
        out_bulk: &mut [u8],
    ) {
        self.fill_token_pairs_par(triples, out_bulk);
        if spans.is_empty() {
            return;
        }
        let eb = self.embed_bytes;
        let pb = self.pair_bytes;
        for (k, _) in triples.iter().enumerate() {
            let tok_idx = base_idx + k;
            for sp in spans {
                if tok_idx >= sp.start_idx && tok_idx < sp.start_idx + sp.num_tokens {
                    let rel = tok_idx - sp.start_idx;
                    let src_off = rel * eb;
                    let dst_off = k * pb;
                    out_bulk[dst_off..dst_off + eb]
                        .copy_from_slice(&sp.embeds_bf16[src_off..src_off + eb]);
                    break;
                }
            }
        }
    }
}

impl Drop for MappedModel {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

/// Minimum prefix token length worth parking in host DDR5 RAM.
const HOST_PREFIX_MIN_TOKENS: usize = 256;
/// Minimum ancestor length eligible for in-place VRAM overwrite (keeps short <2K repeat prompts intact).
const PREFIX_INPLACE_MIN_TOKENS: usize = 2048;
/// Maximum linear token extension for superseding a single-use session ancestor in VRAM or DDR5.
const PREFIX_SUPERSEDE_MAX_DELTA: usize = 8192;
/// Minimum uncached prefill delta over an existing prefix hit before saving an intermediate
/// `prompt_len - 1` checkpoint during prefill (`512` aligns with `POST_DECODE_MIN_EVICT_GAIN_TOKENS`
/// so thinking-stripped multi-turn agents overwrite their in-VRAM ancestor in-place instead of
/// falling back two turns).
const PREFIX_INTERMEDIATE_MIN_DELTA: usize = 512;
/// Maximum chained immutable global-KV slabs per zero-copy segmented Glimmer prefix before
/// compacting into a single fresh slab on the next park.
const MAX_GLOBAL_SLABS: usize = 8;
/// Maximum pre-faulted park buffers kept warm in DDR5:
/// 1 small (<= 32 MiB) + 1 medium/swa_df (32..=128 MiB) + 1 large (> 128 MiB).
const PARK_BUF_POOL_MAX: usize = 3;
/// Small pre-faulted spare park buffer size (covers delta global slabs / short parks without RSS bloat).
const PARK_SMALL_SPARE_BYTES: usize = 24 * 1024 * 1024;
/// Upper capacity threshold classifying a pooled park buffer as a small spare.
const PARK_SMALL_MAX_CAP: usize = 32 * 1024 * 1024;
/// Medium pre-faulted spare park buffer size (covers Glimmer's fixed 98.6 MiB SWA + DF2 head/tail).
const PARK_MEDIUM_SPARE_BYTES: usize = 104 * 1024 * 1024;
/// Upper capacity threshold classifying a pooled park buffer as a medium spare.
const PARK_MEDIUM_MAX_CAP: usize = 128 * 1024 * 1024;

/// One immutable append-only global-KV slice covering token rows `[start_pos .. end_pos)` across
/// all `num_global_layers` packed contiguously (`num_global_layers * layer_bytes`).
#[derive(Clone)]
struct GlobalSlab {
    data: Arc<Vec<u8>>,
    end_pos: usize,
    layer_bytes: usize,
}

/// Backing payload for a parked DDR5 prefix checkpoint (`v0.22.0`: decoupled multi-segment zero-copy).
/// For Glimmer, `Segmented` owns only the rolling `[SWA | DF2]` buffer (~98.6 MiB, recycled
/// immediately when superseded) and shares immutable `[start_pos..end_pos)` global-KV slabs via
/// `Arc<Vec<u8>>` up to `MAX_GLOBAL_SLABS = 8` — zero host flat-copy on park or reload and zero
/// dead SWA+DF2 retention across chained turns.
enum ParkedPrefixData {
    Flat(Arc<Vec<u8>>),
    Segmented {
        /// Packed `[SWA (swa_bytes) | DF2 (df_bytes)]`.
        swa_df: Vec<u8>,
        swa_bytes: usize,
        df_bytes: usize,
        num_global_layers: usize,
        global_row_bytes: usize,
        global_slabs: Vec<GlobalSlab>,
        logical_len: usize,
    },
}

impl ParkedPrefixData {
    #[inline]
    fn flat(buf: Vec<u8>) -> Self {
        Self::Flat(Arc::new(buf))
    }

    #[inline]
    fn logical_len(&self) -> usize {
        match self {
            Self::Flat(v) => v.len(),
            Self::Segmented { logical_len, .. } => *logical_len,
        }
    }

    /// Standalone resident byte footprint of this entry (used to reject single entries > `max_bytes`).
    #[inline]
    fn standalone_resident_bytes(&self) -> usize {
        match self {
            Self::Flat(v) => v.len(),
            Self::Segmented { swa_df, global_slabs, .. } => {
                swa_df.len() + global_slabs.iter().map(|s| s.data.len()).sum::<usize>()
            }
        }
    }

    /// Copy logical byte range `[offset .. offset + dst.len())` directly into `dst` (e.g. an
    /// `ivshmem` import chunk) with zero intermediate allocation.
    fn copy_range_into(&self, offset: usize, dst: &mut [u8]) {
        match self {
            Self::Flat(v) => dst.copy_from_slice(&v[offset..offset + dst.len()]),
            Self::Segmented {
                swa_df,
                swa_bytes,
                df_bytes,
                num_global_layers,
                global_slabs,
                ..
            } => {
                let end = offset + dst.len();
                let mut cursor = 0usize;
                let mut copy_seg = |src: &[u8]| {
                    let slen = src.len();
                    let ov_s = cursor.max(offset);
                    let ov_e = (cursor + slen).min(end);
                    if ov_s < ov_e {
                        let dst_lo = ov_s - offset;
                        let src_lo = ov_s - cursor;
                        let n = ov_e - ov_s;
                        dst[dst_lo..dst_lo + n].copy_from_slice(&src[src_lo..src_lo + n]);
                    }
                    cursor += slen;
                };
                copy_seg(&swa_df[0..*swa_bytes]);
                for g in 0..*num_global_layers {
                    for slab in global_slabs {
                        let lo = g * slab.layer_bytes;
                        copy_seg(&slab.data[lo..lo + slab.layer_bytes]);
                    }
                }
                if *df_bytes > 0 {
                    copy_seg(&swa_df[*swa_bytes..*swa_bytes + *df_bytes]);
                }
            }
        }
    }

    /// Return owned backing buffers to `park_buf_pool` (unwrapping `Arc` when last owner).
    fn recycle_into(self, pool: &mut Vec<Vec<u8>>) {
        match self {
            Self::Flat(arc) => {
                if let Ok(buf) = Arc::try_unwrap(arc) {
                    recycle_park_buf(pool, buf);
                }
            }
            Self::Segmented { swa_df, global_slabs, .. } => {
                recycle_park_buf(pool, swa_df);
                for slab in global_slabs {
                    if let Ok(buf) = Arc::try_unwrap(slab.data) {
                        recycle_park_buf(pool, buf);
                    }
                }
            }
        }
    }
}

/// One serialized GDDR7 prefix-cache checkpoint parked in host DDR5 RAM.
struct ParkedPrefixEntry {
    tokens: Vec<u32>,
    loop_depth: u32,
    prev2: u32,
    prev1: u32,
    use_t1: bool,
    last_used: u64,
    hits: u64,
    is_system_prefix: bool,
    is_post_decode: bool,
    data: ParkedPrefixData,
    hidraft_pages: Vec<Arc<[u8]>>,
}

/// Minimum uncached prefill tail before emitting a `[prefix-miss]` divergence diagnostic.
const PREFIX_MISS_DIAG_MIN_UNCACHED: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefixLcpDiag {
    lcp: usize,
    entry_len: usize,
    in_ddr5: bool,
    is_post_decode: bool,
    tok_in: Option<u32>,
    tok_cache: Option<u32>,
}

/// Per-active-slot HiDraft (`arxiv:2612.14420`) host-DDR5 drafter KV page store & ring tracker.
#[derive(Clone)]
struct HiDraftSlot {
    pages: Vec<Arc<[u8]>>,
    installed_far_start: u32,
    installed_slots: [u32; 24],
}

impl HiDraftSlot {
    fn new() -> Self {
        Self {
            pages: Vec::new(),
            installed_far_start: u32::MAX,
            installed_slots: [u32::MAX; 24],
        }
    }

    fn clear(&mut self) {
        self.pages.clear();
        self.installed_far_start = u32::MAX;
        self.installed_slots = [u32::MAX; 24];
    }

    fn restore_from(&mut self, pages: &[Arc<[u8]>]) {
        self.pages.clear();
        self.pages.extend(pages.iter().cloned());
        self.installed_far_start = u32::MAX;
        self.installed_slots = [u32::MAX; 24];
    }
}

/// Plan `(orig_page, dst_vpage, ring_page)` installs for changed far slots (`<= 24`).
/// Applies 75% set-overlap hysteresis: when `far_start` has not moved and at most 6 of the 24
/// selected pages are absent from the currently installed set (`>= 18/24` hit rate), skips
/// re-shuffling the sorted ring slots (eliminating noisy bottom-tail churn) while refreshing
/// immediately whenever target attention moves to a new context region (`missing >= 7`).
fn plan_hidraft_installs(
    slot: &HiDraftSlot,
    new_pos: usize,
    sel: &[u32; 26],
) -> Option<(u32, [u32; 24], Vec<(u32, u32, u32)>)> {
    if new_pos < DF2_WINDOW as usize {
        return None;
    }
    let count = (sel[0] as usize).min(24);
    if count < 24 {
        return None;
    }
    let local_start = ((new_pos - 512) & !63) as u32;
    let far_start = local_start.checked_sub(24 * 64)?;
    let far_vpage0 = far_start / 64;
    let ring_pages = DF2_RING_CAP / 64;
    let mut target_slots = [u32::MAX; 24];
    for j in 0..24 {
        let orig_page = sel[2 + j];
        if (orig_page as usize) >= slot.pages.len() {
            return None;
        }
        target_slots[j] = orig_page;
    }
    if slot.installed_far_start == far_start {
        let missing = target_slots
            .iter()
            .filter(|&&p| !slot.installed_slots.contains(&p))
            .count();
        if missing <= 6 {
            return Some((far_start, slot.installed_slots, Vec::new()));
        }
    }
    let mut installs = Vec::with_capacity(24);
    for (j, &orig_page) in target_slots.iter().enumerate() {
        if slot.installed_far_start == far_start && slot.installed_slots[j] == orig_page {
            continue;
        }
        let dst_vpage = far_vpage0 + j as u32;
        let ring_page = dst_vpage % ring_pages;
        installs.push((orig_page, dst_vpage, ring_page));
    }
    Some((far_start, target_slots, installs))
}

/// Low-level `ivshmem` bulk-capable IPC client talking to the Ring-0 `chaOS` unikernel.
pub struct ShmClient {
    base_ptr: *mut u8,
    len: usize,
    seq: AtomicU64,
    prefix_slots: Vec<Option<PrefixEntry>>,
    prefix_clock: u64,
    host_prefix_cache: Vec<ParkedPrefixEntry>,
    host_prefix_bytes: usize,
    host_prefix_max_bytes: usize,
    queued_vram_rank: [u16; 32],
    park_buf_pool: Vec<Vec<u8>>,
    park_prefetch_rx: Option<std::sync::mpsc::Receiver<Vec<u8>>>,
    park_high_water_bytes: usize,
    park_idle_secs: u64,
    park_keep_vram: usize,
    host_parks_total: u64,
    host_reloads_total: u64,
    slot_pos: [usize; MAX_BATCH_SLOTS],
    hidraft_slots: [HiDraftSlot; MAX_BATCH_SLOTS],
    hidraft_enabled: bool,
    hidraft_installs_total: u64,
    hidraft_pages_installed_total: u64,
    max_seq_len: u32,
    prefix_max_seq: usize,
    active_slots_cap: usize,
    aux_slot_max_seq: usize,
    pf_cap: usize,
    guest_engine: Option<EngineKind>,
    guest_model_loaded: bool,
}

// SAFETY: Synchronized externally (owned by the GPU scheduler thread in `serve`).
unsafe impl Send for ShmClient {}

/// Read-only snapshot of the best prefix cache match for a waiting request (ORAS admission,
/// `arxiv:2612.31797`). Does not mutate slots or trigger DDR5 reloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixMatchPeek {
    /// Longest strict prefix match across VRAM and host DDR5 caches.
    pub matched_len: usize,
    /// True when the best match is already hot in VRAM (no DDR5 promotion required).
    pub in_vram: bool,
    /// True when the matched VRAM slot is a Tier-2 pinned shared system prefix (not at risk
    /// of VRAM eviction, so it must not hijack ORAS VRAM-resident bypass credits).
    pub is_pinned_system: bool,
}

impl ShmClient {
    pub fn new(base_ptr: *mut u8, len: usize) -> Result<Self, String> {
        if len < BULK_OFFSET + BULK_CHUNK_MAX {
            return Err(format!(
                "ivshmem size {} too small; need at least {} bytes",
                len,
                BULK_OFFSET + BULK_CHUNK_MAX
            ));
        }
        let host_cache_mib: usize = std::env::var("CHAOS_HOST_CACHE_MIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096);
        let park_idle_secs: u64 = std::env::var("CHAOS_PREFIX_PARK_IDLE_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(15);
        let park_keep_vram: usize = std::env::var("CHAOS_PREFIX_PARK_KEEP_VRAM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12);
        let hidraft_enabled = std::env::var("CHAOS_HIDRAFT")
            .map(|v| !matches!(v.as_str(), "0" | "false" | "FALSE" | "off" | "OFF"))
            .unwrap_or(true);
        Ok(Self {
            base_ptr,
            len,
            seq: AtomicU64::new(100),
            prefix_slots: Vec::new(),
            prefix_clock: 0,
            host_prefix_cache: Vec::new(),
            host_prefix_bytes: 0,
            host_prefix_max_bytes: host_cache_mib.saturating_mul(1024 * 1024),
            queued_vram_rank: [0; 32],
            park_buf_pool: Vec::new(),
            park_prefetch_rx: None,
            park_high_water_bytes: 160 * 1024 * 1024,
            park_idle_secs,
            park_keep_vram,
            host_parks_total: 0,
            host_reloads_total: 0,
            slot_pos: [0; MAX_BATCH_SLOTS],
            hidraft_slots: std::array::from_fn(|_| HiDraftSlot::new()),
            hidraft_enabled,
            hidraft_installs_total: 0,
            hidraft_pages_installed_total: 0,
            max_seq_len: 131_072,
            prefix_max_seq: 32_768,
            active_slots_cap: 1,
            aux_slot_max_seq: 32_768,
            pf_cap: 0,
            guest_engine: None,
            guest_model_loaded: false,
        })
    }

    pub fn hidraft_enabled(&self) -> bool {
        self.hidraft_enabled
    }

    pub fn host_cache_enabled(&self) -> bool {
        self.host_prefix_max_bytes > 0
    }

    /// Return `(entries, bytes, parks_total, reloads_total)` for Prometheus metrics.
    pub fn host_cache_stats(&self) -> (u64, u64, u64, u64) {
        (
            self.host_prefix_cache.len() as u64,
            self.host_prefix_bytes as u64,
            self.host_parks_total,
            self.host_reloads_total,
        )
    }

    pub fn max_seq_len(&self) -> u32 {
        self.max_seq_len
    }

    pub fn aux_slot_max_seq(&self) -> usize {
        self.aux_slot_max_seq
    }

    pub fn prefix_slot_count(&self) -> usize {
        self.prefix_slots.len()
    }

    pub fn active_slot_count(&self) -> usize {
        self.active_slots_cap
    }

    /// Result of a live `STEP_MODE_SET_CLK_OFFSETS` probe/apply RPC.
    pub fn set_clock_offsets(
        &self,
        gpc_mhz: i32,
        mem_eff_mhz: i32,
        probe_only: bool,
        gpc_max_wire: u32,
    ) -> Result<ClockApplyResp, String> {
        let mut p = PayloadWriter::new();
        p.u32(gpc_mhz as u32)
            .u32(STEP_MODE_SET_CLK_OFFSETS)
            .i32(mem_eff_mhz)
            .u32(u32::from(probe_only))
            .u32(gpc_max_wire);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 32 {
            return Err(format!("truncated clock offset reply ({} B)", rp.len()));
        }
        Ok(ClockApplyResp {
            status: rp.u32_at(0),
            mask: rp.u32_at(4),
            gpc_applied_khz: rp.u32_at(8) as i32,
            mclk_applied_khz: rp.u32_at(12) as i32,
            gpc_min_khz: rp.u32_at(16) as i32,
            gpc_max_khz: rp.u32_at(20) as i32,
            mclk_min_khz: rp.u32_at(24) as i32,
            mclk_max_khz: rp.u32_at(28) as i32,
            gpc_max_applied_khz: if rp.len() >= 40 { rp.u32_at(32) } else { 0 },
            gpc_max_status: if rp.len() >= 40 { rp.u32_at(36) } else { 0 },
        })
    }

    /// Probe VBIOS VF clock bounds (`0x2080_9029`) and optionally apply opt-in
    /// `CHAOS_GPCCLK_OFFSET_MHZ` / `CHAOS_MCLK_OFFSET_MHZ` (effective MHz, clamped to VBIOS)
    /// and `CHAOS_GPCCLK_MAX_MHZ` (`0x2080_E0AF` live GPCCLK boost ceiling / undervolt cap).
    /// When no env var is set, runs read-only (`probe_only = true`) with zero GPU mutation.
    pub fn apply_env_clock_offsets(&self) {
        let gpc_env = std::env::var("CHAOS_GPCCLK_OFFSET_MHZ").ok();
        let mem_env = std::env::var("CHAOS_MCLK_OFFSET_MHZ").ok();
        let max_env = std::env::var("CHAOS_GPCCLK_MAX_MHZ").ok();
        let probe_only = gpc_env.is_none() && mem_env.is_none();
        let gpc_mhz: i32 = gpc_env.and_then(|v| v.parse().ok()).unwrap_or(0);
        let mem_eff_mhz: i32 = mem_env.and_then(|v| v.parse().ok()).unwrap_or(0);
        let gpc_max_wire: u32 = match max_env.and_then(|v| v.parse::<u32>().ok()) {
            None => 0,           // unset: leave boost ceiling untouched
            Some(0) => u32::MAX, // explicit "0": clear ceiling via 0x2080_E0AF + 0x2080_206F
            Some(v) => v,
        };
        match self.set_clock_offsets(gpc_mhz, mem_eff_mhz, probe_only, gpc_max_wire) {
            Ok(r) => {
                eprintln!(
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
                    r.mask,
                    r.status
                );
                if gpc_max_wire != 0 {
                    let req_mhz = if gpc_max_wire == u32::MAX { 0 } else { gpc_max_wire };
                    eprintln!(
                        "[clk]  gpc_max req={}MHz applied={}kHz status={:#x}",
                        req_mhz, r.gpc_max_applied_khz, r.gpc_max_status
                    );
                }
            }
            Err(e) => {
                eprintln!("[clk]  clock offset probe/set skipped: {e}");
            }
        }
    }

    /// Query (`target_mw == 0`) or set (`150_000..=600_000` mW) the live Ring-0 TGP power limit.
    pub fn set_power_limit_mw(&self, target_mw: u32) -> Result<u32, String> {
        let wire_mw = if target_mw == 0 {
            0
        } else {
            target_mw.clamp(150_000, 600_000)
        };
        let mut p = PayloadWriter::new();
        p.u32(wire_mw).u32(STEP_MODE_SET_POWER_LIMIT);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 4 {
            return Err(format!("truncated power limit reply ({} B)", rp.len()));
        }
        Ok(rp.u32_at(0))
    }

    /// Opt-in live TGP power limit override via `CHAOS_POWER_LIMIT_W` (e.g. `375`).
    /// When unset, leaves the Ring-0 default untouched.
    pub fn apply_env_power_limit(&self) {
        let Ok(raw) = std::env::var("CHAOS_POWER_LIMIT_W") else {
            return;
        };
        let Ok(watts) = raw.trim().parse::<u32>() else {
            eprintln!("[pwr]  ignoring invalid CHAOS_POWER_LIMIT_W={raw:?}");
            return;
        };
        let target_mw = watts.clamp(150, 600).saturating_mul(1000);
        match self.set_power_limit_mw(target_mw) {
            Ok(eff_mw) => {
                eprintln!("[pwr]  req={}W -> effective={}W", watts, eff_mw / 1000);
            }
            Err(e) => {
                eprintln!("[pwr]  set power limit ({watts}W) failed: {e}");
            }
        }
    }

    pub fn query_cache_info(&mut self) -> Result<(usize, u32, u32), String> {
        let mut w = PayloadWriter::new();
        w.u32(0).u32(STEP_MODE_CACHE_INFO);
        let resp = self.rpc(MsgType::TokenStep, w.as_slice(), Duration::from_secs(10))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated CacheInfo reply".into());
        }
        let slots = rp.u32_at(0) as usize;
        let max_seq = rp.u32_at(4);
        let kv_tok_bytes = rp.u32_at(8);
        let prefix_max_seq = rp.u32_or(12, max_seq) as usize;
        let active_slots = rp.u32_or(16, 1) as usize;
        let pf_cap = rp.u32_or(20, 0) as usize;
        let aux_max_seq = rp.u32_or(24, max_seq.min(32_768)) as usize;
        self.guest_engine = EngineKind::from_u32(rp.u32_or(28, 0));
        // Raw unclamped guest values: `cache_info()` returns `(0, 0, ..., 0)` before
        // `ModelFinalize` finishes, so only treat the model as resident when both are non-zero.
        self.guest_model_loaded = max_seq > 0 && active_slots > 0;
        self.prefix_slots = vec![None; slots];
        self.prefix_clock = 0;
        self.host_prefix_cache.clear();
        self.host_prefix_bytes = 0;
        self.max_seq_len = max_seq.max(256);
        self.prefix_max_seq = prefix_max_seq.max(256);
        self.active_slots_cap = active_slots.clamp(1, MAX_BATCH_SLOTS);
        self.aux_slot_max_seq = aux_max_seq.max(256);
        self.pf_cap = pf_cap;
        Ok((slots, self.max_seq_len, kv_tok_bytes))
    }

    #[inline]
    pub fn shm(&self) -> &ShmLayout {
        unsafe { chaos_ipc::map_layout(self.base_ptr, self.len).expect("valid ShmLayout") }
    }

    #[inline]
    pub fn bulk_mut_at(&mut self, off: usize, len: usize) -> &mut [u8] {
        assert!(BULK_OFFSET + off + len <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.base_ptr.add(BULK_OFFSET + off), len) }
    }

    #[inline]
    pub fn bulk_mut(&mut self, len: usize) -> &mut [u8] {
        self.bulk_mut_at(0, len)
    }

    fn push_req(&self, kind: MsgType, payload: &[u8], timeout: Duration) -> Result<u64, String> {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let req = Message::new(kind, seq, payload);
        let shm = self.shm();
        let start = Instant::now();
        while shm.h2g.try_push(req).is_err() {
            if start.elapsed() > timeout {
                return Err(format!("timeout pushing {:?} seq={seq}", kind));
            }
            std::hint::spin_loop();
        }
        Ok(seq)
    }

    fn wait_reply(&self, kind: MsgType, seq: u64, timeout: Duration) -> Result<Message, String> {
        let shm = self.shm();
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            if let Some(reply) = shm.g2h.try_pop() {
                if reply.seq != seq {
                    continue;
                }
                if reply.kind() == MsgType::ErrorResponse {
                    let code = ReplySlice(reply.payload_slice()).u32_or(0, 0);
                    return Err(format!("guest returned ErrorResponse(code={code}) for {:?} seq={seq}", kind));
                }
                return Ok(reply);
            }
            if start.elapsed() > timeout {
                return Err(format!("timeout waiting for {:?} reply seq={seq}", kind));
            }
            spins = spins.wrapping_add(1);
            if spins < 2048 {
                std::hint::spin_loop();
            } else if start.elapsed() < Duration::from_millis(2) {
                for _ in 0..64 {
                    std::hint::spin_loop();
                }
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
    }

    pub fn rpc(&self, kind: MsgType, payload: &[u8], timeout: Duration) -> Result<Message, String> {
        let seq = self.push_req(kind, payload, timeout)?;
        self.wait_reply(kind, seq, timeout)
    }

    /// Stream the GDDR7 weight backbone (and optional Ring-0 ViT weights) into the GPU
    /// and finalize all pre-recorded compute graphs.
    pub fn load_model(
        &mut self,
        model: &MappedModel,
        max_seq_len: u32,
        loop_depth: u32,
        weights_already_loaded: bool,
        vision_safetensors: Option<&Path>,
    ) -> Result<u32, String> {
        let t0 = Instant::now();
        if let Ok((cache_slots, eff_max_seq, kv_tok_bytes)) = self.query_cache_info() {
            if let Some(guest_eng) = self.guest_engine
                && guest_eng != model.engine_kind()
            {
                return Err(format!(
                    "engine mismatch: guest booted {} kernels, but --model-bin is {}",
                    guest_eng.as_str(),
                    model.engine_kind().as_str()
                ));
            }
            if self.guest_model_loaded {
                let _ = self.reset_session(SamplingParams::default(), 1, loop_depth);
                self.apply_env_clock_offsets();
                self.apply_env_power_limit();
                self.maybe_prefetch_park_buf();
                eprintln!(
                    "[load] REATTACHED ({}) in {:.2}s (model already resident in VRAM, prefix_slots={}, max_seq={}, kv_row={}B, pf_cap={})",
                    model.engine_kind().as_str(),
                    t0.elapsed().as_secs_f64(),
                    cache_slots,
                    eff_max_seq,
                    kv_tok_bytes,
                    self.pf_cap,
                );
                return Ok(0);
            }
        }
        let bytes = model.as_bytes();
        let hdr_len = model.header_len();
        if hdr_len == 0 {
            return Err("invalid model header".into());
        }
        let want_vision: u32 = if vision_safetensors.is_some() { 1 } else { 0 };

        // 1. ModelInit
        self.bulk_mut(hdr_len).copy_from_slice(&bytes[0..hdr_len]);
        let mut init_p = PayloadWriter::new();
        init_p
            .u32(hdr_len as u32)
            .u32(max_seq_len)
            .u32(loop_depth)
            .u32(want_vision);
        let _ = self.rpc(MsgType::ModelInit, init_p.as_slice(), Duration::from_secs(30))?;

        // 2. Stream Region A via 2-slot ping-pong async ivshmem + CE DMA (2 x 7 MiB inside 16 MiB shm)
        if !weights_already_loaded {
            const ASYNC_CHUNK: usize = 7 * 1024 * 1024;
            let use_async = self.len >= BULK_OFFSET + 2 * ASYNC_CHUNK;
            let chunk_cap = if use_async { ASYNC_CHUNK } else { BULK_CHUNK_MAX };
            let vram_off_file = model.vram_file_off();
            let total = model.vram_total_bytes() as usize;
            model.advise_region_a_sequential(vram_off_file, total as u64);
            let mut off = 0usize;
            let mut chunk_idx = 0usize;
            let mut in_flight: [Option<u64>; 2] = [None, None];
            let mut last_log = Instant::now();
            while off < total {
                let slot = chunk_idx & 1;
                if let Some(prev_seq) = in_flight[slot].take() {
                    let _ = self.wait_reply(MsgType::ModelChunk, prev_seq, Duration::from_secs(30))?;
                }
                let chunk = (total - off).min(chunk_cap);
                let bulk_off = if use_async { slot * ASYNC_CHUNK } else { 0 };
                model.read_region_a_chunk(
                    vram_off_file + (off as u64),
                    self.bulk_mut_at(bulk_off, chunk),
                )?;
                let mut p = PayloadWriter::new();
                p.u64(off as u64).u32(chunk as u32);
                if use_async {
                    p.u32(bulk_off as u32).u32(slot as u32);
                    let seq = self.push_req(MsgType::ModelChunk, p.as_slice(), Duration::from_secs(30))?;
                    in_flight[slot] = Some(seq);
                } else {
                    let _ = self.rpc(MsgType::ModelChunk, p.as_slice(), Duration::from_secs(30))?;
                }
                off += chunk;
                chunk_idx += 1;
                if last_log.elapsed() >= Duration::from_secs(1) || off == total {
                    let dt = t0.elapsed().as_secs_f64().max(1e-6);
                    let gbps = (off as f64) / (1024.0 * 1024.0 * 1024.0) / dt;
                    eprintln!(
                        "[load] {:.2}/{:.2} GiB streamed to GA102 GDDR6X ({:.2} GiB/s)",
                        (off as f64) / (1024.0 * 1024.0 * 1024.0),
                        (total as f64) / (1024.0 * 1024.0 * 1024.0),
                        gbps
                    );
                    last_log = Instant::now();
                }
            }
            // Drain any remaining in-flight async chunk acks in submission order.
            let first_drain = chunk_idx & 1;
            for s in [first_drain, first_drain ^ 1] {
                if let Some(seq) = in_flight[s].take() {
                    let _ = self.wait_reply(MsgType::ModelChunk, seq, Duration::from_secs(30))?;
                }
            }

            // Release Linux page cache for Region A immediately so host RAM stays minimal!
            model.release_backbone_page_cache();

            // 2a. Stream BF16 tok_embeddings to GB202 GDDR7 for NemoChonk single-submit chained MTP.
            if model.engine_kind() == EngineKind::NemoChonk && model.spec_draft_len() > 0 {
                let emb = model.embed_table_bytes();
                if !emb.is_empty() {
                    let te = Instant::now();
                    let etotal = emb.len();
                    let mut eoff = 0usize;
                    while eoff < etotal {
                        let chunk = (etotal - eoff).min(BULK_CHUNK_MAX);
                        self.bulk_mut(chunk).copy_from_slice(&emb[eoff..eoff + chunk]);
                        let mut ep = PayloadWriter::new();
                        ep.u32(chunk as u32)
                            .u32(STEP_MODE_EMBED_UPLOAD)
                            .u64(eoff as u64);
                        let _ = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(30))?;
                        eoff += chunk;
                    }
                    let edt = te.elapsed().as_secs_f64().max(1e-6);
                    eprintln!(
                        "[load] {:.2} MiB BF16 tok_embeddings streamed to GA102 GDDR6X ({:.2} GiB/s)",
                        (etotal as f64) / (1024.0 * 1024.0),
                        (etotal as f64) / (1024.0 * 1024.0 * 1024.0) / edt,
                    );
                }
            }

            // 2b. Optional Ring-0 ViT BF16 weights, streamed and freed immediately.
            if let Some(vpath) = vision_safetensors {
                let backend = VisionBackend::from_engine(model.engine_kind())
                    .ok_or_else(|| format!("vision not yet enabled for {}", model.engine_kind().as_str()))?;
                let vblob = backend.pack_weights_bf16(vpath, model.hidden_size())?;
                let tv = Instant::now();
                let vtotal = vblob.len();
                let mut voff = 0usize;
                while voff < vtotal {
                    let chunk = (vtotal - voff).min(BULK_CHUNK_MAX);
                    self.bulk_mut(chunk).copy_from_slice(&vblob[voff..voff + chunk]);
                    let mut vp = PayloadWriter::new();
                    vp.u32(chunk as u32)
                        .u32(STEP_MODE_VIS_UPLOAD)
                        .u64(voff as u64);
                    let _ = self.rpc(MsgType::TokenStep, vp.as_slice(), Duration::from_secs(30))?;
                    voff += chunk;
                }
                let vdt = tv.elapsed().as_secs_f64().max(1e-6);
                eprintln!(
                    "[load] {:.2} MiB Ring-0 ViT weights streamed to GA102 GDDR6X ({:.2} GiB/s)",
                    (vtotal as f64) / (1024.0 * 1024.0),
                    (vtotal as f64) / (1024.0 * 1024.0 * 1024.0) / vdt,
                );
            }
        }

        // 3. Finalize pre-recorded QMD compute graph
        let fin = self.rpc(MsgType::ModelFinalize, &[], Duration::from_secs(30))?;
        let n_qmds = ReplySlice(fin.payload_slice()).u32_or(0, 0);
        let mut has_df2 = false;
        let mut effective_loop = 1u32;
        if let Some(hdr) = model.header() {
            if hdr.dflash2.present != 0 {
                has_df2 = true;
                let mask_id = hdr.dflash2.mask_token_id;
                let eb = hdr.embed_bytes();
                {
                    let bulk = self.bulk_mut(eb);
                    model.fill_embed_only(mask_id, bulk);
                }
                let mut mp = PayloadWriter::new();
                mp.u32(mask_id).u32(STEP_MODE_DF_MASK_INIT);
                let _ = self.rpc(MsgType::TokenStep, mp.as_slice(), Duration::from_secs(10))?;
            }
            if hdr.loop_adapter.present != 0 {
                effective_loop = if loop_depth == 0 {
                    hdr.loop_adapter.num_passes
                } else {
                    loop_depth.clamp(1, hdr.loop_adapter.num_passes)
                };
            }
        }
        if let Some(gh) = model.gl_header()
            && gh.has_dflash2()
        {
            has_df2 = true;
        }
        let (cache_slots, eff_max_seq, kv_tok_bytes) =
            self.query_cache_info().unwrap_or((0, max_seq_len, 512));
        self.apply_env_clock_offsets();
        self.apply_env_power_limit();
        self.maybe_prefetch_park_buf();
        eprintln!(
            "[load] READY ({}) in {:.2}s ({} pre-recorded sm_86 QMDs, dflash2={}, loop_T={}, prefix_slots={}, max_seq={}, kv_row={}B, pf_cap={})",
            model.engine_kind().as_str(),
            t0.elapsed().as_secs_f64(),
            n_qmds,
            has_df2,
            effective_loop,
            cache_slots,
            eff_max_seq,
            kv_tok_bytes,
            self.pf_cap,
        );
        Ok(n_qmds)
    }

    pub fn reset_session(
        &mut self,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(), String> {
        let mut p = PayloadWriter::new();
        p.f32(sampling.temperature)
            .u64(seed)
            .u32(loop_depth)
            .sampling_extra(sampling);
        let _ = self.rpc(MsgType::SessionReset, p.as_slice(), Duration::from_secs(10))?;
        self.slot_pos[0] = 0;
        self.hidraft_slots[0].clear();
        Ok(())
    }

    fn touch_prefix_slot(&mut self, slot_idx: usize, count_hit: bool) {
        self.prefix_clock = self.prefix_clock.wrapping_add(1);
        if let Some(Some(ent)) = self.prefix_slots.get_mut(slot_idx) {
            ent.last_used = self.prefix_clock;
            if count_hit {
                ent.hits = ent.hits.saturating_add(1);
            }
            ent.last_touch = Instant::now();
        }
    }

    fn restore_or_reset_slot0(
        &mut self,
        candidate: Option<(u32, usize, u32, u32, u64)>,
        eos_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(usize, u32, u32, u64, usize), String> {
        if let Some((slot_idx, hit_len, p2, p1, promote_ns)) = candidate {
            let mut rp_req = PayloadWriter::new();
            rp_req
                .u32(slot_idx)
                .u32(STEP_MODE_CACHE_RESTORE)
                .f32(sampling.temperature)
                .u64(seed)
                .u32(loop_depth)
                .sampling_extra(sampling);
            match self.rpc(MsgType::TokenStep, rp_req.as_slice(), Duration::from_secs(30)) {
                Ok(resp) => {
                    let rp = ReplySlice(resp.payload_slice());
                    let restored_pos = rp.u32_or(0, 0) as usize;
                    let dma_ns = rp.u64_or(4, 0);
                    if restored_pos == hit_len {
                        self.touch_prefix_slot(slot_idx as usize, true);
                        self.slot_pos[0] = hit_len;
                        if let Some(Some(ent)) = self.prefix_slots.get(slot_idx as usize) {
                            let pages = ent.hidraft_pages.clone();
                            self.hidraft_slots[0].restore_from(&pages);
                        } else {
                            self.hidraft_slots[0].clear();
                        }
                        return Ok((hit_len, p2, p1, dma_ns.saturating_add(promote_ns), hit_len));
                    }
                    if let Some(slot) = self.prefix_slots.get_mut(slot_idx as usize) {
                        *slot = None;
                    }
                }
                Err(_) => {
                    if let Some(slot) = self.prefix_slots.get_mut(slot_idx as usize) {
                        *slot = None;
                    }
                }
            }
        }
        self.reset_session(sampling, seed, loop_depth)?;
        Ok((0, eos_id, eos_id, 0, 0))
    }

    /// Encode one preprocessed image (`patches_bf16`, `grid_h`, `grid_w`) on the Ring-0
    /// Blackwell Tensor Core ViT and return `(embeds_bf16, gpu_ns)`.
    pub fn encode_vision_gpu(
        &mut self,
        img: &PreprocessedImage,
        out_hidden: usize,
    ) -> Result<(Vec<u8>, u64), String> {
        let total = img.patches_bf16.len();
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(BULK_CHUNK_MAX);
            self.bulk_mut(chunk)
                .copy_from_slice(&img.patches_bf16[off..off + chunk]);
            let mut sp = PayloadWriter::new();
            sp.u32(chunk as u32)
                .u32(STEP_MODE_VIS_STAGE)
                .u32(off as u32);
            let _ = self.rpc(MsgType::TokenStep, sp.as_slice(), Duration::from_secs(30))?;
            off += chunk;
        }
        let mut ep = PayloadWriter::new();
        ep.u32(img.grid_h).u32(STEP_MODE_VIS_EXEC).u32(img.grid_w);
        let resp = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated VisExec reply".into());
        }
        let n_merged = rp.u32_at(0) as usize;
        let gpu_ns = rp.u64_at(4);
        let out_bytes = n_merged
            .checked_mul(out_hidden)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "vision output byte size overflow".to_string())?;
        if BULK_OFFSET.saturating_add(out_bytes) > self.len {
            return Err(format!(
                "vision output {out_bytes}B exceeds ivshmem bulk capacity {}",
                self.len.saturating_sub(BULK_OFFSET)
            ));
        }
        let embeds_bf16 = self.bulk_slice(out_bytes).to_vec();
        Ok((embeds_bf16, gpu_ns))
    }

    /// Upload 3D mRoPE positions (`pos_thw[i] = [t, h, w]`) for the next prefill batch on
    /// `slot_id` and record `rope_delta` for subsequent 1D decode steps.
    pub fn set_mrope(
        &mut self,
        slot_id: u32,
        rope_delta: i32,
        pos_thw: &[[u32; 3]],
    ) -> Result<(), String> {
        let count = pos_thw.len();
        if count > 4096 {
            return Err(format!("mRoPE batch {count} exceeds 4096"));
        }
        if count > 0 {
            let bulk = self.bulk_mut(count * 12);
            for (i, &[t, h, w]) in pos_thw.iter().enumerate() {
                let o = i * 12;
                bulk[o..o + 4].copy_from_slice(&t.to_le_bytes());
                bulk[o + 4..o + 8].copy_from_slice(&h.to_le_bytes());
                bulk[o + 8..o + 12].copy_from_slice(&w.to_le_bytes());
            }
        }
        let mut p = PayloadWriter::new();
        p.u32(count as u32)
            .u32(STEP_MODE_SET_MROPE)
            .i32(rope_delta)
            .u32(slot_id);
        let _ = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10))?;
        Ok(())
    }

    /// Prefill a multimodal prompt on slot 0 with vision embedding injection and exact 3D mRoPE.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_multimodal(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        vision: &VisionPayload,
        eos_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
        cancel: &AtomicBool,
    ) -> Result<PrefillResult, String> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let use_mrope = !vision.pos_thw.is_empty();
        if use_mrope && vision.pos_thw.len() != tokens.len() {
            return Err(format!(
                "mRoPE pos_thw length {} != prompt length {}",
                vision.pos_thw.len(),
                tokens.len()
            ));
        }
        // Pure-text tokens strictly before the first image span have 1D RoPE (`t=h=w=pos`) and
        // can reuse GDDR7 prefix-cache checkpoints (system prompt + tools + prior text turns).
        let first_img_start = vision
            .spans
            .iter()
            .map(|s| s.start_idx)
            .min()
            .unwrap_or(tokens.len());
        let candidate = (first_img_start >= 64)
            .then(|| self.find_or_promote_prefix_match(&tokens[..first_img_start], loop_depth, first_img_start))
            .flatten();
        let (mut i, mut prev2, mut prev1, restore_ns, cached_tokens) =
            self.restore_or_reset_slot0(candidate, eos_id, sampling, seed, loop_depth)?;

        let pair_bytes = model.pair_bytes();
        let batch_max = BULK_CHUNK_MAX / pair_bytes;
        let use_t1 = loop_depth == 1 || !model.has_loop_adapter();
        let prefill_end = tokens.len().saturating_sub(1);
        let mut total_gpu_ns = 0u64;

        // Large-batch TC prefill for chunks (`<= min(pf_cap, 4096)`) with full 3D mRoPE (T=1 and Looped T=2/T=3).
        let _ = use_t1;
        let pf_cap = self.pf_cap.min(4096);
        while pf_cap >= 96 && (prefill_end - i) >= 96 {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let chunk = (prefill_end - i).min(pf_cap);
            let mut staged = 0usize;
            while staged < chunk {
                let sub = (chunk - staged).min(batch_max);
                let triples = collect_ple_triples(
                    &tokens[i + staged..i + staged + sub],
                    eos_id,
                    &mut prev2,
                    &mut prev1,
                );
                {
                    let bulk = self.bulk_mut(sub * pair_bytes);
                    model.fill_token_pairs_par_with_vision(
                        &triples,
                        i + staged,
                        &vision.spans,
                        bulk,
                    );
                }
                let mut sp = PayloadWriter::new();
                sp.u32(sub as u32)
                    .u32(STEP_MODE_PF_STAGE)
                    .u32(staged as u32);
                let _ = self.rpc(MsgType::TokenStep, sp.as_slice(), Duration::from_secs(30))?;
                staged += sub;
            }
            if use_mrope {
                self.set_mrope(0, vision.rope_delta, &vision.pos_thw[i..i + chunk])?;
            }
            let skip_df = u32::from((tokens.len() - (i + chunk)) > DF2_WINDOW as usize);
            let mut ep = PayloadWriter::new();
            ep.u32(chunk as u32).u32(STEP_MODE_PF_EXEC).u32(skip_df);
            let resp = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(120))?;
            total_gpu_ns =
                total_gpu_ns.saturating_add(ReplySlice(resp.payload_slice()).u64_or(0, 0));
            i += chunk;
        }

        // Remaining prefill tokens in `<= PREFILL_MAX_BATCH` (32) chunks with exact 3D mRoPE.
        while i < prefill_end {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let n = (prefill_end - i).min(PREFILL_MAX_BATCH);
            let triples = collect_ple_triples(&tokens[i..i + n], eos_id, &mut prev2, &mut prev1);
            if use_mrope {
                self.set_mrope(0, vision.rope_delta, &vision.pos_thw[i..i + n])?;
            }
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                model.fill_token_pairs_par_with_vision(&triples, i, &vision.spans, bulk);
            }
            let mut p = PayloadWriter::new();
            p.u32(n as u32).u32(STEP_MODE_PREFILL);
            let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() >= 12 {
                total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
            }
            i += n;
        }

        if cancel.load(Ordering::Relaxed) {
            return Err("client disconnected".into());
        }
        // Final prompt token (`<think>` / `</think>`): text token with `t == h == w == pos + rope_delta`.
        let last_idx = tokens.len() - 1;
        let last_tok = tokens[last_idx];
        let last_triple = [(prev2, prev1, last_tok)];
        (prev2, prev1) = advance_ple(prev1, last_tok, eos_id);
        if use_mrope {
            self.set_mrope(0, vision.rope_delta, &[])?;
        }
        {
            let bulk = self.bulk_mut(pair_bytes);
            model.fill_token_pairs_par_with_vision(&last_triple, last_idx, &vision.spans, bulk);
        }
        let mut p = PayloadWriter::new();
        p.u32(1).u32(STEP_MODE_SAMPLE);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
        let rp = ReplySlice(resp.payload_slice());
        let mut first_tok = 0u32;
        if rp.len() >= 12 {
            first_tok = rp.u32_at(0);
            total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
        }

        Ok(PrefillResult {
            first_tok,
            prefill_gpu_ns: total_gpu_ns,
            restore_ns,
            cached_tokens,
            prev2,
            prev1,
        })
    }

    /// Save the guest's active slot 0 session state into an LRU GDDR7 prefix-cache slot.
    pub fn save_prefix_checkpoint(
        &mut self,
        tokens: &[u32],
        loop_depth: u32,
        prev2: u32,
        prev1: u32,
        is_system_prefix: bool,
    ) -> Result<u64, String> {
        self.save_prefix_checkpoint_from_slot(
            0,
            tokens,
            loop_depth,
            prev2,
            prev1,
            is_system_prefix,
            false,
        )
    }

    /// Save any active slot `active_slot_id` session state into an LRU GDDR7 prefix-cache slot.
    /// When `is_post_decode` is true (saved after completion, potentially containing client-stripped
    /// reasoning tokens), it never supersedes a pre-decode checkpoint in VRAM or DDR5.
    #[allow(clippy::too_many_arguments)]
    pub fn save_prefix_checkpoint_from_slot(
        &mut self,
        active_slot_id: u32,
        tokens: &[u32],
        loop_depth: u32,
        prev2: u32,
        prev1: u32,
        is_system_prefix: bool,
        is_post_decode: bool,
    ) -> Result<u64, String> {
        if self.prefix_slots.is_empty()
            || tokens.len() < 32
            || tokens.len() > self.prefix_max_seq
        {
            return Ok(0);
        }
        // If an identical `(tokens, loop_depth)` is already cached, just refresh recency.
        if let Some(idx) = self.prefix_slots.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|ent| ent.loop_depth == loop_depth && ent.tokens.as_slice() == tokens)
        }) {
            if let Some(Some(ent)) = self.prefix_slots.get_mut(idx) {
                ent.is_system_prefix |= is_system_prefix;
                ent.is_post_decode &= is_post_decode;
            }
            self.touch_prefix_slot(idx, false);
            return Ok(0);
        }
        // If a VRAM slot already holds a single-use linear ancestor from this same long session
        // (and is not pinned by a queued request), update it in-place without spilling to DDR5.
        let (target_idx, skip_park) = if let Some(anc_idx) =
            find_vram_linear_ancestor(&self.prefix_slots, tokens, loop_depth, is_post_decode)
            && self.queued_vram_rank.get(anc_idx).copied().unwrap_or(0) == 0
        {
            (anc_idx, true)
        } else if let Some(anc_idx) =
            find_short_vram_ancestor_for_post_decode(&self.prefix_slots, tokens, loop_depth, is_post_decode)
        {
            // All VRAM prefix slots are occupied and a clean ancestor is already resident in VRAM
            // within `< 512` tokens: skip evicting another session's multi-10K KV prefix to DDR5
            // just to store a short post-decode tail (which is also invalidated if `<think>` is stripped).
            self.touch_prefix_slot(anc_idx, false);
            return Ok(0);
        } else {
            // Pick first empty slot, or evict via queue-pinned Tier-3 + quick demotion + clean-mirror
            // cost weight (MARS/PARK arxiv:2604.26963, 2611.34584; quick demotion arxiv:2609.28870).
            let clean_mask = self.vram_clean_mirror_mask();
            let idx = pick_prefix_eviction_slot(
                &self.prefix_slots,
                Instant::now(),
                &self.queued_vram_rank,
                clean_mask,
            );
            // Never self-evict a reusable ancestor checkpoint (e.g. a shared system-prompt split
            // boundary just saved in this same request) just to extend it by a tiny trailing user
            // turn (< 256 tokens) that follow-up turns cannot reuse.
            if let Some(ent) = &self.prefix_slots[idx]
                && ent.loop_depth == loop_depth
                && tokens.starts_with(&ent.tokens)
                && tokens.len().saturating_sub(ent.tokens.len()) < 256
            {
                self.touch_prefix_slot(idx, false);
                return Ok(0);
            }
            (idx, false)
        };
        // Before overwriting an occupied GDDR7 slot, spill its checkpoint to host DDR5 RAM so
        // evicted long-context sessions reload in ~50-100ms instead of multi-second cold prefill.
        if !skip_park && self.prefix_slots[target_idx].is_some() {
            let _ = self.park_vram_prefix_slot(target_idx, false);
        }
        // Invalidate host metadata BEFORE overwriting VRAM slot `target_idx` so a length
        // mismatch or RPC error can never leave stale metadata pointing at overwritten KV.
        self.prefix_slots[target_idx] = None;
        let mut p = PayloadWriter::new();
        p.u32(target_idx as u32)
            .u32(STEP_MODE_CACHE_SAVE)
            .u32(active_slot_id);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        let saved_pos = rp.u32_or(0, 0) as usize;
        let dma_ns = rp.u64_or(4, 0);
        if saved_pos == tokens.len() {
            self.prefix_clock = self.prefix_clock.wrapping_add(1);
            // Retain any clean DDR5 mirror of this exact prefix so future VRAM evictions
            // skip re-exporting it (zero-copy eviction).
            if let Some(mirror) = self
                .host_prefix_cache
                .iter_mut()
                .find(|e| e.loop_depth == loop_depth && e.tokens.as_slice() == tokens)
            {
                mirror.last_used = self.prefix_clock;
                mirror.is_system_prefix |= is_system_prefix;
                mirror.is_post_decode &= is_post_decode;
            }
            let sid = (active_slot_id as usize).min(MAX_BATCH_SLOTS - 1);
            let n_pages = saved_pos / 64;
            let hidraft_pages = if self.hidraft_slots[sid].pages.len() >= n_pages {
                self.hidraft_slots[sid].pages[..n_pages].to_vec()
            } else {
                Vec::new()
            };
            self.prefix_slots[target_idx] = Some(PrefixEntry {
                tokens: tokens.to_vec(),
                loop_depth,
                prev2,
                prev1,
                last_used: self.prefix_clock,
                hits: 0,
                last_touch: Instant::now(),
                is_system_prefix,
                is_post_decode,
                hidraft_pages,
            });
        }
        Ok(dma_ns)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_prefill_range(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        eos_id: u32,
        mut prev2: u32,
        mut prev1: u32,
        want_sample_last: bool,
        use_t1: bool,
        want_hidraft: bool,
        cancel: &AtomicBool,
    ) -> Result<(u32, u64, u32, u32), String> {
        let pair_bytes = model.pair_bytes();
        let batch_max = BULK_CHUNK_MAX / pair_bytes; // full 8 MiB bulk buffer
        let mut total_gpu_ns = 0u64;
        let mut sampled = 0u32;
        let mut i = 0usize;

        // Stage C: High-throughput Tensor Core chunked prefill (B <= pf_cap) for non-sampled prefix chunks >= 96 tok
        // (supports both T=1 and Looped T=2/T=3 via dedicated pf_large_body / pf_large_body_t1 slices!).
        let _ = use_t1;
        let prefill_end = if want_sample_last {
            tokens.len().saturating_sub(1)
        } else {
            tokens.len()
        };
        let eff_pf_cap = if want_hidraft {
            self.pf_cap.min(DF2_WINDOW as usize)
        } else {
            self.pf_cap
        };
        while eff_pf_cap >= 96 && (prefill_end - i) >= 96 {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let chunk = (prefill_end - i).min(eff_pf_cap);
            let t_st = Instant::now();
            let mut staged = 0usize;
            while staged < chunk {
                let sub = (chunk - staged).min(batch_max);
                let triples = collect_ple_triples(
                    &tokens[i + staged..i + staged + sub],
                    eos_id,
                    &mut prev2,
                    &mut prev1,
                );
                {
                    let bulk = self.bulk_mut(sub * pair_bytes);
                    model.fill_token_pairs_par(&triples, bulk);
                }
                let mut sp = PayloadWriter::new();
                sp.u32(sub as u32)
                    .u32(STEP_MODE_PF_STAGE)
                    .u32(staged as u32);
                let _ = self.rpc(MsgType::TokenStep, sp.as_slice(), Duration::from_secs(30))?;
                staged += sub;
            }
            let stage_ms = t_st.elapsed().as_secs_f64() * 1000.0;
            let t_ex = Instant::now();
            // Skip DFlash2 ring commit on intermediate chunks > DF2_WINDOW tokens before prompt end unless HiDraft is archiving.
            let rem_in_range = tokens.len() - (i + chunk);
            let skip_df = u32::from(!want_hidraft && rem_in_range > DF2_WINDOW as usize);
            let mut ep = PayloadWriter::new();
            ep.u32(chunk as u32).u32(STEP_MODE_PF_EXEC).u32(skip_df);
            let resp = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(120))?;
            let gpu_ns = ReplySlice(resp.payload_slice()).u64_or(0, 0);
            total_gpu_ns = total_gpu_ns.saturating_add(gpu_ns);
            self.slot_pos[0] += chunk;
            if want_hidraft {
                self.hidraft_archive_completed(model, 0);
            }
            eprintln!(
                "[pf]   B={} stage={:.1}ms gpu={:.1}ms wall_exec={:.1}ms ({:.0} tok/s)",
                chunk,
                stage_ms,
                (gpu_ns as f64) / 1e6,
                t_ex.elapsed().as_secs_f64() * 1000.0,
                if gpu_ns > 0 { (chunk as f64) * 1e9 / (gpu_ns as f64) } else { 0.0 },
            );
            i += chunk;
        }

        while i < tokens.len() {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let n = (tokens.len() - i).min(batch_max);
            let is_last = want_sample_last && (i + n == tokens.len());
            let triples = collect_ple_triples(&tokens[i..i + n], eos_id, &mut prev2, &mut prev1);
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                model.fill_token_pairs_par(&triples, bulk);
            }
            let mut p = PayloadWriter::new();
            p.u32(n as u32)
                .u32(if is_last { STEP_MODE_SAMPLE } else { STEP_MODE_PREFILL });
            let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() >= 12 {
                sampled = rp.u32_at(0);
                total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
            }
            self.slot_pos[0] += n;
            if want_hidraft {
                self.hidraft_archive_completed(model, 0);
            }
            i += n;
        }
        Ok((sampled, total_gpu_ns, prev2, prev1))
    }

    /// Plan sorted semantic checkpoint boundaries strictly inside `(cur_pos .. n_tok)` within `prefix_max_seq`.
    /// Avoids fixed 2K/4K stride checkpoints so one long prompt doesn't thrash all LRU prefix slots.
    pub fn plan_prefix_checkpoints(
        &self,
        cur_pos: usize,
        n_tok: usize,
        split_points: &[usize],
        min_prompt_len: usize,
    ) -> Vec<usize> {
        plan_prefix_checkpoints_with_cap(
            !self.prefix_slots.is_empty(),
            self.prefix_max_seq,
            cur_pos,
            n_tok,
            split_points,
            min_prompt_len,
        )
    }

    /// Prefill `tokens` with GDDR7 prefix-cache lookup, restore, and semantic boundary checkpointing.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_cached(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        eos_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
        split_points: &[usize],
        cancel: &AtomicBool,
    ) -> Result<PrefillResult, String> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let n_tok = tokens.len();

        // 1. Find longest strict prefix match (`cached_len < n_tok`) across GDDR7 and host DDR5 RAM.
        let best = self.find_or_promote_prefix_match(tokens, loop_depth, n_tok);
        let (mut cur_pos, mut prev2, mut prev1, restore_ns, cached_tokens) =
            self.restore_or_reset_slot0(best, eos_id, sampling, seed, loop_depth)?;
        self.log_prefix_miss_diag(tokens, loop_depth, cached_tokens);

        // 2. Build sorted semantic checkpoint boundaries strictly inside `(cur_pos .. n_tok)` within `prefix_max_seq`.
        let cps = self.plan_prefix_checkpoints(cur_pos, n_tok, split_points, 32);

        // 3. Prefill up to each semantic checkpoint and save snapshot in GDDR7.
        let use_t1 = loop_depth == 1 || !model.has_loop_adapter();
        let want_hidraft = self.hidraft_enabled && model.has_dflash2() && n_tok >= DF2_WINDOW as usize;
        let mut total_gpu_ns = 0u64;
        for cp in cps {
            if cp > cur_pos {
                let (_, dt, p2, p1) = self.step_prefill_range(
                    model,
                    &tokens[cur_pos..cp],
                    eos_id,
                    prev2,
                    prev1,
                    false,
                    use_t1,
                    want_hidraft,
                    cancel,
                )?;
                total_gpu_ns = total_gpu_ns.saturating_add(dt);
                prev2 = p2;
                prev1 = p1;
                cur_pos = cp;
                let is_sys = split_points.first().copied() == Some(cp);
                let _ = self.save_prefix_checkpoint(&tokens[..cp], loop_depth, prev2, prev1, is_sys);
            }
        }

        // 4. Prefill remaining tail (at least the final token) and sample `first_tok`.
        let (first_tok, dt, p2, p1) = self.step_prefill_range(
            model,
            &tokens[cur_pos..n_tok],
            eos_id,
            prev2,
            prev1,
            true,
            use_t1,
            want_hidraft,
            cancel,
        )?;
        total_gpu_ns = total_gpu_ns.saturating_add(dt);

        Ok(PrefillResult {
            first_tok,
            prefill_gpu_ns: total_gpu_ns,
            restore_ns,
            cached_tokens,
            prev2: p2,
            prev1: p1,
        })
    }

    /// Prefill a slice of prompt tokens in batched chunks (up to 512 tokens per IPC call)
    /// and return `(first_sampled_token, total_gpu_ns)`.
    pub fn prefill(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        eos_id: u32,
    ) -> Result<(u32, u64, u32, u32), String> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let pair_bytes = model.pair_bytes();
        let batch_max = (4 * 1024 * 1024) / pair_bytes; // <= 4 MiB (< 8 MiB bulk buffer)
        let mut prev2 = eos_id;
        let mut prev1 = eos_id;
        let mut total_gpu_ns = 0u64;
        let mut sampled = 0u32;

        let mut i = 0usize;
        while i < tokens.len() {
            let n = (tokens.len() - i).min(batch_max);
            let is_last = i + n == tokens.len();
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                for k in 0..n {
                    let cur = tokens[i + k];
                    model.fill_token_pair(
                        prev2,
                        prev1,
                        cur,
                        &mut bulk[k * pair_bytes..(k + 1) * pair_bytes],
                    );
                    (prev2, prev1) = advance_ple(prev1, cur, eos_id);
                }
            }
            let mut p = PayloadWriter::new();
            p.u32(n as u32)
                .u32(if is_last { STEP_MODE_SAMPLE } else { STEP_MODE_PREFILL });
            let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() >= 12 {
                sampled = rp.u32_at(0);
                total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
            }
            i += n;
        }
        Ok((sampled, total_gpu_ns, prev2, prev1))
    }

    /// Execute one autoregressive decode step for `cur_tok` and return `(next_tok, gpu_ns, new_prev2, new_prev1)`.
    pub fn decode_one(
        &mut self,
        model: &MappedModel,
        prev2: u32,
        prev1: u32,
        cur_tok: u32,
        eos_id: u32,
    ) -> Result<(u32, u64, u32, u32), String> {
        let pair_bytes = model.pair_bytes();
        {
            let bulk = self.bulk_mut(pair_bytes);
            model.fill_token_pair(prev2, prev1, cur_tok, bulk);
        }
        let mut p = PayloadWriter::new();
        p.u32(1).u32(STEP_MODE_SAMPLE);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated TokenStep reply".into());
        }
        let next_tok = rp.u32_at(0);
        let gpu_ns = rp.u64_at(4);
        let (np2, np1) = advance_ple(prev1, cur_tok, eos_id);
        self.slot_pos[0] += 1;
        if self.hidraft_enabled && model.has_dflash2() && self.slot_pos[0] >= DF2_WINDOW as usize {
            self.hidraft_archive_completed(model, 0);
        }
        Ok((next_tok, gpu_ns, np2, np1))
    }

    /// Verify `batch - 1` candidate draft tokens (`2 <= batch <= 16`) starting from `anchor` via
    /// `STEP_MODE_DF_VERIFY` without invoking `STEP_MODE_DF_DRAFT`, returning
    /// `(accepted_tokens[1..=batch], dt_verify_ns, new_prev2, new_prev1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_draft_tokens(
        &mut self,
        model: &MappedModel,
        prev2: u32,
        prev1: u32,
        anchor: u32,
        draft_ids: &[u32; 15],
        batch: usize,
        eos_id: u32,
    ) -> Result<(Vec<u32>, u64, u32, u32), String> {
        let batch = batch.clamp(2, 16);
        let pair_bytes = model.pair_bytes();

        // Build (embed, ple) pairs for [anchor, draft_ids[0..batch-1]] and record rolling PLE history
        let mut hist_after = [(eos_id, eos_id); 16];
        let mut triples = [(0u32, 0u32, 0u32); 16];
        {
            let mut p2 = prev2;
            let mut p1 = prev1;
            for k in 0..batch {
                let tok = if k == 0 { anchor } else { draft_ids[k - 1] };
                triples[k] = (p2, p1, tok);
                (p2, p1) = advance_ple(p1, tok, eos_id);
                hist_after[k] = (p2, p1);
            }
            let pairs_len = batch * pair_bytes;
            let bulk = self.bulk_mut(pairs_len + 60);
            model.fill_token_pairs_par(&triples[..batch], &mut bulk[..pairs_len]);
            for (i, &did) in draft_ids.iter().enumerate() {
                let o = pairs_len + i * 4;
                bulk[o..o + 4].copy_from_slice(&did.to_le_bytes());
            }
        }

        // Target verify + commit (draft IDs staged in shm.bulk[pairs_len..pairs_len+60];
        // accepted tokens returned in shm.bulk[0..64] so IPC stays within 48 B Message::payload).
        let mut vp = PayloadWriter::new();
        vp.u32(batch as u32).u32(STEP_MODE_DF_VERIFY);
        let vresp = self.rpc(MsgType::TokenStep, vp.as_slice(), Duration::from_secs(30))?;
        let vrp = ReplySlice(vresp.payload_slice());
        if vrp.len() < 12 {
            return Err("truncated DfVerify reply".into());
        }
        let accept_len = (vrp.u32_at(0) as usize).clamp(1, batch);
        let dt_verify = vrp.u64_at(4);
        let (out_toks, hidraft_sel) = {
            let out_bulk = self.bulk_slice(64 + 26 * 4);
            let mut toks = Vec::with_capacity(accept_len);
            for i in 0..accept_len {
                toks.push(u32::from_le_bytes(out_bulk[i * 4..i * 4 + 4].try_into().unwrap()));
            }
            let mut hsel = [0u32; 26];
            for i in 0..26 {
                let o = 64 + i * 4;
                hsel[i] = u32::from_le_bytes(out_bulk[o..o + 4].try_into().unwrap());
            }
            (toks, hsel)
        };
        self.slot_pos[0] += accept_len;
        if self.hidraft_enabled && model.has_dflash2() && self.slot_pos[0] >= DF2_WINDOW as usize {
            self.hidraft_archive_completed(model, 0);
            self.hidraft_apply_selection(model, 0, &hidraft_sel);
        }
        let (np2, np1) = hist_after[accept_len - 1];
        Ok((out_toks, dt_verify, np2, np1))
    }

    /// Draft 7 candidate tokens from `anchor` via on-GPU DFlash2 and return
    /// `(draft_ids[0..7], Option<confs[0..7]>, dt_draft_ns)`.
    pub fn draft_dflash2(
        &mut self,
        model: &MappedModel,
        anchor: u32,
    ) -> Result<([u32; 7], Option<[f32; 7]>, u64), String> {
        let embed_bytes = model.embed_bytes();
        if model.engine_kind() == EngineKind::NemoChonk {
            let depth = model.spec_draft_len().clamp(1, 7);
            let mut draft_ids = [0u32; 7];
            let mut total_ns = 0u64;
            let mut cur_tok = anchor;
            for step in 0..depth {
                {
                    let bulk = self.bulk_mut(embed_bytes);
                    model.fill_embed_only(cur_tok, bulk);
                }
                let mut dp = PayloadWriter::new();
                dp.u32(step as u32).u32(STEP_MODE_DF_DRAFT);
                let dresp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
                let drp = ReplySlice(dresp.payload_slice());
                if drp.len() < 36 {
                    return Err("truncated NemoChonk MTP draft reply".into());
                }
                let tok = drp.u32_at(0);
                draft_ids[step] = tok;
                total_ns = total_ns.saturating_add(drp.u64_at(28));
                cur_tok = tok;
            }
            return Ok((draft_ids, None, total_ns));
        }
        {
            let bulk = self.bulk_mut(embed_bytes);
            model.fill_embed_only(anchor, bulk);
        }
        let mut dp = PayloadWriter::new();
        dp.u32(anchor).u32(STEP_MODE_DF_DRAFT);
        let dresp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let drp = ReplySlice(dresp.payload_slice());
        if drp.len() < 36 {
            return Err("truncated DfDraft reply".into());
        }
        let mut draft_ids = [0u32; 7];
        for (i, slot) in draft_ids.iter_mut().enumerate() {
            *slot = drp.u32_at(i * 4);
        }
        let dt_draft = drp.u64_at(28);
        let confs = if drp.len() >= 44 && drp.0[43] == 0xDF {
            let mut c = [0.0f32; 7];
            for (i, slot) in c.iter_mut().enumerate() {
                *slot = (drp.0[36 + i] as f32) * (1.0 / 255.0);
            }
            Some(c)
        } else {
            None
        };
        Ok((draft_ids, confs, dt_draft))
    }

    /// Single-RPC, single-GPU-submit fused N-step MTP draft + verify (`depth in {4, 6, 8}`) +
    /// on-GPU rollback + MTP sync for NemoChonk (zero host embedding lookups or PCIe bulk uploads!).
    pub fn step_nc_spec(&mut self, anchor: u32, depth: u32) -> Result<(Vec<u32>, u64), String> {
        let mut dp = PayloadWriter::new();
        dp.u32(anchor).u32(STEP_MODE_NC_SPEC4).u32(depth);
        let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 44 {
            return Err("truncated NcSpec reply".into());
        }
        let max_d = depth.clamp(3, 8) as usize;
        let accept = (rp.u32_at(0) as usize).clamp(1, max_d);
        let mut toks = Vec::with_capacity(accept);
        for i in 0..accept {
            toks.push(rp.u32_at(4 + i * 4));
        }
        let gpu_ns = rp.u64_at(36);
        Ok((toks, gpu_ns))
    }

    /// Single-RPC, single-GPU-submit fused DFlash-2 + ReAnchor + Host Suffix Tree (`B=32`)
    /// draft + target verify + accept (1..=32 tokens) + chained KV ring commit for Muse Glimmer 1.5
    /// on any active slot `slot_id` (`0..4`).
    pub fn step_gl_df16_slot(
        &mut self,
        slot_id: u32,
        anchor: u32,
        suffix_toks: &[u32],
    ) -> Result<(Vec<u32>, u64), String> {
        let slen = suffix_toks.len().min(24);
        if slen > 0 {
            let mut raw = [0u8; 24 * 4];
            for (i, &t) in suffix_toks[..slen].iter().enumerate() {
                raw[i * 4..i * 4 + 4].copy_from_slice(&t.to_le_bytes());
            }
            self.bulk_slice_mut(slen * 4).copy_from_slice(&raw[..slen * 4]);
        }
        let mut dp = PayloadWriter::new();
        dp.u32(anchor)
            .u32(STEP_MODE_GL_DF16)
            .u32(slen as u32)
            .u32(slot_id);
        let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated GlDf16 reply".into());
        }
        let accept = (rp.u32_at(0) as usize).clamp(1, 32);
        let gpu_ns = rp.u64_at(4);
        let out_bulk = self.bulk_slice(128);
        let mut toks = Vec::with_capacity(accept);
        for i in 0..accept {
            toks.push(u32::from_le_bytes(out_bulk[i * 4..i * 4 + 4].try_into().unwrap()));
        }
        let sid = (slot_id as usize).min(MAX_BATCH_SLOTS - 1);
        self.slot_pos[sid] += accept;
        Ok((toks, gpu_ns))
    }

    /// Single-RPC, single-GPU-submit fused DFlash-2 (`block_size=16`, configurable verify `B=2..=16`)
    /// for Mistral 5 NemoChonk-Nano-95B.
    pub fn step_nc_df16(&mut self, anchor: u32, verify_b: u32) -> Result<(Vec<u32>, u64), String> {
        let vb = verify_b.clamp(2, 16);
        let mut dp = PayloadWriter::new();
        dp.u32(anchor).u32(inference::ipc::STEP_MODE_NC_DF16).u32(vb);
        let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated NcDf16 reply".into());
        }
        let accept = (rp.u32_at(0) as usize).clamp(1, vb as usize);
        let gpu_ns = rp.u64_at(4);
        let out_bulk = self.bulk_slice(64);
        let mut toks = Vec::with_capacity(accept);
        for i in 0..accept {
            toks.push(u32::from_le_bytes(out_bulk[i * 4..i * 4 + 4].try_into().unwrap()));
        }
        self.slot_pos[0] += accept;
        Ok((toks, gpu_ns))
    }

    /// Multi-slot DFlash-2 (`block_size=16`) speculative decode (`1 <= L <= 4` slots in 1 RPC)
    /// for Meta Muse-Glimmer-1.5-30B-NVFP4.
    /// Each lane tuple is `(slot_id, prev2, prev1, anchor_tok)`.
    /// Optional `suffix_lanes` supplies per-lane `(suffix_tokens, high_conf)` proposals for
    /// on-GPU linear suffix grafting alongside Session PMI (`CHGLKERN` v20).
    #[allow(clippy::type_complexity)]
    pub fn step_gl_mb_df16(
        &mut self,
        lanes: &[(u32, u32, u32, u32)],
        suffix_lanes: &[(&[u32], bool)],
    ) -> Result<(Vec<(Vec<u32>, u32, u32)>, u64), String> {
        let l_cnt = lanes.len();
        if !(1..=4).contains(&l_cnt) {
            return Err(format!("invalid gl_mb_df16 lane count {l_cnt}"));
        }
        let mut packed_slots = 0u32;
        for (li, &(sid, _, _, _)) in lanes.iter().enumerate() {
            packed_slots |= (sid & 0xFF) << (li * 8);
        }
        let mut has_suffix = false;
        let mut suf_buf = [0u8; 256];
        for (li, &(sid, _, _, _)) in lanes.iter().enumerate() {
            let (toks, high_conf) = suffix_lanes.get(li).copied().unwrap_or((&[], false));
            let slen = toks.len().min(15);
            if slen >= 4 {
                has_suffix = true;
            }
            let off = li * 64;
            let hdr = (slen as u32)
                | (if high_conf { 0x100u32 } else { 0u32 })
                | ((sid & 3) << 16);
            suf_buf[off..off + 4].copy_from_slice(&hdr.to_le_bytes());
            for (k, &tk) in toks[..slen].iter().enumerate() {
                suf_buf[off + 4 + k * 4..off + 8 + k * 4].copy_from_slice(&tk.to_le_bytes());
            }
        }
        let suffix_bytes = if has_suffix {
            self.bulk_slice_mut(256).copy_from_slice(&suf_buf);
            256u32
        } else {
            0u32
        };
        let mut dp = PayloadWriter::new();
        dp.u32(l_cnt as u32)
            .u32(inference::ipc::STEP_MODE_GL_MB_DF16)
            .u32(packed_slots);
        for &(_, _, _, anchor_tok) in lanes {
            dp.u32(anchor_tok);
        }
        dp.u32(suffix_bytes);
        let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated GlMbDf16 reply".into());
        }
        let acc_raw = rp.u32_at(0).to_le_bytes();
        let gpu_ns = rp.u64_at(4);
        let obulk = ReplySlice(self.bulk_slice(256));
        let mut results = Vec::with_capacity(l_cnt);
        let max_acc = if l_cnt == 1 { 32 } else { 16 };
        for (li, &(_, mut p2, mut p1, mut cur)) in lanes.iter().enumerate() {
            let acc = (acc_raw[li] as usize).clamp(1, max_acc);
            let mut toks = Vec::with_capacity(acc);
            for r in 0..acc {
                let t = obulk.u32_at((li * 16 + r) * 4);
                toks.push(t);
                p2 = p1;
                p1 = cur;
                cur = t;
            }
            results.push((toks, p2, p1));
        }
        Ok((results, gpu_ns))
    }

    /// Multi-slot depth-4 MTP speculative decode (`2 <= L <= 4` slots in 1 RPC) for NemoChonk.
    /// Each lane tuple is `(slot_id, prev2, prev1, anchor_tok)`.
    #[allow(clippy::type_complexity)]
    pub fn step_nc_mb_spec4(
        &mut self,
        lanes: &[(u32, u32, u32, u32)],
    ) -> Result<(Vec<(Vec<u32>, u32, u32)>, u64), String> {
        let l_cnt = lanes.len();
        if !(2..=4).contains(&l_cnt) {
            return Err(format!("invalid nc_mb_spec4 lane count {l_cnt}"));
        }
        let mut packed_slots = 0u32;
        for (li, &(sid, _, _, _)) in lanes.iter().enumerate() {
            packed_slots |= (sid & 0xFF) << (li * 8);
        }
        let mut dp = PayloadWriter::new();
        dp.u32(l_cnt as u32)
            .u32(inference::ipc::STEP_MODE_NC_MB_SPEC4)
            .u32(packed_slots);
        for &(_, _, _, anchor_tok) in lanes {
            dp.u32(anchor_tok);
        }
        let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated NcMbSpec4 reply".into());
        }
        let acc_raw = rp.u32_at(0).to_le_bytes();
        let gpu_ns = rp.u64_at(4);
        let obulk = ReplySlice(self.bulk_slice(64));
        let mut results = Vec::with_capacity(l_cnt);
        for (li, &(_, mut p2, mut p1, mut cur)) in lanes.iter().enumerate() {
            let acc = (acc_raw[li] as usize).clamp(1, 4);
            let mut toks = Vec::with_capacity(acc);
            for r in 0..acc {
                let t = obulk.u32_at((li * 4 + r) * 4);
                toks.push(t);
                p2 = p1;
                p1 = cur;
                cur = t;
            }
            results.push((toks, p2, p1));
        }
        Ok((results, gpu_ns))
    }

    /// Find the longest cached strict prefix of `tokens` with matching `loop_depth` and length <= `max_len`.
    pub fn find_prefix_match(
        &self,
        tokens: &[u32],
        loop_depth: u32,
        max_len: usize,
    ) -> Option<(u32, usize, u32, u32)> {
        let n_tok = tokens.len();
        let mut best: Option<(u32, usize, u32, u32)> = None;
        for (idx, slot) in self.prefix_slots.iter().enumerate() {
            if let Some(ent) = slot {
                let clen = ent.tokens.len();
                if ent.loop_depth == loop_depth
                    && clen > 0
                    && clen < n_tok
                    && clen <= max_len
                    && tokens.starts_with(&ent.tokens)
                    && best.is_none_or(|b| clen > b.1)
                {
                    best = Some((idx as u32, clen, ent.prev2, ent.prev1));
                }
            }
        }
        best
    }

    fn evict_vram_slot_rpc(&self, slot_idx: usize) -> Result<u32, String> {
        let mut p = PayloadWriter::new();
        p.u32(slot_idx as u32).u32(STEP_MODE_CACHE_EVICT);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10))?;
        Ok(ReplySlice(resp.payload_slice()).u32_or(0, 0))
    }

    /// Export GDDR7 prefix slot `slot_idx` into the host DDR5 RAM pool. When `evict_vram` is
    /// true, immediately releases the slot's GDDR7 KV blocks via `STEP_MODE_CACHE_EVICT`.
    pub fn park_vram_prefix_slot(&mut self, slot_idx: usize, evict_vram: bool) -> bool {
        if self.host_prefix_max_bytes == 0 {
            return false;
        }
        let Some(ent) = self.prefix_slots.get(slot_idx).and_then(|s| s.as_ref()) else {
            return false;
        };
        if ent.tokens.len() < HOST_PREFIX_MIN_TOKENS {
            return false;
        }
        let tokens = ent.tokens.clone();
        let loop_depth = ent.loop_depth;
        let prev2 = ent.prev2;
        let prev1 = ent.prev1;
        let last_used = ent.last_used;
        let hits = ent.hits;
        let is_system_prefix = ent.is_system_prefix;
        let is_post_decode = ent.is_post_decode;
        let hidraft_pages = ent.hidraft_pages.clone();

        // Avoid duplicate serialization if a clean DDR5 mirror (or strictly fresher linear
        // descendant of a single-use non-system turn) is already parked in DDR5.
        if refresh_ddr5_mirror_or_covered(
            &mut self.host_prefix_cache,
            &tokens,
            loop_depth,
            last_used,
            hits,
            is_system_prefix,
            is_post_decode,
        ) {
            if evict_vram {
                let _ = self.evict_vram_slot_rpc(slot_idx);
                self.prefix_slots[slot_idx] = None;
                return true;
            }
            return false;
        }

        let t0 = Instant::now();
        let mut mp = PayloadWriter::new();
        mp.u32(slot_idx as u32).u32(STEP_MODE_CACHE_EXPORT_META);
        let meta_resp = match self.rpc(MsgType::TokenStep, mp.as_slice(), Duration::from_secs(10)) {
            Ok(r) => r,
            Err(_) => {
                // Unikernel already evicted this slot under VRAM pressure.
                self.prefix_slots[slot_idx] = None;
                return false;
            }
        };
        let mrp = ReplySlice(meta_resp.payload_slice());
        if mrp.len() < 16 {
            return false;
        }
        let saved_pos = mrp.u32_at(0) as usize;
        let use_t1 = mrp.u32_at(4) != 0;
        let total_bytes = mrp.u64_at(8) as usize;
        if saved_pos != tokens.len() || total_bytes == 0 || total_bytes > self.host_prefix_max_bytes
        {
            return false;
        }

        const PARK_PING_PONG_CHUNK: usize = 7 * 1024 * 1024;
        let use_ping_pong = self.len >= BULK_OFFSET + 2 * PARK_PING_PONG_CHUNK;
        let chunk_cap = if use_ping_pong {
            PARK_PING_PONG_CHUNK
        } else {
            BULK_CHUNK_MAX
        };
        // Decoupled multi-segment zero-copy DDR5 park (`v0.22.0`): for Glimmer, store mutable
        // `[SWA | DF2]` (~98.6 MiB, always hits medium pre-faulted pool and recycles immediately on
        // supersede) separately from immutable `[start_pos..end_pos)` Global-KV `Arc` slabs
        // (chained up to `MAX_GLOBAL_SLABS = 8` — zero host flat-copy and zero +16K export cliff!).
        let seg_plan = if self.guest_engine == Some(EngineKind::Glimmer) {
            plan_glimmer_segmented_park(
                &self.host_prefix_cache,
                &tokens,
                loop_depth,
                use_t1,
                saved_pos,
                total_bytes,
                chunk_cap,
            )
        } else {
            None
        };
        self.drain_prefetched_park_buf();
        let (mut primary_buf, mut glb_buf, dma_ops, xfer_bytes, seg_anc_pos, seg_depth) =
            if let Some(ref plan) = seg_plan {
                let swa_df_need = plan.swa_bytes + plan.df_bytes;
                let s_buf = take_park_buf(&mut self.park_buf_pool, swa_df_need);
                let g_buf = if plan.glb_xfer_bytes > 0 {
                    take_park_buf(&mut self.park_buf_pool, plan.glb_xfer_bytes)
                } else {
                    Vec::new()
                };
                if plan.glb_xfer_bytes > PARK_MEDIUM_MAX_CAP {
                    self.park_high_water_bytes = self.park_high_water_bytes.max(plan.glb_xfer_bytes);
                }
                let anc = if plan.anc_pos > 0 { Some(plan.anc_pos) } else { None };
                let depth = plan.inherited_slabs.len() + usize::from(plan.glb_xfer_bytes > 0);
                (s_buf, g_buf, plan.dma_ops.clone(), plan.xfer_bytes, anc, depth)
            } else {
                let f_buf = take_park_buf(&mut self.park_buf_pool, total_bytes);
                if total_bytes > PARK_MEDIUM_MAX_CAP {
                    self.park_high_water_bytes = self.park_high_water_bytes.max(total_bytes);
                }
                let mut ops = Vec::with_capacity(total_bytes.div_ceil(chunk_cap));
                let mut off = 0usize;
                while off < total_bytes {
                    let len = (total_bytes - off).min(chunk_cap);
                    ops.push(GlimmerDmaOp { src_off: off, len, to_glb: false });
                    off += len;
                }
                (f_buf, Vec::new(), ops, total_bytes, None, 0)
            };
        self.maybe_prefetch_park_buf();
        let mut total_dma_ns = 0u64;

        let recycle_pair = |pool: &mut Vec<Vec<u8>>, a: Vec<u8>, b: Vec<u8>| {
            recycle_park_buf(pool, a);
            recycle_park_buf(pool, b);
        };

        if use_ping_pong {
            let mut dma_push_idx = 0usize;
            let mut in_flight: Option<(u64, usize, usize, bool)> = None;
            if let Some(&op0) = dma_ops.first() {
                let mut cp0 = PayloadWriter::new();
                cp0.u32(slot_idx as u32)
                    .u32(STEP_MODE_CACHE_EXPORT_CHUNK)
                    .u64(op0.src_off as u64)
                    .u32(op0.len as u32)
                    .u32(0);
                match self.push_req(MsgType::TokenStep, cp0.as_slice(), Duration::from_secs(30)) {
                    Ok(seq) => {
                        in_flight = Some((seq, 0usize, op0.len, op0.to_glb));
                        dma_push_idx = 1;
                    }
                    Err(e) => {
                        eprintln!("[park] VRAM->DDR5 export push failed slot={slot_idx}: {e}");
                        recycle_pair(&mut self.park_buf_pool, primary_buf, glb_buf);
                        return false;
                    }
                }
            }
            while let Some((seq, prev_bulk_off, prev_len, prev_to_glb)) = in_flight.take() {
                let resp = match self.wait_reply(MsgType::TokenStep, seq, Duration::from_secs(30)) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("[park] VRAM->DDR5 export chunk failed slot={slot_idx}: {e}");
                        recycle_pair(&mut self.park_buf_pool, primary_buf, glb_buf);
                        return false;
                    }
                };
                let rp = ReplySlice(resp.payload_slice());
                if rp.u32_or(0, 0) as usize != prev_len {
                    recycle_pair(&mut self.park_buf_pool, primary_buf, glb_buf);
                    return false;
                }
                total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                if let Some(&next_op) = dma_ops.get(dma_push_idx) {
                    let next_bulk_off = (dma_push_idx & 1) * PARK_PING_PONG_CHUNK;
                    let mut cp = PayloadWriter::new();
                    cp.u32(slot_idx as u32)
                        .u32(STEP_MODE_CACHE_EXPORT_CHUNK)
                        .u64(next_op.src_off as u64)
                        .u32(next_op.len as u32)
                        .u32(next_bulk_off as u32);
                    match self.push_req(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(30)) {
                        Ok(next_seq) => {
                            in_flight = Some((next_seq, next_bulk_off, next_op.len, next_op.to_glb));
                            dma_push_idx += 1;
                        }
                        Err(e) => {
                            eprintln!("[park] VRAM->DDR5 export push failed slot={slot_idx}: {e}");
                            recycle_pair(&mut self.park_buf_pool, primary_buf, glb_buf);
                            return false;
                        }
                    }
                }
                let src = self.bulk_slice_at(prev_bulk_off, prev_len);
                if prev_to_glb {
                    glb_buf.extend_from_slice(src);
                } else {
                    primary_buf.extend_from_slice(src);
                }
            }
        } else {
            for &op in &dma_ops {
                let mut cp = PayloadWriter::new();
                cp.u32(slot_idx as u32)
                    .u32(STEP_MODE_CACHE_EXPORT_CHUNK)
                    .u64(op.src_off as u64)
                    .u32(op.len as u32);
                let resp = match self.rpc(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(30)) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("[park] VRAM->DDR5 export chunk failed slot={slot_idx}: {e}");
                        recycle_pair(&mut self.park_buf_pool, primary_buf, glb_buf);
                        return false;
                    }
                };
                let rp = ReplySlice(resp.payload_slice());
                if rp.u32_or(0, 0) as usize != op.len {
                    recycle_pair(&mut self.park_buf_pool, primary_buf, glb_buf);
                    return false;
                }
                total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                let src = self.bulk_slice(op.len);
                if op.to_glb {
                    glb_buf.extend_from_slice(src);
                } else {
                    primary_buf.extend_from_slice(src);
                }
            }
        }
        if primary_buf.len().saturating_add(glb_buf.len()) != xfer_bytes {
            recycle_pair(&mut self.park_buf_pool, primary_buf, glb_buf);
            return false;
        }
        let parked_data = if let Some(plan) = seg_plan {
            let mut global_slabs = plan.inherited_slabs;
            if !glb_buf.is_empty() {
                global_slabs.push(GlobalSlab {
                    data: Arc::new(glb_buf),
                    end_pos: saved_pos,
                    layer_bytes: (saved_pos - plan.anc_pos) * plan.global_row_bytes,
                });
            }
            ParkedPrefixData::Segmented {
                swa_df: primary_buf,
                swa_bytes: plan.swa_bytes,
                df_bytes: plan.df_bytes,
                num_global_layers: plan.num_global_layers,
                global_row_bytes: plan.global_row_bytes,
                global_slabs,
                logical_len: total_bytes,
            }
        } else {
            ParkedPrefixData::flat(primary_buf)
        };

        let entry = ParkedPrefixEntry {
            tokens,
            loop_depth,
            prev2,
            prev1,
            use_t1,
            last_used,
            hits,
            is_system_prefix,
            is_post_decode,
            data: parked_data,
            hidraft_pages,
        };
        if !insert_host_cache_entry_with_vram(
            &mut self.host_prefix_cache,
            &mut self.host_prefix_bytes,
            self.host_prefix_max_bytes,
            &mut self.park_buf_pool,
            &self.prefix_slots,
            entry,
        ) {
            return false;
        }
        self.host_parks_total = self.host_parks_total.saturating_add(1);
        if evict_vram {
            let _ = self.evict_vram_slot_rpc(slot_idx);
            self.prefix_slots[slot_idx] = None;
        }
        if let Some(anc_pos) = seg_anc_pos {
            eprintln!(
                "[park] VRAM->DDR5 seg-delta slot={} tok={} (anc={}, slabs={}) xfer={:.1}/{:.1}MiB dma={:.1}ms wall={:.1}ms evict={} (ddr5={}/{:.1}MiB)",
                slot_idx,
                saved_pos,
                anc_pos,
                seg_depth,
                (xfer_bytes as f64) / (1024.0 * 1024.0),
                (total_bytes as f64) / (1024.0 * 1024.0),
                (total_dma_ns as f64) / 1e6,
                t0.elapsed().as_secs_f64() * 1e3,
                evict_vram,
                self.host_prefix_cache.len(),
                (self.host_prefix_bytes as f64) / (1024.0 * 1024.0),
            );
        } else {
            eprintln!(
                "[park] VRAM->DDR5 slot={} tok={} size={:.1}MiB dma={:.1}ms wall={:.1}ms evict={} (ddr5={}/{:.1}MiB)",
                slot_idx,
                saved_pos,
                (total_bytes as f64) / (1024.0 * 1024.0),
                (total_dma_ns as f64) / 1e6,
                t0.elapsed().as_secs_f64() * 1e3,
                evict_vram,
                self.host_prefix_cache.len(),
                (self.host_prefix_bytes as f64) / (1024.0 * 1024.0),
            );
        }
        true
    }

    /// Drain a completed background pre-faulted park buffer into `park_buf_pool` (non-blocking).
    fn drain_prefetched_park_buf(&mut self) {
        if let Some(rx) = &self.park_prefetch_rx {
            match rx.try_recv() {
                Ok(buf) => {
                    self.park_prefetch_rx = None;
                    recycle_park_buf(&mut self.park_buf_pool, buf);
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.park_prefetch_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
    }

    /// Keep up to 3 spare park buffers (1 small 24 MiB + 1 medium 104 MiB for Glimmer SWA+DF2 +
    /// 1 large >=160 MiB) pre-faulted asynchronously off the GPU scheduler thread so delta and
    /// cold VRAM->DDR5 parks hit zero 4 KiB page-fault stalls (`wall ≈ dma`) even after a 450 MiB
    /// deep cold park.
    fn maybe_prefetch_park_buf(&mut self) {
        self.drain_prefetched_park_buf();
        if self.host_prefix_max_bytes < 256 * 1024 * 1024
            || self.park_buf_pool.len() >= PARK_BUF_POOL_MAX
            || self.park_prefetch_rx.is_some()
        {
            return;
        }
        let has_small = self
            .park_buf_pool
            .iter()
            .any(|b| b.capacity() <= PARK_SMALL_MAX_CAP);
        let has_medium = self
            .park_buf_pool
            .iter()
            .any(|b| b.capacity() > PARK_SMALL_MAX_CAP && b.capacity() <= PARK_MEDIUM_MAX_CAP);
        let has_large = self
            .park_buf_pool
            .iter()
            .any(|b| b.capacity() > PARK_MEDIUM_MAX_CAP);
        let max_spare = (self.host_prefix_max_bytes / 4).min(512 * 1024 * 1024);
        let want = if !has_medium {
            PARK_MEDIUM_SPARE_BYTES
        } else if !has_small {
            PARK_SMALL_SPARE_BYTES
        } else if !has_large {
            self.park_high_water_bytes.clamp(160 * 1024 * 1024, max_spare)
        } else {
            return;
        };
        if self.host_prefix_bytes.saturating_add(want) > self.host_prefix_max_bytes {
            return;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.park_prefetch_rx = Some(rx);
        let _ = std::thread::Builder::new()
            .name("park-prefault".into())
            .spawn(move || {
                let buf = alloc_prefaulted_park_buf(want);
                let _ = tx.send(buf);
            });
    }

    /// Park one idle GDDR7 prefix slot to host DDR5 RAM when occupied VRAM slots exceed
    /// `park_keep_vram` and the oldest candidate has been idle for at least `park_idle_secs`.
    pub fn maybe_park_one_idle_prefix(&mut self) -> bool {
        if self.host_prefix_max_bytes == 0 || self.prefix_slots.is_empty() {
            return false;
        }
        let occupied = self.prefix_slots.iter().filter(|s| s.is_some()).count();
        if occupied <= self.park_keep_vram {
            return false;
        }
        let now = Instant::now();
        let mut best: Option<(usize, (u8, u64))> = None;
        for (idx, slot) in self.prefix_slots.iter().enumerate() {
            let Some(ent) = slot else {
                continue;
            };
            if ent.tokens.len() < HOST_PREFIX_MIN_TOKENS {
                continue;
            }
            let idle_secs = now.saturating_duration_since(ent.last_touch).as_secs();
            if idle_secs < self.park_idle_secs {
                continue;
            }
            // Keep reused shared system/tool prefixes hot in VRAM (arxiv:2612.00909),
            // and never proactively park a VRAM slot actively needed by a waiting request.
            if is_pinned_system_prefix(ent.is_system_prefix, ent.hits, idle_secs as f64)
                || self.queued_vram_rank.get(idx).copied().unwrap_or(0) > 0
            {
                continue;
            }
            let key = (u8::from(ent.hits > 0), ent.last_used);
            if best.is_none_or(|(_, bk)| key < bk) {
                best = Some((idx, key));
            }
        }
        let Some((slot_idx, _)) = best else {
            return false;
        };
        self.park_vram_prefix_slot(slot_idx, true)
    }

    /// Reload parked host-RAM entry `host_idx` into a GDDR7 prefix slot via CE DMA.
    fn promote_host_prefix_to_vram(
        &mut self,
        host_idx: usize,
    ) -> Option<(u32, usize, u32, u32, u64)> {
        if self.prefix_slots.is_empty() || host_idx >= self.host_prefix_cache.len() {
            return None;
        }
        let t_total = Instant::now();
        let entry = self.host_prefix_cache.swap_remove(host_idx);
        self.host_prefix_bytes = recompute_host_cache_bytes(&self.host_prefix_cache);

        // Overwrite a single-use unpinned linear ancestor in-place before evicting a peer session.
        let (target_idx, skip_park) = if let Some(anc_idx) = find_vram_linear_ancestor(
            &self.prefix_slots,
            &entry.tokens,
            entry.loop_depth,
            entry.is_post_decode,
        ) && self.queued_vram_rank.get(anc_idx).copied().unwrap_or(0) == 0
        {
            (anc_idx, true)
        } else {
            let clean_mask = self.vram_clean_mirror_mask();
            (
                pick_prefix_eviction_slot(
                    &self.prefix_slots,
                    Instant::now(),
                    &self.queued_vram_rank,
                    clean_mask,
                ),
                false,
            )
        };
        if !skip_park && self.prefix_slots[target_idx].is_some() {
            let _ = self.park_vram_prefix_slot(target_idx, false);
        }
        self.prefix_slots[target_idx] = None;
        let t_import = Instant::now();

        let tok_len = entry.tokens.len();
        let mut bp = PayloadWriter::new();
        bp.u32(target_idx as u32)
            .u32(STEP_MODE_CACHE_IMPORT_BEGIN)
            .u32(tok_len as u32)
            .u32(u32::from(entry.use_t1));
        let bresp = match self.rpc(MsgType::TokenStep, bp.as_slice(), Duration::from_secs(10)) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[park] DDR5->VRAM import begin failed slot={target_idx}: {e}");
                let _ = insert_host_cache_entry_with_vram(
                    &mut self.host_prefix_cache,
                    &mut self.host_prefix_bytes,
                    self.host_prefix_max_bytes,
                    &mut self.park_buf_pool,
                    &self.prefix_slots,
                    entry,
                );
                return None;
            }
        };
        let brp = ReplySlice(bresp.payload_slice());
        if brp.len() < 12 {
            let _ = self.evict_vram_slot_rpc(target_idx);
            let _ = insert_host_cache_entry_with_vram(
                &mut self.host_prefix_cache,
                &mut self.host_prefix_bytes,
                self.host_prefix_max_bytes,
                &mut self.park_buf_pool,
                &self.prefix_slots,
                entry,
            );
            return None;
        }
        let expected_total = brp.u64_at(0) as usize;
        let evicted_mask = brp.u32_at(8);
        for cid in 0..self.prefix_slots.len().min(32) {
            if (evicted_mask & (1u32 << cid)) != 0 {
                self.prefix_slots[cid] = None;
            }
        }
        if expected_total != entry.data.logical_len() {
            let _ = self.evict_vram_slot_rpc(target_idx);
            let _ = insert_host_cache_entry_with_vram(
                &mut self.host_prefix_cache,
                &mut self.host_prefix_bytes,
                self.host_prefix_max_bytes,
                &mut self.park_buf_pool,
                &self.prefix_slots,
                entry,
            );
            return None;
        }

        const IMPORT_PING_PONG_CHUNK: usize = 7 * 1024 * 1024;
        let use_ping_pong = self.len >= BULK_OFFSET + 2 * IMPORT_PING_PONG_CHUNK;
        let chunk_cap = if use_ping_pong {
            IMPORT_PING_PONG_CHUNK
        } else {
            BULK_CHUNK_MAX
        };
        let mut total_dma_ns = 0u64;
        let mut import_ok = true;
        if use_ping_pong {
            // Overlap host `DDR5 -> ivshmem` staging of chunk `k+1` with guest GPU CE DMA of chunk `k`.
            let mut off = 0usize;
            let mut idx = 0usize;
            let mut in_flight: Option<(u64, usize)> = None;
            while off < expected_total {
                let chunk = (expected_total - off).min(chunk_cap);
                let is_final = off + chunk == expected_total;
                let bulk_off = (idx & 1) * IMPORT_PING_PONG_CHUNK;
                entry.data.copy_range_into(off, self.bulk_mut_at(bulk_off, chunk));
                if let Some((prev_seq, prev_len)) = in_flight.take() {
                    match self.wait_reply(MsgType::TokenStep, prev_seq, Duration::from_secs(30)) {
                        Ok(r) => {
                            let rp = ReplySlice(r.payload_slice());
                            if rp.u32_or(0, 0) as usize != prev_len {
                                import_ok = false;
                                break;
                            }
                            total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                        }
                        Err(e) => {
                            eprintln!("[park] DDR5->VRAM import chunk failed slot={target_idx}: {e}");
                            import_ok = false;
                            break;
                        }
                    }
                }
                let mut cp = PayloadWriter::new();
                cp.u32(target_idx as u32)
                    .u32(STEP_MODE_CACHE_IMPORT_CHUNK)
                    .u64(off as u64)
                    .u32(chunk as u32)
                    .u32(u32::from(is_final))
                    .u32(bulk_off as u32);
                match self.push_req(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(30)) {
                    Ok(seq) => {
                        in_flight = Some((seq, chunk));
                        off += chunk;
                        idx += 1;
                    }
                    Err(e) => {
                        eprintln!("[park] DDR5->VRAM import push failed slot={target_idx}: {e}");
                        import_ok = false;
                        break;
                    }
                }
            }
            if let Some((last_seq, last_len)) = in_flight.take() {
                match self.wait_reply(MsgType::TokenStep, last_seq, Duration::from_secs(30)) {
                    Ok(r) => {
                        let rp = ReplySlice(r.payload_slice());
                        if rp.u32_or(0, 0) as usize != last_len {
                            import_ok = false;
                        } else {
                            total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                        }
                    }
                    Err(e) => {
                        eprintln!("[park] DDR5->VRAM import chunk failed slot={target_idx}: {e}");
                        import_ok = false;
                    }
                }
            }
        } else {
            let mut off = 0usize;
            while off < expected_total {
                let chunk = (expected_total - off).min(chunk_cap);
                let is_final = off + chunk == expected_total;
                entry.data.copy_range_into(off, self.bulk_mut(chunk));
                let mut cp = PayloadWriter::new();
                cp.u32(target_idx as u32)
                    .u32(STEP_MODE_CACHE_IMPORT_CHUNK)
                    .u64(off as u64)
                    .u32(chunk as u32)
                    .u32(u32::from(is_final));
                let resp = match self.rpc(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(30)) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("[park] DDR5->VRAM import chunk failed slot={target_idx}: {e}");
                        import_ok = false;
                        break;
                    }
                };
                let rp = ReplySlice(resp.payload_slice());
                if rp.u32_or(0, 0) as usize != chunk {
                    import_ok = false;
                    break;
                }
                total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                off += chunk;
            }
        }
        if !import_ok {
            let _ = self.evict_vram_slot_rpc(target_idx);
            let _ = insert_host_cache_entry_with_vram(
                &mut self.host_prefix_cache,
                &mut self.host_prefix_bytes,
                self.host_prefix_max_bytes,
                &mut self.park_buf_pool,
                &self.prefix_slots,
                entry,
            );
            return None;
        }

        let p2 = entry.prev2;
        let p1 = entry.prev1;
        let size_bytes = entry.data.logical_len();
        self.prefix_clock = self.prefix_clock.wrapping_add(1);
        self.prefix_slots[target_idx] = Some(PrefixEntry {
            tokens: entry.tokens.clone(),
            loop_depth: entry.loop_depth,
            prev2: p2,
            prev1: p1,
            last_used: self.prefix_clock,
            hits: entry.hits,
            last_touch: Instant::now(),
            is_system_prefix: entry.is_system_prefix,
            is_post_decode: entry.is_post_decode,
            hidraft_pages: entry.hidraft_pages.clone(),
        });
        // Keep a clean read-only mirror in DDR5 so future VRAM evictions of this prefix
        // skip the 220-450 ms VRAM->DDR5 export (zero-copy eviction).
        let mut mirror = entry;
        mirror.last_used = self.prefix_clock;
        mirror.hits = mirror.hits.saturating_add(1);
        let _ = insert_host_cache_entry_with_vram(
            &mut self.host_prefix_cache,
            &mut self.host_prefix_bytes,
            self.host_prefix_max_bytes,
            &mut self.park_buf_pool,
            &self.prefix_slots,
            mirror,
        );
        self.host_reloads_total = self.host_reloads_total.saturating_add(1);
        let import_wall_ns = t_import.elapsed().as_nanos() as u64;
        let total_wall_ns = t_total.elapsed().as_nanos() as u64;
        eprintln!(
            "[park] DDR5->VRAM slot={} tok={} size={:.1}MiB dma={:.1}ms wall={:.1}ms (ddr5={}/{:.1}MiB)",
            target_idx,
            tok_len,
            (size_bytes as f64) / (1024.0 * 1024.0),
            (total_dma_ns as f64) / 1e6,
            (import_wall_ns as f64) / 1e6,
            self.host_prefix_cache.len(),
            (self.host_prefix_bytes as f64) / (1024.0 * 1024.0),
        );
        Some((target_idx as u32, tok_len, p2, p1, total_wall_ns))
    }

    /// Read-only peek of the best strict prefix match across hot VRAM slots and host DDR5 RAM
    /// without mutating LRU state or promoting from DDR5 (used by ORAS admission scheduling).
    /// Record which VRAM prefix slots are the active restore target of requests waiting in the
    /// scheduler queue (`MARS`/`PARK`, arxiv:2604.26963, 2611.34584). Rank `1` = needed by the
    /// queue head (highest priority to keep hot), `2` = second waiting job, etc.; `0` = unreferenced.
    pub fn set_queued_vram_pins<'a, I>(&mut self, waiting: I)
    where
        I: IntoIterator<Item = (&'a [u32], u32, usize)>,
    {
        self.queued_vram_rank.fill(0);
        for (q_idx, (tokens, loop_depth, max_len)) in waiting.into_iter().enumerate() {
            let rank = (q_idx + 1).min(u16::MAX as usize) as u16;
            if let Some((slot_idx, vram_len, _, _)) =
                self.find_prefix_match(tokens, loop_depth, max_len)
            {
                let sidx = slot_idx as usize;
                if sidx < self.queued_vram_rank.len() {
                    let ddr5_beats = find_best_host_prefix_match(
                        &self.host_prefix_cache,
                        tokens,
                        loop_depth,
                        max_len,
                        vram_len,
                    )
                    .is_some();
                    if !ddr5_beats && self.queued_vram_rank[sidx] == 0 {
                        self.queued_vram_rank[sidx] = rank;
                    }
                }
            }
        }
    }

    fn vram_clean_mirror_mask(&self) -> u32 {
        let mut mask = 0u32;
        for (idx, slot) in self.prefix_slots.iter().enumerate().take(32) {
            if let Some(ent) = slot
                && has_clean_ddr5_mirror(&self.host_prefix_cache, ent)
            {
                mask |= 1u32 << idx;
            }
        }
        mask
    }

    pub fn peek_prefix_match_tier(
        &self,
        tokens: &[u32],
        loop_depth: u32,
        max_len: usize,
    ) -> PrefixMatchPeek {
        let vram_best = self.find_prefix_match(tokens, loop_depth, max_len);
        let vram_len = vram_best.map_or(0, |b| b.1);
        if let Some((_, host_len)) = find_best_host_prefix_match(
            &self.host_prefix_cache,
            tokens,
            loop_depth,
            max_len,
            vram_len,
        ) {
            PrefixMatchPeek { matched_len: host_len, in_vram: false, is_pinned_system: false }
        } else if let Some((slot_idx, len, _, _)) = vram_best {
            let now = Instant::now();
            let is_pinned_system = self
                .prefix_slots
                .get(slot_idx as usize)
                .and_then(|s| s.as_ref())
                .is_some_and(|ent| {
                    let idle_secs = now.saturating_duration_since(ent.last_touch).as_secs_f64();
                    is_pinned_system_prefix(ent.is_system_prefix, ent.hits, idle_secs)
                });
            PrefixMatchPeek { matched_len: len, in_vram: true, is_pinned_system }
        } else {
            PrefixMatchPeek { matched_len: 0, in_vram: false, is_pinned_system: false }
        }
    }

    /// Find the longest strict prefix match across hot GDDR7 slots and parked host DDR5 RAM.
    /// If DDR5 holds a strictly longer prefix match, transparently reloads it into GDDR7 and
    /// returns `(vram_slot_id, hit_len, prev2, prev1, promote_ns)`.
    pub fn find_or_promote_prefix_match(
        &mut self,
        tokens: &[u32],
        loop_depth: u32,
        max_len: usize,
    ) -> Option<(u32, usize, u32, u32, u64)> {
        let vram_best = self.find_prefix_match(tokens, loop_depth, max_len);
        let vram_len = vram_best.map_or(0, |b| b.1);
        if let Some((host_idx, _)) = find_best_host_prefix_match(
            &self.host_prefix_cache,
            tokens,
            loop_depth,
            max_len,
            vram_len,
        ) && let Some(promoted) = self.promote_host_prefix_to_vram(host_idx)
        {
            return Some(promoted);
        }
        vram_best.map(|(idx, len, p2, p1)| (idx, len, p2, p1, 0))
    }

    /// Emit a compact `[prefix-miss]` line (token indices and token IDs only, no user text)
    /// whenever a request leaves >= `PREFIX_MISS_DIAG_MIN_UNCACHED` uncached tokens so we can
    /// separate client mid-prompt mutations from cache eviction or tail-checkpoint divergence.
    pub fn log_prefix_miss_diag(&self, tokens: &[u32], loop_depth: u32, matched_len: usize) {
        let uncached = tokens.len().saturating_sub(matched_len);
        if uncached < PREFIX_MISS_DIAG_MIN_UNCACHED {
            return;
        }
        let vram_used = self.prefix_slots.iter().filter(|s| s.is_some()).count();
        let ddr5_mib = (self.host_prefix_bytes as f64) / (1024.0 * 1024.0);
        if let Some(d) = find_best_prefix_lcp(&self.prefix_slots, &self.host_prefix_cache, tokens, loop_depth) {
            let src = if d.in_ddr5 { "ddr5" } else { "vram" };
            let kind = if d.is_post_decode { "post" } else { "pre" };
            let tin = d.tok_in.map_or(-1i64, i64::from);
            let tca = d.tok_cache.map_or(-1i64, i64::from);
            eprintln!(
                "[prefix-miss] prompt={} matched={} uncached={} best_lcp={}/{} ({},{}) diff_at={} tok_in={} tok_cache={} vram={} ddr5={}/{:.0}MiB",
                tokens.len(),
                matched_len,
                uncached,
                d.lcp,
                d.entry_len,
                src,
                kind,
                d.lcp,
                tin,
                tca,
                vram_used,
                self.host_prefix_cache.len(),
                ddr5_mib,
            );
        } else {
            eprintln!(
                "[prefix-miss] prompt={} matched={} uncached={} best_lcp=0/0 (none) vram={} ddr5={}/{:.0}MiB",
                tokens.len(),
                matched_len,
                uncached,
                vram_used,
                self.host_prefix_cache.len(),
                ddr5_mib,
            );
        }
    }

    pub fn reset_active_slot(
        &mut self,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(), String> {
        let mut p = PayloadWriter::new();
        p.u32(slot_id)
            .u32(STEP_MODE_SLOT_RESET)
            .f32(sampling.temperature)
            .u64(seed)
            .u32(loop_depth)
            .sampling_extra(sampling);
        let _ = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10))?;
        let sid = (slot_id as usize).min(MAX_BATCH_SLOTS - 1);
        self.slot_pos[sid] = 0;
        self.hidraft_slots[sid].clear();
        Ok(())
    }

    pub fn restore_prefix_to_slot(
        &mut self,
        active_slot_id: u32,
        cache_slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(usize, u64), String> {
        let mut p = PayloadWriter::new();
        p.u32(active_slot_id)
            .u32(STEP_MODE_SLOT_CACHE_RESTORE)
            .u32(cache_slot_id)
            .f32(sampling.temperature)
            .u64(seed)
            .u32(loop_depth)
            .sampling_extra(sampling);
        let resp = match self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(30)) {
            Ok(r) => r,
            Err(e) => {
                if let Some(slot) = self.prefix_slots.get_mut(cache_slot_id as usize) {
                    *slot = None;
                }
                return Err(e);
            }
        };
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated SlotCacheRestore reply".into());
        }
        let restored_pos = rp.u32_at(0) as usize;
        let dma_ns = rp.u64_at(4);
        self.touch_prefix_slot(cache_slot_id as usize, true);
        let sid = (active_slot_id as usize).min(MAX_BATCH_SLOTS - 1);
        self.slot_pos[sid] = restored_pos;
        if let Some(Some(ent)) = self.prefix_slots.get(cache_slot_id as usize) {
            let pages = ent.hidraft_pages.clone();
            self.hidraft_slots[sid].restore_from(&pages);
        } else {
            self.hidraft_slots[sid].clear();
        }
        Ok((restored_pos, dma_ns))
    }

    /// Execute one simultaneous multi-slot forward + sample step across `1..=4` active slots.
    /// Each lane tuple is `(slot_id, prev2, prev1, cur_tok)`.
    pub fn step_multi_batch(
        &mut self,
        model: &MappedModel,
        lanes: &[(u32, u32, u32, u32)],
        use_t1: bool,
    ) -> Result<([u32; MAX_BATCH_SLOTS], u64), String> {
        let b = lanes.len();
        if b == 0 || b > MAX_BATCH_SLOTS {
            return Err(format!("invalid multi-batch size {b}"));
        }
        let pair_bytes = model.pair_bytes();
        {
            let bulk = self.bulk_mut(b * pair_bytes);
            for (bi, &(_sid, p2, p1, cur)) in lanes.iter().enumerate() {
                model.fill_token_pair(
                    p2,
                    p1,
                    cur,
                    &mut bulk[bi * pair_bytes..(bi + 1) * pair_bytes],
                );
            }
        }
        let mut p = PayloadWriter::new();
        p.u32(b as u32)
            .u32(STEP_MODE_MB_STEP)
            .u32(u32::from(use_t1));
        for &(sid, _, _, _) in lanes {
            p.u32(sid);
        }
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(60))?;
        let rp = ReplySlice(resp.payload_slice());
        let g_off = MAX_BATCH_SLOTS * 4;
        if rp.len() < g_off + 8 {
            return Err("truncated MbStep reply".into());
        }
        let mut out = [0u32; MAX_BATCH_SLOTS];
        for (bi, slot) in out.iter_mut().enumerate() {
            *slot = rp.u32_at(bi * 4);
        }
        let gpu_ns = rp.u64_at(g_off);
        for &(sid_u32, _, _, _) in lanes {
            let sid = (sid_u32 as usize).min(MAX_BATCH_SLOTS - 1);
            self.slot_pos[sid] += 1;
            if self.hidraft_enabled && model.has_dflash2() && self.slot_pos[sid] >= DF2_WINDOW as usize {
                self.hidraft_archive_completed(model, sid);
            }
        }
        Ok((out, gpu_ns))
    }

    #[inline]
    fn bulk_slice_at(&self, off: usize, len: usize) -> &[u8] {
        assert!(BULK_OFFSET + off + len <= self.len);
        unsafe { std::slice::from_raw_parts(self.base_ptr.add(BULK_OFFSET + off), len) }
    }

    #[inline]
    fn bulk_slice(&self, len: usize) -> &[u8] {
        self.bulk_slice_at(0, len)
    }

    #[inline]
    fn bulk_slice_mut(&mut self, len: usize) -> &mut [u8] {
        assert!(BULK_OFFSET + len <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.base_ptr.add(BULK_OFFSET), len) }
    }

    #[inline]
    pub fn pf_cap(&self) -> usize {
        self.pf_cap
    }

    /// Execute one Tensor Core `pf_large` chunk (`<= pf_cap` tokens) directly on active slot `slot_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_slot_pf_large(
        &mut self,
        model: &MappedModel,
        slot_id: u32,
        tokens: &[u32],
        eos_id: u32,
        mut prev2: u32,
        mut prev1: u32,
        skip_df: bool,
    ) -> Result<(u64, u32, u32), String> {
        let pair_bytes = model.pair_bytes();
        let batch_max = BULK_CHUNK_MAX / pair_bytes;
        let chunk = tokens.len();
        let t_stage = Instant::now();
        let mut staged = 0usize;
        while staged < chunk {
            let sub = (chunk - staged).min(batch_max);
            let triples = collect_ple_triples(
                &tokens[staged..staged + sub],
                eos_id,
                &mut prev2,
                &mut prev1,
            );
            {
                let bulk = self.bulk_mut(sub * pair_bytes);
                model.fill_token_pairs_par(&triples, bulk);
            }
            let mut sp = PayloadWriter::new();
            sp.u32(sub as u32)
                .u32(STEP_MODE_PF_STAGE)
                .u32(staged as u32);
            let _ = self.rpc(MsgType::TokenStep, sp.as_slice(), Duration::from_secs(30))?;
            staged += sub;
        }
        let stage_ms = t_stage.elapsed().as_secs_f64() * 1e3;
        let t_exec = Instant::now();
        let mut ep = PayloadWriter::new();
        ep.u32(chunk as u32)
            .u32(STEP_MODE_PF_EXEC)
            .u32(u32::from(skip_df))
            .u32(slot_id);
        let resp = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(120))?;
        let gpu_ns = ReplySlice(resp.payload_slice()).u64_or(0, 0);
        let wall_exec_ms = t_exec.elapsed().as_secs_f64() * 1e3;
        let gpu_ms = (gpu_ns as f64) * 1e-6;
        let tps = if gpu_ms > 0.0 {
            (chunk as f64) / (gpu_ms * 1e-3)
        } else {
            0.0
        };
        eprintln!(
            "[pf]   B={} stage={:.1}ms gpu={:.1}ms wall_exec={:.1}ms ({:.0} tok/s)",
            chunk, stage_ms, gpu_ms, wall_exec_ms, tps
        );
        let sid = (slot_id as usize).min(MAX_BATCH_SLOTS - 1);
        self.slot_pos[sid] += chunk;
        if !skip_df && self.hidraft_enabled && model.has_dflash2() {
            self.hidraft_archive_completed(model, sid);
        }
        Ok((gpu_ns, prev2, prev1))
    }

    /// Upload a pre-built (or empty to zero-clear) 32 KiB session-local DForkTree bigram/
    /// trigram PMI table (`arxiv:2611.12356`) for active Glimmer slot `slot_id` (`0..4`).
    pub fn upload_gl_pmi_table_bytes(&mut self, slot_id: u32, table: &[u8]) {
        if self.guest_engine != Some(EngineKind::Glimmer)
            || (slot_id as usize) >= inference::glimmer::DF_PMI_SLOTS
        {
            return;
        }
        let byte_len = if table.is_empty() { 0u32 } else { table.len() as u32 };
        if !table.is_empty() {
            let bulk = self.bulk_mut(table.len());
            bulk.copy_from_slice(table);
        }
        let mut p = PayloadWriter::new();
        p.u32(slot_id)
            .u32(inference::ipc::STEP_MODE_GL_PMI_UPLOAD)
            .u32(byte_len);
        let _ = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10));
    }

    /// Build and upload (or clear when `< 64` tokens) the 32 KiB session-local DForkTree PMI
    /// table for active Glimmer slot `slot_id` (`0..4`).
    pub fn upload_gl_pmi_table(
        &mut self,
        slot_id: u32,
        tokens: &[u32],
        tool_templates: &[Vec<u32>],
    ) {
        if self.guest_engine != Some(EngineKind::Glimmer)
            || (slot_id as usize) >= inference::glimmer::DF_PMI_SLOTS
        {
            return;
        }
        let table = build_session_pmi_table_with_templates(tokens, tool_templates);
        self.upload_gl_pmi_table_bytes(slot_id, &table);
    }

    /// Batched prefill directly on active slot `slot_id` (updates GDN, PLE, QSA KV, and DF2 rings).
    #[allow(clippy::too_many_arguments)]
    pub fn step_slot_prefill(
        &mut self,
        model: &MappedModel,
        slot_id: u32,
        tokens: &[u32],
        eos_id: u32,
        mut prev2: u32,
        mut prev1: u32,
        want_sample_last: bool,
    ) -> Result<(u32, u64, u32, u32), String> {
        let pair_bytes = model.pair_bytes();
        let batch_max = (4 * 1024 * 1024) / pair_bytes;
        let mut total_gpu_ns = 0u64;
        let mut sampled = 0u32;
        let mut i = 0usize;
        while i < tokens.len() {
            let n = (tokens.len() - i).min(batch_max);
            let is_last = want_sample_last && (i + n == tokens.len());
            let triples = collect_ple_triples(&tokens[i..i + n], eos_id, &mut prev2, &mut prev1);
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                model.fill_token_pairs_par(&triples, bulk);
            }
            let mut p = PayloadWriter::new();
            p.u32(n as u32)
                .u32(STEP_MODE_SLOT_PREFILL)
                .u32(slot_id)
                .u32(u32::from(is_last));
            let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() >= 12 {
                sampled = rp.u32_at(0);
                total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
            }
            let sid = (slot_id as usize).min(MAX_BATCH_SLOTS - 1);
            self.slot_pos[sid] += n;
            if self.hidraft_enabled && model.has_dflash2() && self.slot_pos[sid] >= DF2_WINDOW as usize {
                self.hidraft_archive_completed(model, sid);
            }
            i += n;
        }
        Ok((sampled, total_gpu_ns, prev2, prev1))
    }

    /// Execute one multi-slot batched DFlash2 draft + verify + commit round across `1..=MAX_BATCH_SLOTS` slots.
    /// Each lane tuple is `(slot_id, prev2, prev1, anchor_tok, eos_id)`.
    /// Uses `k_blk = 8` for `L <= 4` and `k_blk = 4` for `L = 5..=8` so `L * k_blk <= 32`!
    #[allow(clippy::type_complexity)]
    pub fn decode_mb_dflash2(
        &mut self,
        model: &MappedModel,
        lanes: &[(u32, u32, u32, u32, u32)],
        k_blk: usize,
        use_t1: bool,
    ) -> Result<(Vec<(Vec<u32>, u32, u32)>, u64), String> {
        let l_cnt = lanes.len();
        if l_cnt == 0 || l_cnt > MAX_BATCH_SLOTS {
            return Err(format!("invalid mb_dflash2 lane count {l_cnt}"));
        }
        let max_k: usize = if l_cnt <= 4 { 8 } else { 4 };
        let k_blk = k_blk.clamp(2, max_k);
        let emb_bytes = model.embed_bytes();
        let pair_bytes = model.pair_bytes();

        // 1. Batched DFlash2 draft across all L lanes (embeddings + anchors[MAX_BATCH_SLOTS] in bulk)
        let emb_total = l_cnt * emb_bytes;
        let anc_bytes = MAX_BATCH_SLOTS * 4;
        {
            let bulk = self.bulk_mut(emb_total + anc_bytes);
            for (li, &(_, _, _, anchor_tok, _)) in lanes.iter().enumerate() {
                model.fill_embed_only(
                    anchor_tok,
                    &mut bulk[li * emb_bytes..(li + 1) * emb_bytes],
                );
                let ao = emb_total + li * 4;
                bulk[ao..ao + 4].copy_from_slice(&anchor_tok.to_le_bytes());
            }
        }
        let mut packed_slots = 0u64;
        for (li, &(sid, _, _, _, _)) in lanes.iter().enumerate() {
            packed_slots |= ((sid & 0xFF) as u64) << (li * 8);
        }
        let mut dp = PayloadWriter::new();
        dp.u32(l_cnt as u32)
            .u32(STEP_MODE_MB_DF_DRAFT)
            .u32(k_blk as u32)
            .u64(packed_slots);
        let dresp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let drp = ReplySlice(dresp.payload_slice());
        if drp.len() < 8 {
            return Err("truncated MbDfDraft reply".into());
        }
        let dt_draft = drp.u64_at(0);
        let mut draft_ids = [[0u32; 7]; MAX_BATCH_SLOTS];
        let dids_len = MAX_BATCH_SLOTS * 7 * 4;
        {
            let obulk = ReplySlice(self.bulk_slice(dids_len));
            for (li, lane_dids) in draft_ids.iter_mut().enumerate().take(l_cnt) {
                for (d, slot) in lane_dids.iter_mut().enumerate().take(k_blk - 1) {
                    *slot = obulk.u32_at((li * 7 + d) * 4);
                }
            }
        }

        // 2. Build (L * k_blk) token pairs in parallel + append draft_ids[MAX_BATCH_SLOTS][7] right after pairs in bulk
        let pairs_len = l_cnt * k_blk * pair_bytes;
        let mut hist_after = [[(0u32, 0u32); 8]; MAX_BATCH_SLOTS];
        let mut triples = Vec::with_capacity(l_cnt * k_blk);
        for (li, &(_, mut p2, mut p1, anchor_tok, eos_id)) in lanes.iter().enumerate() {
            for t in 0..k_blk {
                let tok = if t == 0 { anchor_tok } else { draft_ids[li][t - 1] };
                triples.push((p2, p1, tok));
                (p2, p1) = advance_ple(p1, tok, eos_id);
                hist_after[li][t] = (p2, p1);
            }
        }
        {
            let bulk = self.bulk_mut(pairs_len + dids_len);
            model.fill_token_pairs_par(&triples, &mut bulk[..pairs_len]);
            for (li, lane_dids) in draft_ids.iter().enumerate() {
                for (d, &did) in lane_dids.iter().enumerate() {
                    let o = pairs_len + (li * 7 + d) * 4;
                    bulk[o..o + 4].copy_from_slice(&did.to_le_bytes());
                }
            }
        }

        // 3. Target batched verify + per-lane exact commit
        let mut vp = PayloadWriter::new();
        vp.u32(l_cnt as u32)
            .u32(STEP_MODE_MB_DF_VERIFY)
            .u32(k_blk as u32)
            .u64(packed_slots)
            .u32(u32::from(use_t1));
        let vresp = self.rpc(MsgType::TokenStep, vp.as_slice(), Duration::from_secs(30))?;
        let vrp = ReplySlice(vresp.payload_slice());
        let g_off = MAX_BATCH_SLOTS * 4;
        if vrp.len() < g_off + 8 {
            return Err("truncated MbDfVerify reply".into());
        }
        let dt_verify = vrp.u64_at(g_off);
        let toks_len = MAX_BATCH_SLOTS * 8 * 4;
        let hd_len = MAX_BATCH_SLOTS * 26 * 4;
        let (results, hidraft_sels) = {
            let obulk = ReplySlice(self.bulk_slice(toks_len + hd_len));
            let mut res = Vec::with_capacity(l_cnt);
            let mut hsels = [[0u32; 26]; MAX_BATCH_SLOTS];
            for li in 0..l_cnt {
                let acc = (vrp.u32_at(li * 4) as usize).clamp(1, k_blk);
                let mut toks = Vec::with_capacity(acc);
                for t in 0..acc {
                    toks.push(obulk.u32_at((li * 8 + t) * 4));
                }
                for i in 0..26 {
                    hsels[li][i] = obulk.u32_at(toks_len + (li * 26 + i) * 4);
                }
                let (np2, np1) = hist_after[li][acc - 1];
                res.push((toks, np2, np1));
            }
            (res, hsels)
        };
        for (li, &(sid_u32, _, _, _, _)) in lanes.iter().enumerate() {
            let sid = (sid_u32 as usize).min(MAX_BATCH_SLOTS - 1);
            self.slot_pos[sid] += results[li].0.len();
            if self.hidraft_enabled && model.has_dflash2() && self.slot_pos[sid] >= DF2_WINDOW as usize {
                self.hidraft_archive_completed(model, sid);
                self.hidraft_apply_selection(model, sid, &hidraft_sels[li]);
            }
        }
        Ok((results, dt_draft.saturating_add(dt_verify)))
    }

    /// Archive any newly completed 64-token DFlash2 pages from active slot `sid`'s GPU ring
    /// into Host DDR5 `self.hidraft_slots[sid].pages` (bounded to un-overwritten ring pages).
    fn hidraft_archive_completed(&mut self, model: &MappedModel, sid: usize) {
        let cur_pages = self.slot_pos[sid] / 64;
        let have = self.hidraft_slots[sid].pages.len();
        if cur_pages <= have {
            return;
        }
        let ring_pages = (DF2_RING_CAP / 64) as usize;
        if cur_pages - have > ring_pages {
            return;
        }
        if self.hidraft_slots[sid].installed_far_start != u32::MAX {
            let safe_from = (self.slot_pos[sid].saturating_sub(512) & !63) / 64;
            if have < safe_from {
                return;
            }
        }
        let page_bytes = model.hidraft_page_bytes();
        if page_bytes == 0 {
            return;
        }
        let max_per_rpc = ((12 * 1024 * 1024) / page_bytes).clamp(1, 32);
        let mut p = have;
        while p < cur_pages {
            let n = (cur_pages - p).min(max_per_rpc);
            let mut req = PayloadWriter::new();
            req.u32(sid as u32)
                .u32(STEP_MODE_HIDRAFT_EXPORT)
                .u32(p as u32)
                .u32(n as u32);
            let Ok(resp) = self.rpc(MsgType::TokenStep, req.as_slice(), Duration::from_secs(10)) else {
                break;
            };
            let rp = ReplySlice(resp.payload_slice());
            let written = rp.u32_or(0, 0) as usize;
            if written != n * page_bytes {
                break;
            }
            let copied: Vec<Arc<[u8]>> = {
                let bulk = self.bulk_slice(written);
                (0..n)
                    .map(|i| Arc::<[u8]>::from(&bulk[i * page_bytes..(i + 1) * page_bytes]))
                    .collect()
            };
            self.hidraft_slots[sid].pages.extend(copied);
            p += n;
        }
    }

    /// Apply target middle-layer top-24 far page selection to slot `sid`'s DFlash2 ring,
    /// uploading ONLY slots whose `(orig_page, dst_vpage)` changed since the previous round.
    fn hidraft_apply_selection(&mut self, model: &MappedModel, sid: usize, sel: &[u32; 26]) {
        let Some((far_start, target_slots, installs)) =
            plan_hidraft_installs(&self.hidraft_slots[sid], self.slot_pos[sid], sel)
        else {
            return;
        };
        if installs.is_empty() {
            return;
        }
        let page_bytes = model.hidraft_page_bytes();
        if page_bytes == 0 {
            return;
        }
        let max_per_rpc = ((12 * 1024 * 1024) / (page_bytes + 16)).clamp(1, 24);
        let mut idx = 0usize;
        let mut total_dma_ns = 0u64;
        while idx < installs.len() {
            let n = (installs.len() - idx).min(max_per_rpc);
            let hdr_bytes = n * 16;
            let total_bytes = hdr_bytes + n * page_bytes;
            {
                let page_refs: Vec<Arc<[u8]>> = installs[idx..idx + n]
                    .iter()
                    .map(|&(orig_page, _, _)| Arc::clone(&self.hidraft_slots[sid].pages[orig_page as usize]))
                    .collect();
                let bulk = self.bulk_mut(total_bytes);
                for (i, &(orig_page, dst_vpage, ring_page)) in
                    installs[idx..idx + n].iter().enumerate()
                {
                    let ho = i * 16;
                    bulk[ho..ho + 4].copy_from_slice(&orig_page.to_le_bytes());
                    bulk[ho + 4..ho + 8].copy_from_slice(&dst_vpage.to_le_bytes());
                    bulk[ho + 8..ho + 12].copy_from_slice(&ring_page.to_le_bytes());
                    bulk[ho + 12..ho + 16].copy_from_slice(&0u32.to_le_bytes());
                    let po = hdr_bytes + i * page_bytes;
                    bulk[po..po + page_bytes].copy_from_slice(&page_refs[i]);
                }
            }
            let mut req = PayloadWriter::new();
            req.u32(sid as u32)
                .u32(STEP_MODE_HIDRAFT_INSTALL)
                .u32(n as u32);
            match self.rpc(MsgType::TokenStep, req.as_slice(), Duration::from_secs(10)) {
                Ok(resp) => {
                    total_dma_ns =
                        total_dma_ns.saturating_add(ReplySlice(resp.payload_slice()).u64_or(0, 0));
                }
                Err(_) => return,
            }
            idx += n;
        }
        self.hidraft_slots[sid].installed_far_start = far_start;
        self.hidraft_slots[sid].installed_slots = target_slots;
        self.hidraft_installs_total = self.hidraft_installs_total.saturating_add(1);
        self.hidraft_pages_installed_total = self
            .hidraft_pages_installed_total
            .saturating_add(installs.len() as u64);
        if self.hidraft_installs_total <= 8 || (self.hidraft_installs_total & 31) == 0 {
            eprintln!(
                "[hidraft] slot={} pos={} far_start={} installed={}/24 pages (total_rounds={} total_pages={} dma={:.2}ms sel={:?})",
                sid,
                self.slot_pos[sid],
                far_start,
                installs.len(),
                self.hidraft_installs_total,
                self.hidraft_pages_installed_total,
                (total_dma_ns as f64) / 1e6,
                &target_slots[..8],
            );
        }
    }
}

/// Protected prefix slots idle longer than this (30 min) drop back to the probation tier
/// so dead sessions cannot pin GDDR7 slots indefinitely.
const PREFIX_PROTECTED_STALE_SECS: f64 = 1800.0;

/// Reused shared system/tool prefixes stay pinned above single-session tails for up to 4 hours
/// (arxiv:2612.00909: keeping the shared prefix out of eviction costs zero extra memory per
/// session and prevents tool-documentation loss / cold prefill across sessions).
const PREFIX_SYSTEM_PIN_STALE_SECS: f64 = 14_400.0;

#[inline]
fn is_pinned_system_prefix(is_system_prefix: bool, hits: u64, idle_secs: f64) -> bool {
    is_system_prefix && hits >= 1 && idle_secs < PREFIX_SYSTEM_PIN_STALE_SECS
}

/// Select which prefix-cache slot to fill or evict (arxiv:2609.28870 + arxiv:2612.00909).
///
/// 1. Any empty slot (`None`) is returned immediately.
/// 2. Three-tier quick demotion:
///    - Tier 0 (probation): one-hit (`hits == 0`) or stale prefixes (`idle >= 30 min`, or
///      `>= 4 h` for shared system prefixes).
///    - Tier 1 (active session): reused single-session prefixes (`hits > 0 && idle < 30 min`).
///    - Tier 2 (pinned shared system prefix): reused system+tools boundary checkpoints
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GlimmerDmaOp {
    src_off: usize,
    len: usize,
    to_glb: bool,
}

struct GlimmerSegmentedParkPlan {
    inherited_slabs: Vec<GlobalSlab>,
    anc_pos: usize,
    swa_bytes: usize,
    df_bytes: usize,
    num_global_layers: usize,
    global_row_bytes: usize,
    glb_xfer_bytes: usize,
    dma_ops: Vec<GlimmerDmaOp>,
    xfer_bytes: usize,
}

/// Build a decoupled multi-segment zero-copy export plan for a Glimmer VRAM prefix slot.
/// Chains onto the longest matching `Segmented` ancestor (`anc_pos >= 4096`, `slabs < MAX_GLOBAL_SLABS`),
/// DMAing only `SWA + 13 x Global[anc_pos..saved_pos) + DF2`; cold parks or depth-8 rebases start a
/// fresh single-slab `[0..saved_pos)` segment while keeping `SWA+DF2` decoupled for zero-waste recycling.
fn plan_glimmer_segmented_park(
    cache: &[ParkedPrefixEntry],
    tokens: &[u32],
    loop_depth: u32,
    use_t1: bool,
    saved_pos: usize,
    total_bytes: usize,
    chunk_cap: usize,
) -> Option<GlimmerSegmentedParkPlan> {
    plan_glimmer_segmented_park_with_geom(
        cache,
        tokens,
        loop_depth,
        use_t1,
        saved_pos,
        total_bytes,
        chunk_cap,
        inference::glimmer::SWA_SLOT_KV_BYTES as usize,
        inference::glimmer::NUM_GLOBAL_LAYERS,
        inference::glimmer::GLOBAL_KV_ROW_BYTES,
        4_096,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_glimmer_segmented_park_with_geom(
    cache: &[ParkedPrefixEntry],
    tokens: &[u32],
    loop_depth: u32,
    use_t1: bool,
    saved_pos: usize,
    total_bytes: usize,
    chunk_cap: usize,
    swa_bytes: usize,
    num_global_layers: usize,
    global_row_bytes: usize,
    min_anc_tokens: usize,
) -> Option<GlimmerSegmentedParkPlan> {
    if chunk_cap == 0 || saved_pos == 0 || tokens.len() != saved_pos {
        return None;
    }
    let new_glb_layer = saved_pos.checked_mul(global_row_bytes)?;
    let new_glb_total = num_global_layers.checked_mul(new_glb_layer)?;
    let df_bytes = total_bytes.checked_sub(swa_bytes.checked_add(new_glb_total)?)?;

    let mut best: Option<(Vec<GlobalSlab>, usize)> = None;
    for ent in cache {
        if ent.loop_depth != loop_depth || ent.use_t1 != use_t1 {
            continue;
        }
        let ParkedPrefixData::Segmented {
            swa_bytes: es,
            df_bytes: edf,
            num_global_layers: eng,
            global_row_bytes: erow,
            global_slabs,
            ..
        } = &ent.data
        else {
            continue;
        };
        let anc_pos = ent.tokens.len();
        if *es != swa_bytes
            || *edf != df_bytes
            || *eng != num_global_layers
            || *erow != global_row_bytes
            || global_slabs.is_empty()
            || global_slabs.len() >= MAX_GLOBAL_SLABS
            || global_slabs.last().is_none_or(|s| s.end_pos != anc_pos)
            || anc_pos < min_anc_tokens
            || anc_pos >= saved_pos
            || tokens[..anc_pos] != ent.tokens[..anc_pos]
        {
            continue;
        }
        if best.as_ref().is_none_or(|(_, bp)| anc_pos > *bp) {
            best = Some((global_slabs.clone(), anc_pos));
        }
    }
    let (inherited_slabs, anc_pos) = best.unwrap_or_else(|| (Vec::new(), 0));
    let old_glb_layer = anc_pos * global_row_bytes;
    let delta_glb_layer = new_glb_layer - old_glb_layer;
    let glb_xfer_bytes = num_global_layers * delta_glb_layer;

    let mut dma_ops = Vec::with_capacity(
        swa_bytes.div_ceil(chunk_cap) + num_global_layers * delta_glb_layer.div_ceil(chunk_cap) + 8,
    );
    let mut xfer_bytes = 0usize;
    let push_dma = |ops: &mut Vec<GlimmerDmaOp>,
                    xfer: &mut usize,
                    mut off: usize,
                    mut rem: usize,
                    to_glb: bool| {
        while rem > 0 {
            let take = rem.min(chunk_cap);
            ops.push(GlimmerDmaOp { src_off: off, len: take, to_glb });
            *xfer += take;
            off += take;
            rem -= take;
        }
    };
    push_dma(&mut dma_ops, &mut xfer_bytes, 0, swa_bytes, false);
    if delta_glb_layer > 0 {
        for g in 0..num_global_layers {
            let delta_off = swa_bytes + g * new_glb_layer + old_glb_layer;
            push_dma(&mut dma_ops, &mut xfer_bytes, delta_off, delta_glb_layer, true);
        }
    }
    if df_bytes > 0 {
        push_dma(&mut dma_ops, &mut xfer_bytes, swa_bytes + new_glb_total, df_bytes, false);
    }
    Some(GlimmerSegmentedParkPlan {
        inherited_slabs,
        anc_pos,
        swa_bytes,
        df_bytes,
        num_global_layers,
        global_row_bytes,
        glb_xfer_bytes,
        dma_ops,
        xfer_bytes,
    })
}

fn plan_prefix_checkpoints_with_cap(
    has_slots: bool,
    prefix_max_seq: usize,
    cur_pos: usize,
    n_tok: usize,
    split_points: &[usize],
    min_prompt_len: usize,
) -> Vec<usize> {
    if !has_slots || n_tok < min_prompt_len {
        return Vec::new();
    }
    let cp_cap = n_tok.saturating_sub(1).min(prefix_max_seq);
    if cp_cap <= cur_pos {
        return Vec::new();
    }
    let mut cps: Vec<usize> = Vec::new();
    for &sp in split_points {
        // Only split at intermediate checkpoints when both halves are substantial,
        // EXCEPT always checkpoint system/agent prefixes (`sp >= 512`) even when
        // the trailing user turn is short so follow-up requests get instant
        // prefix-cache hits instead of full re-prefill.
        if sp >= 64
            && sp >= cur_pos.saturating_add(512)
            && (cp_cap >= sp.saturating_add(256) || (sp >= 512 && cp_cap > sp))
        {
            cps.push(sp);
        }
    }
    if cp_cap >= min_prompt_len
        && cp_cap > cur_pos
        && (cur_pos == 0 || cp_cap.saturating_sub(cur_pos) >= PREFIX_INTERMEDIATE_MIN_DELTA)
    {
        cps.push(cp_cap);
    }
    cps.sort_unstable();
    cps.dedup();
    cps
}

/// Build a 32 KiB L1-cached session-local bigram/trigram PMI hash table (`DForkTree`,
/// `arxiv:2611.12356` §4.1–4.2) from `tokens` (and optional `tool_templates`).
/// Uses head-2K + tail-14K windowing on >16K contexts so system/tool schemas stay indexed,
/// boosts `tool_templates` n-grams, and ranks candidates by mutual-information mass `cnt * q8`.
/// Returns an empty `Vec` for short prompts (`< 64` tokens with no tool templates) to zero-reset.
#[cfg(test)]
pub fn build_session_pmi_table(prompt_tokens: &[u32]) -> Vec<u8> {
    build_session_pmi_table_with_templates(prompt_tokens, &[])
}

pub fn build_session_pmi_table_with_templates(
    tokens: &[u32],
    tool_templates: &[Vec<u32>],
) -> Vec<u8> {
    use inference::glimmer::{
        DF_PMI_ENTRIES, DF_PMI_SLOT_BYTES, df_pmi_bigram_key, df_pmi_mix64, df_pmi_pack_entry,
        df_pmi_trigram_key,
    };
    use std::collections::HashMap;

    const MIN_TOKENS: usize = 64;
    const WINDOW: usize = 16_384;
    const HEAD_WINDOW: usize = 2_048;
    const TAIL_WINDOW: usize = WINDOW - HEAD_WINDOW; // 14_336
    const MAX_INSERT: usize = 2_800; // <= 68% load factor on 4,096 entries (2-probe same cache line)
    if tokens.len() < MIN_TOKENS && tool_templates.is_empty() {
        return Vec::new();
    }
    let spans: [&[u32]; 2] = if tokens.len() > WINDOW {
        [&tokens[..HEAD_WINDOW], &tokens[tokens.len() - TAIL_WINDOW..]]
    } else {
        [tokens, &[]]
    };
    let span_len = spans[0].len() + spans[1].len();
    let tpl_len: usize = tool_templates.iter().map(Vec::len).sum();
    let total_n = span_len.saturating_add(tpl_len.saturating_mul(2));
    if total_n < 4 {
        return Vec::new();
    }
    let n = total_n as f32;
    let mut c1: HashMap<u32, u32> = HashMap::with_capacity(span_len.min(4096));
    let mut c2: HashMap<u64, u32> = HashMap::with_capacity(span_len.min(8192));
    let mut c3: HashMap<u64, u32> = HashMap::with_capacity(span_len.min(8192));
    let mut observe_span = |slice: &[u32], weight: u32| {
        for i in 0..slice.len() {
            let t = slice[i];
            *c1.entry(t).or_insert(0) += weight;
            if i >= 1 {
                let k2 = df_pmi_bigram_key(slice[i - 1], t);
                *c2.entry(k2).or_insert(0) += weight;
            }
            if i >= 2 {
                let k3 = df_pmi_trigram_key(slice[i - 2], slice[i - 1], t);
                *c3.entry(k3).or_insert(0) += weight;
            }
        }
    };
    for sp in spans {
        if !sp.is_empty() {
            observe_span(sp, 1);
        }
    }
    // Count tool-call syntax templates with weight 2 so out-of-window tool tags/params clear cnt >= 2.
    for tpl in tool_templates {
        if tpl.len() >= 2 {
            observe_span(tpl, 2);
        }
    }
    // Require cnt >= 2 for both bigrams and trigrams so single-occurrence prompt n-grams do not
    // add spurious bias on short prompts (e.g. nothink-55), and rank by MI mass (`cnt * q8`) so
    // rare high-PMI domain identifiers outrank frequent low-PMI stopwords under `MAX_INSERT`.
    let mut cands: Vec<(u64, u16, u64)> = Vec::with_capacity(c2.len().min(4096) + c3.len().min(4096));
    for (&k2, &cnt) in &c2 {
        if cnt < 2 {
            continue;
        }
        let b = ((k2 >> 20) & 0xF_FFFF) as u32;
        let c = (k2 & 0xF_FFFF) as u32;
        let cb = c1.get(&b).copied().unwrap_or(cnt) as f32;
        let cc = c1.get(&c).copied().unwrap_or(cnt) as f32;
        let p_cond = (cnt as f32 + 0.5) / (cb + 8.0);
        let p_uni = (cc + 1.0) / (n + 16.0);
        let pmi = (p_cond / p_uni).ln();
        if pmi >= 0.25 {
            let q8 = ((pmi.min(2.5) * 256.0 + 0.5) as u16).max(1);
            let mi_mass = (cnt as u64).saturating_mul(q8 as u64);
            cands.push((mi_mass, q8, k2));
        }
    }
    for (&k3, &cnt) in &c3 {
        if cnt < 2 {
            continue;
        }
        let a = ((k3 >> 40) & 0xF_FFFF) as u32;
        let b = ((k3 >> 20) & 0xF_FFFF) as u32;
        let c = (k3 & 0xF_FFFF) as u32;
        let cab = c2.get(&df_pmi_bigram_key(a, b)).copied().unwrap_or(cnt) as f32;
        let cc = c1.get(&c).copied().unwrap_or(cnt) as f32;
        let p_cond = (cnt as f32 + 0.5) / (cab + 4.0);
        let p_uni = (cc + 1.0) / (n + 16.0);
        let pmi = (p_cond / p_uni).ln();
        if pmi >= 0.25 {
            let q8 = ((pmi.min(3.0) * 256.0 + 0.5) as u16).max(1);
            // Weight trigrams 2x at equal MI mass so context-specific 3-grams win ties.
            let mi_mass = (cnt as u64).saturating_mul(2).saturating_mul(q8 as u64);
            cands.push((mi_mass, q8, k3));
        }
    }
    cands.sort_unstable_by(|x, y| y.0.cmp(&x.0).then_with(|| y.1.cmp(&x.1)));
    let mut table = vec![0u64; DF_PMI_ENTRIES];
    let mut inserted = 0usize;
    let mask = DF_PMI_ENTRIES - 1;
    for &(_, q8, key) in cands.iter() {
        if inserted >= MAX_INSERT {
            break;
        }
        let h = df_pmi_mix64(key);
        let idx0 = (h as usize) & mask;
        let idx1 = (idx0 + 1) & mask;
        let entry = df_pmi_pack_entry(h, q8);
        if table[idx0] == 0 {
            table[idx0] = entry;
            inserted += 1;
        } else if table[idx1] == 0 {
            table[idx1] = entry;
            inserted += 1;
        }
    }
    let mut out = Vec::with_capacity(DF_PMI_SLOT_BYTES);
    for e in table {
        out.extend_from_slice(&e.to_le_bytes());
    }
    out
}

/// Minimum extra tokens a post-decode completion must add over a resident VRAM ancestor before
/// it is allowed to evict another session's VRAM prefix slot to host DDR5.
const POST_DECODE_MIN_EVICT_GAIN_TOKENS: usize = 512;

/// When `is_post_decode` is true and every VRAM prefix slot is occupied, check whether an
/// existing VRAM slot already holds a clean prefix ancestor within `< 512` tokens.
/// Skipping the redundant save prevents short turns (`<= 192` tok) from evicting another
/// waiting agent's multi-10K VRAM prefix to DDR5 (200 ms park + 200 ms reload).
fn find_short_vram_ancestor_for_post_decode(
    slots: &[Option<PrefixEntry>],
    tokens: &[u32],
    loop_depth: u32,
    is_post_decode: bool,
) -> Option<usize> {
    if !is_post_decode || slots.iter().any(|s| s.is_none()) {
        return None;
    }
    let mut best: Option<(usize, usize)> = None;
    for (idx, slot) in slots.iter().enumerate() {
        let Some(ent) = slot else {
            continue;
        };
        let clen = ent.tokens.len();
        if ent.loop_depth == loop_depth
            && tokens.len() >= clen
            && tokens.len() - clen < POST_DECODE_MIN_EVICT_GAIN_TOKENS
            && tokens.starts_with(&ent.tokens)
            && best.is_none_or(|(_, blen)| clen > blen)
        {
            best = Some((idx, clen));
        }
    }
    best.map(|(idx, _)| idx)
}

fn has_clean_ddr5_mirror(cache: &[ParkedPrefixEntry], ent: &PrefixEntry) -> bool {
    cache
        .iter()
        .any(|e| e.loop_depth == ent.loop_depth && e.tokens.as_slice() == ent.tokens.as_slice())
}

///      (`is_system_prefix && hits >= 1 && idle < 4 h`), never evicted ahead of Tier 0/1.
///      Tier 3 (`queued_rank[idx] > 0`, MARS/PARK arxiv:2604.26963, 2611.34584): VRAM prefix
///      actively needed by a request waiting in the scheduler queue — never evicted ahead of
///      Tier 0/1/2; when all slots are Tier 3, evict the furthest-back queued rank first.
/// 3. Within a tier (0..=2), eviction minimizes compute-aware reuse value:
///    `score = (1 + hits) * tokens * (1 + tokens / 16384.0) * dirty_weight / idle_secs`,
///    weighting deeper prefixes super-linearly and dirty (unmirrored) Tier 0/1 slots 2.0x to
///    reflect their synchronous VRAM->DDR5 PCIe export cost (vs 0 ms for clean-mirrored slots).
fn pick_prefix_eviction_slot(
    slots: &[Option<PrefixEntry>],
    now: Instant,
    queued_rank: &[u16],
    clean_mirror_mask: u32,
) -> usize {
    let mut target_idx = 0usize;
    let mut best_tier = u8::MAX;
    let mut best_q_rank = 0u16;
    let mut best_score = f64::INFINITY;
    let mut best_lru = u64::MAX;
    for (idx, slot) in slots.iter().enumerate() {
        let Some(ent) = slot else {
            return idx;
        };
        let idle_secs = now.saturating_duration_since(ent.last_touch).as_secs_f64().max(1.0);
        let q_rank = queued_rank.get(idx).copied().unwrap_or(0);
        let tier = if q_rank > 0 {
            3u8
        } else if is_pinned_system_prefix(ent.is_system_prefix, ent.hits, idle_secs) {
            2u8
        } else if ent.hits > 0 && idle_secs < PREFIX_PROTECTED_STALE_SECS {
            1u8
        } else {
            0u8
        };
        let tok = ent.tokens.len() as f64;
        let mut depth_cost = tok * (1.0 + tok / 16384.0);
        // Premix (arXiv:2612.17776 §3): discount non-system VRAM ancestors shadowed by a live
        // strict descendant in VRAM (requests resume from the descendant, not the ancestor).
        if !ent.is_system_prefix {
            let shadowed_in_vram = slots.iter().enumerate().any(|(other_idx, other_slot)| {
                other_idx != idx
                    && other_slot.as_ref().is_some_and(|other| {
                        other.loop_depth == ent.loop_depth
                            && (!other.is_post_decode || ent.is_post_decode)
                            && other.tokens.len() > ent.tokens.len()
                            && other.tokens.starts_with(&ent.tokens)
                    })
            });
            if shadowed_in_vram {
                depth_cost *= 0.25;
            }
        }
        let is_clean = idx < 32 && (clean_mirror_mask & (1u32 << idx)) != 0;
        let dirty_weight = if tier <= 1 && !is_clean { 2.0 } else { 1.0 };
        let score = ((1u64.saturating_add(ent.hits)) as f64) * depth_cost * dirty_weight / idle_secs;
        let is_better = tier < best_tier
            || (tier == best_tier
                && if tier == 3 {
                    q_rank > best_q_rank
                        || (q_rank == best_q_rank
                            && (score < best_score
                                || (score == best_score && ent.last_used < best_lru)))
                } else {
                    score < best_score || (score == best_score && ent.last_used < best_lru)
                });
        if is_better {
            best_tier = tier;
            best_q_rank = q_rank;
            best_score = score;
            best_lru = ent.last_used;
            target_idx = idx;
        }
    }
    target_idx
}

/// Premix (arXiv:2612.17776 Alg. 1): net TTFT saved (ms) on GA102 (RTX 3090, ~1.27 tok/ms
/// prefill, ~1.5 MiB/ms DDR5->VRAM CE DMA) by promoting a DDR5 prefix of `host_len` tokens
/// (`data_bytes`) over an existing `vram_len` hit instead of prefilling the delta.
fn host_promotion_net_gain_ms(vram_len: usize, host_len: usize, data_bytes: usize) -> f64 {
    let delta_tok = host_len.saturating_sub(vram_len);
    if delta_tok == 0 {
        return -1.0;
    }
    let prefill_saved_ms = (delta_tok as f64) * (1.0 + (host_len as f64) / 32_768.0) / 1.27;
    let fixed_ms = if data_bytes >= 1024 * 1024 { 6.0 } else { 0.0 };
    let dma_ms = fixed_ms + (data_bytes as f64) / (1.5 * 1024.0 * 1024.0);
    prefill_saved_ms - dma_ms
}

/// Find the best strict prefix match in the host DDR5 pool strictly exceeding `min_len` whose
/// incremental prefill savings exceed the estimated CE DMA reload cost (Premix Alg. 1).
fn find_best_host_prefix_match(
    cache: &[ParkedPrefixEntry],
    tokens: &[u32],
    loop_depth: u32,
    max_len: usize,
    min_len: usize,
) -> Option<(usize, usize)> {
    let limit = tokens.len().min(max_len);
    let mut best: Option<(usize, usize, f64)> = None;
    for (idx, ent) in cache.iter().enumerate() {
        let clen = ent.tokens.len();
        if ent.loop_depth == loop_depth
            && clen > min_len
            && clen < limit
            && tokens[..clen] == ent.tokens[..clen]
        {
            let net_gain_ms = host_promotion_net_gain_ms(min_len, clen, ent.data.logical_len());
            if min_len > 0 && net_gain_ms <= 0.0 {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, blen, bgain)) => {
                    net_gain_ms > bgain || ((net_gain_ms - bgain).abs() < 1e-6 && clen > blen)
                }
            };
            if better {
                best = Some((idx, clen, net_gain_ms));
            }
        }
    }
    best.map(|(idx, len, _)| (idx, len))
}

/// Compute the longest common prefix across all VRAM and DDR5 entries of matching `loop_depth`,
/// even when the entry is longer than the common prefix (near-miss divergence diagnostic).
fn find_best_prefix_lcp(
    vram_slots: &[Option<PrefixEntry>],
    ddr5_cache: &[ParkedPrefixEntry],
    tokens: &[u32],
    loop_depth: u32,
) -> Option<PrefixLcpDiag> {
    let mut best: Option<PrefixLcpDiag> = None;
    let mut consider = |ent_toks: &[u32], in_ddr5: bool, is_post_decode: bool| {
        let lcp = tokens
            .iter()
            .zip(ent_toks.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let cand = PrefixLcpDiag {
            lcp,
            entry_len: ent_toks.len(),
            in_ddr5,
            is_post_decode,
            tok_in: tokens.get(lcp).copied(),
            tok_cache: ent_toks.get(lcp).copied(),
        };
        let better = match best {
            None => true,
            Some(cur) => {
                cand.lcp > cur.lcp
                    || (cand.lcp == cur.lcp && cand.entry_len < cur.entry_len)
            }
        };
        if better {
            best = Some(cand);
        }
    };
    for ent in vram_slots.iter().flatten() {
        if ent.loop_depth == loop_depth {
            consider(&ent.tokens, false, ent.is_post_decode);
        }
    }
    for ent in ddr5_cache {
        if ent.loop_depth == loop_depth {
            consider(&ent.tokens, true, ent.is_post_decode);
        }
    }
    best
}

/// Find the longest single-use linear ancestor in VRAM that belongs to the same long session
/// (`len >= PREFIX_INPLACE_MIN_TOKENS`, `hits <= 1`, delta `<= PREFIX_SUPERSEDE_MAX_DELTA`).
/// Updating this slot in-place avoids spilling obsolete earlier turns to DDR5.
/// Post-decode completions (`is_post_decode == true`) never supersede pre-decode checkpoints so
/// clients that strip thinking tokens still hit the clean `prompt - 1` checkpoint on the next turn.
fn find_vram_linear_ancestor(
    slots: &[Option<PrefixEntry>],
    tokens: &[u32],
    loop_depth: u32,
    is_post_decode: bool,
) -> Option<usize> {
    let mut best: Option<(usize, usize)> = None;
    for (idx, slot) in slots.iter().enumerate() {
        let Some(ent) = slot else {
            continue;
        };
        if is_post_decode && !ent.is_post_decode {
            continue;
        }
        let clen = ent.tokens.len();
        if ent.loop_depth == loop_depth
            && !ent.is_system_prefix
            && clen >= PREFIX_INPLACE_MIN_TOKENS
            && ent.hits <= 1
            && tokens.len() > clen
            && tokens.len() - clen <= PREFIX_SUPERSEDE_MAX_DELTA
            && tokens.starts_with(&ent.tokens)
            && best.is_none_or(|(_, blen)| clen > blen)
        {
            best = Some((idx, clen));
        }
    }
    best.map(|(idx, _)| idx)
}

/// Check whether a VRAM prefix is already backed by a clean DDR5 mirror (refreshing its
/// recency/hits/pin metadata in place) or superseded by a strictly fresher linear descendant
/// of a single-use non-system turn. A post-decode DDR5 entry never covers a pre-decode VRAM entry.
fn refresh_ddr5_mirror_or_covered(
    cache: &mut [ParkedPrefixEntry],
    tokens: &[u32],
    loop_depth: u32,
    last_used: u64,
    hits: u64,
    is_system_prefix: bool,
    is_post_decode: bool,
) -> bool {
    if let Some(mirror) = cache
        .iter_mut()
        .find(|e| e.loop_depth == loop_depth && e.tokens.as_slice() == tokens)
    {
        mirror.last_used = mirror.last_used.max(last_used);
        mirror.hits = mirror.hits.max(hits);
        mirror.is_system_prefix |= is_system_prefix;
        mirror.is_post_decode &= is_post_decode;
        return true;
    }
    hits == 0
        && !is_system_prefix
        && cache.iter().any(|e| {
            e.loop_depth == loop_depth
                && (is_post_decode || !e.is_post_decode)
                && e.tokens.len() > tokens.len()
                && e.tokens.len() - tokens.len() <= PREFIX_SUPERSEDE_MAX_DELTA
                && e.tokens.starts_with(tokens)
        })
}

/// Returns true only when Linux `/sys/kernel/mm/transparent_hugepage/defrag` is non-blocking
/// (`[never]` or `[defer]`). On default `[madvise]` / `[defer+madvise]` / `[always]` hosts
/// with large model page cache, `MADV_HUGEPAGE` triggers synchronous direct memory compaction
/// inside page faults (+100–200 ms stalls per park buffer).
fn parse_thp_defrag_nonblocking(defrag_line: &str) -> bool {
    defrag_line.contains("[never]") || defrag_line.contains("[defer]")
}

#[cfg(target_os = "linux")]
fn thp_madvise_is_nonblocking() -> bool {
    static SAFE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SAFE.get_or_init(|| {
        std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag")
            .map(|s| parse_thp_defrag_nonblocking(&s))
            .unwrap_or(false)
    })
}

/// Hint Linux Transparent Huge Pages (`MADV_HUGEPAGE`, 2 MiB faults instead of 4 KiB) on fresh
/// multi-megabyte park buffers only when THP defrag is non-blocking (`defer` or `never`).
#[cfg(target_os = "linux")]
fn hint_hugepage_buf(buf: &mut Vec<u8>) {
    const THP_MIN_BYTES: usize = 2 * 1024 * 1024;
    let cap = buf.capacity();
    if cap < THP_MIN_BYTES || !thp_madvise_is_nonblocking() {
        return;
    }
    let base = buf.as_mut_ptr() as usize;
    let start = (base + 4095) & !4095;
    let end = (base + cap) & !4095;
    if end > start {
        // SAFETY: `start..end` is page-aligned and lies strictly within `buf`'s live allocation.
        // `MADV_HUGEPAGE` is an advisory hint only.
        unsafe {
            let _ = libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn hint_hugepage_buf(_buf: &mut Vec<u8>) {}

/// Allocate a `need`-byte park buffer and pre-fault every 4 KiB page (1 byte per page, safe Rust)
/// so subsequent `extend_from_slice` on the GPU scheduler thread incurs zero page-fault stalls.
fn alloc_prefaulted_park_buf(need: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(need);
    hint_hugepage_buf(&mut buf);
    for page in buf.spare_capacity_mut().chunks_mut(4096) {
        page[0].write(0);
    }
    buf
}

/// Classify a pooled park buffer into 3 size buckets:
/// 0 = small (<= 32 MiB), 1 = medium/swa_df (32..=128 MiB), 2 = large (> 128 MiB).
#[inline]
fn park_buf_class(cap: usize) -> u8 {
    if cap <= PARK_SMALL_MAX_CAP {
        0
    } else if cap <= PARK_MEDIUM_MAX_CAP {
        1
    } else {
        2
    }
}

/// Recycle a parked DDR5 buffer into the 3-class warm pool (preserving 1 small <=32 MiB,
/// 1 medium 32..=128 MiB for Glimmer SWA+DF2, and 1 large >128 MiB up to `PARK_BUF_POOL_MAX`)
/// so subsequent parks skip page faults even after deep cold parks.
fn recycle_park_buf(pool: &mut Vec<Vec<u8>>, mut buf: Vec<u8>) {
    if buf.capacity() < 4 * 1024 * 1024 {
        return;
    }
    buf.clear();
    pool.push(buf);
    while pool.len() > PARK_BUF_POOL_MAX {
        // Drop the smallest duplicate inside any class that has >1 buffer before dropping across classes.
        let mut drop_idx: Option<usize> = None;
        for cls in 0u8..=2 {
            let in_cls: Vec<(usize, usize)> = pool
                .iter()
                .enumerate()
                .filter(|(_, b)| park_buf_class(b.capacity()) == cls)
                .map(|(i, b)| (i, b.capacity()))
                .collect();
            if in_cls.len() > 1 {
                drop_idx = in_cls.iter().min_by_key(|(_, c)| *c).map(|(i, _)| *i);
                break;
            }
        }
        let drop_idx = drop_idx.or_else(|| {
            pool.iter()
                .enumerate()
                .min_by_key(|(_, b)| b.capacity())
                .map(|(i, _)| i)
        });
        if let Some(i) = drop_idx {
            pool.swap_remove(i);
        } else {
            break;
        }
    }
}

/// Borrow a pre-faulted buffer from `pool`, refusing grossly oversized buffers
/// (`cap > max(2*need, 32 MiB)`) AND refusing tiny buffers (`cap * 2 < need`) so a 115 MiB park
/// never traps a 450 MiB spare or cannibalizes the 24 MiB small spare.
fn take_park_buf(pool: &mut Vec<Vec<u8>>, need: usize) -> Vec<u8> {
    let max_cap = need.saturating_mul(2).max(PARK_SMALL_MAX_CAP);
    let picked = pool
        .iter()
        .enumerate()
        .filter(|(_, b)| b.capacity() >= need && b.capacity() <= max_cap)
        .min_by_key(|(_, b)| b.capacity())
        .or_else(|| {
            pool.iter()
                .enumerate()
                .filter(|(_, b)| b.capacity() < need && b.capacity().saturating_mul(2) >= need)
                .max_by_key(|(_, b)| b.capacity())
        })
        .map(|(i, _)| i);
    if let Some(i) = picked {
        let mut buf = pool.swap_remove(i);
        buf.clear();
        if buf.capacity() < need {
            buf.reserve(need - buf.capacity());
            hint_hugepage_buf(&mut buf);
        }
        buf
    } else {
        let mut buf = Vec::with_capacity(need);
        hint_hugepage_buf(&mut buf);
        buf
    }
}

/// Compute exact resident DDR5 bytes across `entries` (deduplicating shared `Arc<Vec<u8>>` slabs).
fn sum_resident_bytes<'a>(entries: impl Iterator<Item = &'a ParkedPrefixEntry>) -> usize {
    let mut seen_arcs: Vec<usize> = Vec::new();
    let mut total = 0usize;
    for ent in entries {
        match &ent.data {
            ParkedPrefixData::Flat(arc) => {
                let addr = Arc::as_ptr(arc) as usize;
                if !seen_arcs.contains(&addr) {
                    seen_arcs.push(addr);
                    total = total.saturating_add(arc.len());
                }
            }
            ParkedPrefixData::Segmented { swa_df, global_slabs, .. } => {
                total = total.saturating_add(swa_df.len());
                for slab in global_slabs {
                    let addr = Arc::as_ptr(&slab.data) as usize;
                    if !seen_arcs.contains(&addr) {
                        seen_arcs.push(addr);
                        total = total.saturating_add(slab.data.len());
                    }
                }
            }
        }
    }
    total
}

fn recompute_host_cache_bytes(cache: &[ParkedPrefixEntry]) -> usize {
    sum_resident_bytes(cache.iter())
}

fn resident_bytes_with(cache: &[ParkedPrefixEntry], extra: &ParkedPrefixEntry) -> usize {
    sum_resident_bytes(cache.iter().chain(std::iter::once(extra)))
}

#[cfg(test)]
fn insert_host_cache_entry(
    cache: &mut Vec<ParkedPrefixEntry>,
    used_bytes: &mut usize,
    max_bytes: usize,
    pool: &mut Vec<Vec<u8>>,
    entry: ParkedPrefixEntry,
) -> bool {
    insert_host_cache_entry_with_vram(cache, used_bytes, max_bytes, pool, &[], entry)
}

/// Insert `entry` into the host DDR5 pool, superseding any single-use linear ancestor from the
/// same session and applying Premix tiered Landlord eviction (arXiv:2612.17776 §4.2, §6.3):
/// - Tier 0: clean DDR5 mirrors whose exact prefix is still resident in VRAM (0 recompute loss).
/// - Tier 1: DDR5-only probation (`hits == 0`).
/// - Tier 2: DDR5-only active sessions (`hits > 0`).
/// - Tier 3: DDR5-only pinned shared system prefixes (`is_system_prefix && hits >= 1`).
/// Within each DDR5-only tier, evicts the lowest marginal recompute value per resident byte
/// (aged by recency) until true resident DDR5 bytes (deduplicating shared `Arc` slabs) fit
/// within `max_bytes`.
fn insert_host_cache_entry_with_vram(
    cache: &mut Vec<ParkedPrefixEntry>,
    used_bytes: &mut usize,
    max_bytes: usize,
    pool: &mut Vec<Vec<u8>>,
    vram_slots: &[Option<PrefixEntry>],
    entry: ParkedPrefixEntry,
) -> bool {
    let standalone = entry.data.standalone_resident_bytes();
    if standalone == 0 || standalone > max_bytes {
        entry.data.recycle_into(pool);
        return false;
    }
    // Collapse linear multi-turn agent chains: supersede any single-use (`hits <= 1`) non-system
    // ancestor strictly extended by `entry` within `PREFIX_SUPERSEDE_MAX_DELTA`, while preserving
    // shared multi-session system prompts (`is_system_prefix` or `hits >= 2`).
    // Post-decode completions never supersede pre-decode checkpoints so thinking-stripped clients
    // still hit `prompt - 1` if `prompt + gen` diverges.
    let mut i = 0usize;
    while i < cache.len() {
        let e = &cache[i];
        let is_linear_ancestor = e.loop_depth == entry.loop_depth
            && !e.is_system_prefix
            && (!entry.is_post_decode || e.is_post_decode)
            && e.hits <= 1
            && entry.tokens.len() > e.tokens.len()
            && entry.tokens.len() - e.tokens.len() <= PREFIX_SUPERSEDE_MAX_DELTA
            && entry.tokens.starts_with(&e.tokens);
        if is_linear_ancestor {
            let removed = cache.swap_remove(i);
            removed.data.recycle_into(pool);
        } else {
            i += 1;
        }
    }
    while resident_bytes_with(cache, &entry) > max_bytes {
        let max_clock = cache.iter().map(|e| e.last_used).max().unwrap_or(0);
        let mut victim_idx: Option<usize> = None;
        let mut best_tier = u8::MAX;
        let mut best_score = f64::INFINITY;
        let mut best_lru = u64::MAX;

        for (idx, e) in cache.iter().enumerate() {
            let is_vram_mirrored = vram_slots
                .iter()
                .flatten()
                .any(|v| v.loop_depth == e.loop_depth && v.tokens == e.tokens);
            let is_sys = e.is_system_prefix && e.hits >= 1;
            let tier = if is_vram_mirrored {
                0u8
            } else if is_sys {
                3u8
            } else if e.hits > 0 {
                2u8
            } else {
                1u8
            };
            let score = if is_vram_mirrored {
                if is_sys { 1.0 } else { 0.0 }
            } else {
                let mut anc_len = 0usize;
                for (oidx, other) in cache.iter().enumerate() {
                    if oidx != idx
                        && other.loop_depth == e.loop_depth
                        && (!e.is_post_decode || other.is_post_decode)
                        && other.tokens.len() < e.tokens.len()
                        && e.tokens.starts_with(&other.tokens)
                    {
                        anc_len = anc_len.max(other.tokens.len());
                    }
                }
                for v in vram_slots.iter().flatten() {
                    if v.loop_depth == e.loop_depth
                        && (!e.is_post_decode || v.is_post_decode)
                        && v.tokens.len() < e.tokens.len()
                        && e.tokens.starts_with(&v.tokens)
                    {
                        anc_len = anc_len.max(v.tokens.len());
                    }
                }
                let marginal_tok = e.tokens.len().saturating_sub(anc_len).max(1) as f64;
                let depth_cost = marginal_tok * (1.0 + (e.tokens.len() as f64) / 16_384.0);
                let age = max_clock.saturating_sub(e.last_used) as f64;
                let resident = e.data.standalone_resident_bytes().max(1) as f64;
                ((1u64.saturating_add(e.hits)) as f64) * depth_cost
                    / (resident * (1.0 + age / 16.0))
            };
            let is_better = tier < best_tier
                || (tier == best_tier
                    && (score < best_score || (score == best_score && e.last_used < best_lru)));
            if is_better {
                best_tier = tier;
                best_score = score;
                best_lru = e.last_used;
                victim_idx = Some(idx);
            }
        }
        let Some(victim) = victim_idx else {
            break;
        };
        let removed = cache.swap_remove(victim);
        removed.data.recycle_into(pool);
    }
    cache.push(entry);
    *used_bytes = recompute_host_cache_bytes(cache);
    true
}

#[cfg(test)]
mod prefix_eviction_tests {
    use super::*;

    fn mk_entry(tokens: usize, hits: u64, last_used: u64, idle_secs: u64, now: Instant) -> Option<PrefixEntry> {
        Some(PrefixEntry {
            tokens: vec![1u32; tokens],
            loop_depth: 2,
            prev2: 0,
            prev1: 0,
            last_used,
            hits,
            last_touch: now - Duration::from_secs(idle_secs),
            is_system_prefix: false,
            is_post_decode: false,
            hidraft_pages: Vec::new(),
        })
    }

    #[test]
    fn pinned_shared_system_prefix_survives_deep_session_in_vram() {
        let now = Instant::now();
        let mut sys = mk_entry(2_007, 1, 5, 60, now);
        sys.as_mut().unwrap().is_system_prefix = true;
        let deep_session = mk_entry(34_490, 2, 20, 10, now);
        let slots = vec![sys, deep_session];
        // Reused shared system prompt (Tier 2) must survive a much longer single-session tail (Tier 1).
        assert_eq!(pick_prefix_eviction_slot(&slots, now, &[], 0), 1);

        // One-off un-reused system prompt (hits=0) stays in Tier 0 probation and evicts first.
        let mut one_off_sys = mk_entry(2_007, 0, 25, 1, now);
        one_off_sys.as_mut().unwrap().is_system_prefix = true;
        let slots2 = vec![one_off_sys, mk_entry(8_000, 1, 10, 30, now)];
        assert_eq!(pick_prefix_eviction_slot(&slots2, now, &[], 0), 0);
    }

    #[test]
    fn quick_demotion_evicts_fresh_one_hit_before_active_agent() {
        let now = Instant::now();
        let slots = vec![
            // Active multi-turn agent paused 30s between tool calls (hits=5, 16k tokens).
            mk_entry(16_000, 5, 10, 30, now),
            // Brand-new single-turn one-hit prompt (hits=0, 8k tokens, idle=1s).
            mk_entry(8_000, 0, 11, 1, now),
        ];
        assert_eq!(pick_prefix_eviction_slot(&slots, now, &[], 0), 1);
    }

    #[test]
    fn stale_protected_session_yields_to_active_reused_session() {
        let now = Instant::now();
        let slots = vec![
            // Dead session from 45 min ago (stale > 30 min -> demoted to probation).
            mk_entry(32_000, 12, 1, 2700, now),
            // Active session with fewer hits but touched 20s ago.
            mk_entry(8_000, 2, 20, 20, now),
        ];
        assert_eq!(pick_prefix_eviction_slot(&slots, now, &[], 0), 0);
    }

    #[test]
    fn depth_weighting_protects_expensive_deep_prefix_within_same_tier() {
        let now = Instant::now();
        let slots = vec![
            mk_entry(32_768, 2, 10, 15, now),
            mk_entry(4_096, 2, 11, 15, now),
        ];
        assert_eq!(pick_prefix_eviction_slot(&slots, now, &[], 0), 1);
    }

    #[test]
    fn queued_vram_pins_protect_waiting_requests_and_evict_furthest_rank() {
        let now = Instant::now();
        // Slot 0: fresh probation (hits=0) but pinned by queue head (rank=1).
        // Slot 1: reused session (hits=5, 32k tokens) NOT referenced by any queued request.
        let slots = vec![
            mk_entry(50_000, 0, 10, 5, now),
            mk_entry(32_000, 5, 20, 5, now),
        ];
        assert_eq!(pick_prefix_eviction_slot(&slots, now, &[1, 0], 0), 1);

        // When all 4 VRAM slots are pinned by waiting jobs, evict the furthest-back rank (rank=4).
        let slots4 = vec![
            mk_entry(50_000, 0, 10, 5, now),
            mk_entry(50_000, 2, 11, 5, now),
            mk_entry(50_000, 1, 12, 5, now),
            mk_entry(50_000, 3, 13, 5, now),
        ];
        assert_eq!(pick_prefix_eviction_slot(&slots4, now, &[2, 4, 1, 3], 0), 1);
    }

    #[test]
    fn clean_mirror_eviction_prefers_mirrored_slot_within_tier_and_respects_pins() {
        let now = Instant::now();
        // Slot 0: clean DDR5 mirror (20K tok, hits=2); Slot 1: dirty independent peer (18K tok, hits=2).
        // Without mirror awareness Slot 1 loses slightly; with clean_mirror_mask=0b01 Slot 0
        // evicts cleanly at 0 ms PCIe cost instead of triggering a 170-350 ms synchronous park.
        let mut peer1 = mk_entry(18_000, 2, 11, 15, now);
        peer1.as_mut().unwrap().tokens.fill(2u32);
        let slots = vec![mk_entry(20_000, 2, 10, 15, now), peer1];
        assert_eq!(pick_prefix_eviction_slot(&slots, now, &[], 0), 1);
        assert_eq!(pick_prefix_eviction_slot(&slots, now, &[], 0b01), 0);

        // Clean-mirror preference must NEVER override Tier-2 system pins or Tier-3 queue pins.
        let mut sys = mk_entry(2_000, 2, 5, 15, now);
        sys.as_mut().unwrap().is_system_prefix = true;
        let slots_t2 = vec![sys, mk_entry(18_000, 2, 11, 15, now)];
        assert_eq!(pick_prefix_eviction_slot(&slots_t2, now, &[], 0b01), 1);
        assert_eq!(pick_prefix_eviction_slot(&slots, now, &[1, 0], 0b01), 1);
    }

    #[test]
    fn short_post_decode_skips_vram_eviction_when_ancestor_is_hot() {
        let now = Instant::now();
        let pre: Vec<u32> = (0..2_000).collect();
        let mut short_post = pre.clone();
        short_post.extend(10_000..10_192); // +192 tokens (< 512)
        let mut long_post = pre.clone();
        long_post.extend(10_000..10_600); // +600 tokens (>= 512)

        let mk_tok = |toks: Vec<u32>| {
            Some(PrefixEntry {
                tokens: toks,
                loop_depth: 1,
                prev2: 0,
                prev1: 0,
                last_used: 1,
                hits: 0,
                last_touch: now,
                is_system_prefix: false,
                is_post_decode: false,
                hidraft_pages: Vec::new(),
            })
        };

        // Occupied VRAM with clean pre-decode ancestor -> short post-decode skips eviction.
        let full = vec![mk_tok(pre.clone()), mk_tok((5_000..7_000).collect())];
        assert_eq!(
            find_short_vram_ancestor_for_post_decode(&full, &short_post, 1, true),
            Some(0)
        );
        // Long post-decode (>= 512 new tokens) is still allowed to save.
        assert_eq!(
            find_short_vram_ancestor_for_post_decode(&full, &long_post, 1, true),
            None
        );
        // Pre-decode checkpoints are never skipped by this guard.
        assert_eq!(
            find_short_vram_ancestor_for_post_decode(&full, &short_post, 1, false),
            None
        );
        // If an empty VRAM slot exists, short post-decode still saves cleanly (zero eviction).
        let with_free = vec![mk_tok(pre), None];
        assert_eq!(
            find_short_vram_ancestor_for_post_decode(&with_free, &short_post, 1, true),
            None
        );
    }

    #[test]
    fn glimmer_segmented_depth8_streams_bit_exact_and_recycles_swa_df() {
        let swa_bytes = 64usize;
        let num_glb = 13usize;
        let row_bytes = 8usize;
        let df_bytes = 32usize;

        let build_flat = |pos: usize| -> Vec<u8> {
            let mut out = Vec::new();
            for i in 0..swa_bytes {
                out.push(((pos + i) & 0xFF) as u8);
            }
            for g in 0..num_glb {
                for r in 0..pos {
                    for b in 0..row_bytes {
                        out.push(((g * 31 + r * 7 + b) & 0xFF) as u8);
                    }
                }
            }
            for i in 0..df_bytes {
                out.push(((0xA0 + pos + i) & 0xFF) as u8);
            }
            out
        };

        let mut cache: Vec<ParkedPrefixEntry> = Vec::new();
        let mut used = 0usize;
        let mut pool = Vec::new();
        let max_bytes = 1024 * 1024;

        // Chain 8 turns (pos = 100, 120, ..., 240) and verify each turn transfers only the new
        // 20-token global delta (zero cumulative re-export!), supersedes prior swa_df immediately,
        // tracks exact resident bytes, and streams bit-exact full blobs across arbitrary chunks.
        for turn in 0..MAX_GLOBAL_SLABS {
            let pos = 100 + turn * 20;
            let flat = build_flat(pos);
            let toks: Vec<u32> = (0..pos as u32).collect();
            let plan = plan_glimmer_segmented_park_with_geom(
                &cache, &toks, 1, true, pos, flat.len(), 48, swa_bytes, num_glb, row_bytes, 32,
            )
            .expect("segmented plan must succeed");

            if turn == 0 {
                assert_eq!(plan.anc_pos, 0);
                assert_eq!(plan.xfer_bytes, flat.len());
            } else {
                assert_eq!(plan.anc_pos, pos - 20);
                let expected_xfer = swa_bytes + df_bytes + num_glb * 20 * row_bytes;
                assert_eq!(plan.xfer_bytes, expected_xfer);
                assert!(plan.xfer_bytes < flat.len() / 4);
            }

            let mut swa_df = Vec::with_capacity(swa_bytes + df_bytes);
            let mut glb_buf = Vec::with_capacity(plan.glb_xfer_bytes);
            for op in &plan.dma_ops {
                if op.to_glb {
                    glb_buf.extend_from_slice(&flat[op.src_off..op.src_off + op.len]);
                } else {
                    swa_df.extend_from_slice(&flat[op.src_off..op.src_off + op.len]);
                }
            }
            let mut slabs = plan.inherited_slabs;
            slabs.push(GlobalSlab {
                data: Arc::new(glb_buf),
                end_pos: pos,
                layer_bytes: (pos - plan.anc_pos) * row_bytes,
            });
            assert_eq!(slabs.len(), turn + 1);
            let data = ParkedPrefixData::Segmented {
                swa_df,
                swa_bytes,
                df_bytes,
                num_global_layers: num_glb,
                global_row_bytes: row_bytes,
                global_slabs: slabs,
                logical_len: flat.len(),
            };
            // Verify bit-exact streaming in unaligned 73-byte chunks.
            let mut streamed = vec![0u8; flat.len()];
            let mut off = 0usize;
            while off < flat.len() {
                let chunk = (flat.len() - off).min(73);
                data.copy_range_into(off, &mut streamed[off..off + chunk]);
                off += chunk;
            }
            assert_eq!(streamed, flat);

            let ent = ParkedPrefixEntry {
                tokens: toks,
                loop_depth: 1,
                prev2: 0,
                prev1: 0,
                use_t1: true,
                last_used: (turn + 1) as u64,
                hits: 0,
                is_system_prefix: false,
                is_post_decode: false,
                data,
                hidraft_pages: Vec::new(),
            };
            assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, ent));
            // Prior turn was superseded: only 1 entry remains, and its dead swa_df is freed so
            // true resident bytes equal exact `swa + df + global[0..pos)` (zero dead SWA+DF2!).
            assert_eq!(cache.len(), 1);
            assert_eq!(used, flat.len());
        }

        // Turn 9 (depth == MAX_GLOBAL_SLABS) triggers clean single-slab rebase instead of growing >8.
        let pos9 = 100 + MAX_GLOBAL_SLABS * 20;
        let flat9 = build_flat(pos9);
        let toks9: Vec<u32> = (0..pos9 as u32).collect();
        let plan9 = plan_glimmer_segmented_park_with_geom(
            &cache, &toks9, 1, true, pos9, flat9.len(), 48, swa_bytes, num_glb, row_bytes, 32,
        )
        .expect("rebase plan must succeed");
        assert_eq!(plan9.anc_pos, 0);
        assert!(plan9.inherited_slabs.is_empty());

        // Verify 3-class pre-faulted park pool keeps small (24 MiB) + medium (104 MiB) + large (450 MiB)
        // and serves a 98.6 MiB swa_df buffer from medium without stealing small or rejecting after a 450 MiB park!
        let mut p3 = Vec::new();
        recycle_park_buf(&mut p3, alloc_prefaulted_park_buf(24 * 1024 * 1024));
        recycle_park_buf(&mut p3, alloc_prefaulted_park_buf(104 * 1024 * 1024));
        recycle_park_buf(&mut p3, alloc_prefaulted_park_buf(450 * 1024 * 1024));
        assert_eq!(p3.len(), 3);
        let swa_hit = take_park_buf(&mut p3, 99 * 1024 * 1024);
        assert!(
            swa_hit.capacity() >= 99 * 1024 * 1024 && swa_hit.capacity() <= PARK_MEDIUM_MAX_CAP,
            "99 MiB swa_df must hit 104 MiB medium spare, got {} B",
            swa_hit.capacity()
        );
        assert_eq!(p3.len(), 2, "24 MiB small and 450 MiB large spares must remain pooled");
        // Without a medium spare, requesting 115 MiB must NOT cannibalize the 24 MiB small spare.
        let _fresh_med = take_park_buf(&mut p3, 115 * 1024 * 1024);
        assert_eq!(p3.len(), 2, "24 MiB small and 450 MiB large must stay intact");
    }

    #[test]
    fn session_pmi_table_indexes_repeated_trigrams_and_skips_short_prompts() {
        use inference::glimmer::{
            DF_PMI_ENTRIES, DF_PMI_SLOT_BYTES, df_pmi_bigram_key, df_pmi_mix64, df_pmi_trigram_key,
        };
        assert!(build_session_pmi_table(&[1, 2, 3]).is_empty());

        // Build a synthetic session with repeated domain trigram (101, 202, 303) among filler tokens.
        let mut toks = Vec::new();
        for i in 0..80u32 {
            toks.push(1000 + i * 3);
            toks.push(2000 + i * 5);
            if i % 4 == 0 {
                toks.extend_from_slice(&[101, 202, 303]);
            }
        }
        let raw = build_session_pmi_table(&toks);
        assert_eq!(raw.len(), DF_PMI_SLOT_BYTES);

        let lookup = |raw: &[u8], key: u64| -> f32 {
            let h = df_pmi_mix64(key);
            let want_tag = {
                let t = h & !0xFFFFu64;
                if t == 0 { 0x0001_0000u64 } else { t }
            };
            let idx0 = (h as usize) & (DF_PMI_ENTRIES - 1);
            for probe in [idx0, (idx0 + 1) & (DF_PMI_ENTRIES - 1)] {
                let off = probe * 8;
                let e = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap());
                if (e & !0xFFFFu64) == want_tag {
                    return ((e & 0xFFFF) as f32) / 256.0;
                }
            }
            0.0
        };

        let pmi3 = lookup(&raw, df_pmi_trigram_key(101, 202, 303));
        let pmi2 = lookup(&raw, df_pmi_bigram_key(202, 303));
        let unseen = lookup(&raw, df_pmi_trigram_key(999, 888, 777));
        assert!(pmi3 > 1.0, "expected strong trigram PMI, got {pmi3}");
        assert!(pmi2 > 1.0, "expected strong bigram PMI, got {pmi2}");
        assert_eq!(unseen, 0.0);

        // On >16K prompts, head-2K + tail-14K windowing must retain head system/tool trigrams AND
        // boost `tool_templates` even when the middle 20K tokens are unrelated filler.
        let mut long_toks = Vec::with_capacity(24_000);
        for _ in 0..4 {
            long_toks.extend_from_slice(&[501, 502, 503, 504]);
        }
        for i in 0..23_984u32 {
            long_toks.push(10_000 + (i % 15_000));
        }
        let tpl = vec![vec![601, 602, 603, 604]];
        let long_raw = build_session_pmi_table_with_templates(&long_toks, &tpl);
        assert!(
            lookup(&long_raw, df_pmi_trigram_key(501, 502, 503)) > 1.0,
            "head-2K system trigram must survive >16K windowing"
        );
        assert!(
            lookup(&long_raw, df_pmi_trigram_key(601, 602, 603)) > 1.0,
            "tool_template trigram must be indexed"
        );

        // Under >MAX_INSERT candidate pressure, a high-PMI domain trigram (cnt=3, pmi~3.0)
        // must outrank ubiquitous low-PMI filler bigrams via MI-mass (`cnt * q8`) ranking.
        let mut crowded = Vec::with_capacity(14_000);
        for g in 0u32..3_200 {
            // 3,200 distinct pairs repeated 3x each (with shared frequent token 77 -> low PMI)
            let a = 77u32;
            let b = 20_000 + g;
            crowded.extend_from_slice(&[a, b, a, b, a, b]);
        }
        // Rare, ultra-high-PMI domain trigram repeated 3x among 19K tokens.
        for _ in 0..3 {
            crowded.extend_from_slice(&[88_001, 88_002, 88_003]);
        }
        let crowded_raw = build_session_pmi_table(&crowded);
        assert!(
            lookup(&crowded_raw, df_pmi_trigram_key(88_001, 88_002, 88_003)) > 2.0,
            "high-PMI domain trigram must win MI-mass ranking under MAX_INSERT pressure"
        );
    }

    #[test]
    fn thinking_strip_512_min_delta_checkpoints_medium_multiturn_deltas() {
        // Turn 2 (+1,200 tok after restored Turn 1 at 3,999, with stripped assistant reply < 512 tok):
        // previously skipped `prompt - 1` at 2048, forcing Turn 3 to fall back to Turn 1!
        let cps_t2 = plan_prefix_checkpoints_with_cap(true, 131_072, 3_999, 5_200, &[2_000, 4_150], 256);
        assert_eq!(cps_t2, vec![5_199]);

        // Turn 3 (+1,200 tok after Turn 2's 5,199 checkpoint): also checkpoints 6,399 cleanly.
        let cps_t3 = plan_prefix_checkpoints_with_cap(true, 131_072, 5_199, 6_400, &[2_000, 5_350], 256);
        assert_eq!(cps_t3, vec![6_399]);

        // Tiny <512-tok follow-up skips intermediate pre-decode checkpointing.
        let cps_tiny = plan_prefix_checkpoints_with_cap(true, 131_072, 5_199, 5_500, &[2_000, 5_300], 256);
        assert!(cps_tiny.is_empty());
    }

    #[test]
    fn replay_mixed_agent_and_one_hit_workload_beats_plain_lru() {
        // Offline trace replay on 16 prefix slots (matching gpu02 chaOS Ring-0):
        // 4 active multi-turn Hermes agent sessions (32k-64k tokens, turning every 25s)
        // interleaved with a steady stream of one-hit single-turn prompts (2k-8k tokens, every 2s).
        #[derive(Clone)]
        struct Req {
            key: u32,
            tokens: usize,
            t_sec: u64,
        }
        let mut trace = Vec::new();
        let mut one_hit_id = 1000u32;
        for step in 0..240u64 {
            let t = step * 2;
            // Every 12s, one of the 4 active long-context agents takes a turn (48s cadence per agent),
            // interleaved with 20 one-hit single-turn calls per cycle (overflowing the 16-slot LRU window).
            if step % 6 == 0 {
                let agent = ((step / 6) % 4) as u32;
                let tok = 32_768 + (agent as usize) * 8_192;
                trace.push(Req { key: agent, tokens: tok, t_sec: t });
            } else {
                // Single-turn one-hit call (never reused).
                let tok = 2_048 + ((step as usize % 4) * 2_048);
                trace.push(Req { key: one_hit_id, tokens: tok, t_sec: t });
                one_hit_id += 1;
            }
        }

        let base = Instant::now() - Duration::from_secs(10_000);
        let run_sim = |use_smart: bool| -> (usize, usize) {
            let mut slots: Vec<Option<PrefixEntry>> = vec![None; 16];
            let mut clock = 0u64;
            let mut agent_hits = 0usize;
            let mut tokens_saved = 0usize;
            for req in &trace {
                let now = base + Duration::from_secs(req.t_sec);
                if let Some(pos) = slots.iter().position(|s| {
                    s.as_ref().is_some_and(|e| e.prev1 == req.key)
                }) {
                    clock += 1;
                    let ent = slots[pos].as_mut().unwrap();
                    ent.hits += 1;
                    ent.last_used = clock;
                    ent.last_touch = now;
                    agent_hits += 1;
                    tokens_saved += req.tokens;
                    continue;
                }
                let victim = if use_smart {
                    pick_prefix_eviction_slot(&slots, now, &[], 0)
                } else {
                    slots
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, s)| s.as_ref().map_or(0, |e| e.last_used))
                        .map(|(i, _)| i)
                        .unwrap()
                };
                clock += 1;
                slots[victim] = Some(PrefixEntry {
                    tokens: vec![1u32; req.tokens],
                    loop_depth: 2,
                    prev2: 0,
                    prev1: req.key,
                    last_used: clock,
                    hits: 0,
                    last_touch: now,
                    is_system_prefix: false,
                    is_post_decode: false,
                    hidraft_pages: Vec::new(),
                });
            }
            (agent_hits, tokens_saved)
        };

        let (lru_hits, lru_saved) = run_sim(false);
        let (smart_hits, smart_saved) = run_sim(true);
        eprintln!(
            "REPLAY_RESULT: plain_lru hits={lru_hits} saved_tok={lru_saved} | smart hits={smart_hits} saved_tok={smart_saved}"
        );
        // After warm-up (4 agent cold starts out of 40 agent turns = 36 possible hits),
        // quick-demotion + depth-weighting must preserve active agent prefixes
        // while plain LRU thrashes under the 20-request one-hit burst.
        assert!(smart_hits >= 32, "expected >=32 smart hits, got {smart_hits}");
        assert!(smart_hits > lru_hits, "expected smart ({smart_hits}) > plain LRU ({lru_hits})");
        assert!(smart_saved > lru_saved);
    }

    #[test]
    fn host_ddr5_cache_evicts_probation_lru_and_picks_strictly_longer_match() {
        let mut cache = Vec::new();
        let mut pool = Vec::new();
        let mut used = 0usize;
        let max_bytes = 250usize;

        let mk = |toks: Vec<u32>, hits: u64, last_used: u64, bytes: usize| ParkedPrefixEntry {
            tokens: toks,
            loop_depth: 2,
            prev2: 0,
            prev1: 0,
            use_t1: false,
            last_used,
            hits,
            is_system_prefix: false,
            is_post_decode: false,
            data: ParkedPrefixData::flat(vec![0u8; bytes]),
            hidraft_pages: Vec::new(),
        };

        // Reused deep prefix (hits=3, 100B) and one-hit probation prefix (hits=0, 100B).
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2, 3, 4], 3, 1, 100)));
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![9, 9, 9], 0, 10, 100)));
        assert_eq!(used, 200);

        // Oversized entry (> max_bytes) is rejected without evicting existing entries.
        assert!(!insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![7, 7], 0, 20, 300)));
        assert_eq!(cache.len(), 2);

        // Inserting 100B must evict the newer probation entry (hits=0) and keep the reused entry (hits=3).
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2], 0, 30, 100)));
        assert_eq!(used, 200);
        assert_eq!(cache.len(), 2);

        // Longest strict prefix match beats a shorter VRAM match (min_len=2 -> picks len=4).
        let prompt = [1u32, 2, 3, 4, 5];
        let m = find_best_host_prefix_match(&cache, &prompt, 2, prompt.len(), 2);
        assert_eq!(m.map(|(_, len)| len), Some(4));
        // If VRAM already matches len=4, host cache does not trigger a redundant reload.
        assert_eq!(find_best_host_prefix_match(&cache, &prompt, 2, prompt.len(), 4), None);

        // Tier-2 pinned shared system prefix survives DDR5 eviction ahead of Tier-1 active sessions.
        let mut cache2 = Vec::new();
        let mut pool2 = Vec::new();
        let mut used2 = 0usize;
        let mut sys = mk(vec![10, 20], 1, 1, 100);
        sys.is_system_prefix = true;
        assert!(insert_host_cache_entry(&mut cache2, &mut used2, 200, &mut pool2, sys));
        assert!(insert_host_cache_entry(&mut cache2, &mut used2, 200, &mut pool2, mk(vec![30, 40], 5, 50, 100)));
        assert!(insert_host_cache_entry(&mut cache2, &mut used2, 200, &mut pool2, mk(vec![50, 60], 0, 60, 100)));
        assert!(cache2.iter().any(|e| e.is_system_prefix && e.tokens == vec![10, 20]));

        // Clean DDR5 mirror refreshes recency/hits/pin metadata and short-circuits re-export.
        assert!(refresh_ddr5_mirror_or_covered(&mut cache2, &[10, 20], 2, 99, 4, true, false));
        let mirrored = cache2.iter().find(|e| e.tokens == vec![10, 20]).unwrap();
        assert_eq!(mirrored.last_used, 99);
        assert_eq!(mirrored.hits, 4);
        assert!(mirrored.is_system_prefix);
        // Uncached prefix still requires export.
        assert!(!refresh_ddr5_mirror_or_covered(&mut cache2, &[70, 80], 2, 100, 1, false, false));

        // THP MADV_HUGEPAGE only fires when kernel defrag is non-blocking ([never] or [defer]).
        assert!(parse_thp_defrag_nonblocking("always defer defer+madvise madvise [never]\n"));
        assert!(parse_thp_defrag_nonblocking("always [defer] defer+madvise madvise never\n"));
        assert!(!parse_thp_defrag_nonblocking("always defer defer+madvise [madvise] never\n"));
        assert!(!parse_thp_defrag_nonblocking("always defer [defer+madvise] madvise never\n"));
        assert!(!parse_thp_defrag_nonblocking("[always] defer defer+madvise madvise never\n"));

        // Pre-faulted small+large spare park pool keeps both classes and refuses 128 MiB -> 16 MiB bloat.
        let mut p = Vec::new();
        recycle_park_buf(&mut p, alloc_prefaulted_park_buf(128 * 1024 * 1024));
        let small_fresh = take_park_buf(&mut p, 16 * 1024 * 1024);
        assert!(small_fresh.capacity() < 32 * 1024 * 1024);
        assert_eq!(p.len(), 1, "128 MiB spare must stay pooled for large parks");
        recycle_park_buf(&mut p, alloc_prefaulted_park_buf(24 * 1024 * 1024));
        assert_eq!(p.len(), 2, "pool must keep both 24 MiB small and 128 MiB large spares");
        let small_hit = take_park_buf(&mut p, 18 * 1024 * 1024);
        assert!(small_hit.capacity() >= 18 * 1024 * 1024 && small_hit.capacity() <= 32 * 1024 * 1024);
        assert_eq!(p.len(), 1);
        let large_hit = take_park_buf(&mut p, 100 * 1024 * 1024);
        assert!(large_hit.capacity() >= 100 * 1024 * 1024);
        assert!(p.is_empty());
    }

    #[test]
    fn host_ddr5_supersedes_linear_session_ancestors_without_evicting_peers() {
        let mut cache = Vec::new();
        let mut pool = Vec::new();
        let mut used = 0usize;
        // Budget fits 3 entries (300B): 1 shared system prompt + 2 active agent sessions.
        let max_bytes = 300usize;
        let mk = |toks: Vec<u32>, hits: u64, last_used: u64| ParkedPrefixEntry {
            tokens: toks,
            loop_depth: 1,
            prev2: 0,
            prev1: 0,
            use_t1: true,
            last_used,
            hits,
            is_system_prefix: false,
            is_post_decode: false,
            data: ParkedPrefixData::flat(vec![0u8; 100]),
            hidraft_pages: Vec::new(),
        };

        // Shared system prompt (hits=4) + Session A turn 1 + Session B turn 1.
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2], 4, 1)));
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2, 10, 11], 1, 2)));
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2, 20, 21], 1, 3)));
        assert_eq!(cache.len(), 3);

        // Session A advances to turn 2, turn 3, turn 4: must supersede its own linear ancestor
        // in-place while preserving BOTH the shared system prompt (hits=4) and Session B!
        for turn in 0u32..3 {
            let mut toks = vec![1, 2, 10, 11];
            for step in 0..=turn {
                toks.push(100 + step);
            }
            assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(toks, 0, 10 + turn as u64)));
            assert_eq!(cache.len(), 3, "turn {turn} must collapse ancestor instead of growing");
            assert_eq!(used, 300);
        }
        // Both Session B and the shared system prompt survive untouched.
        assert!(cache.iter().any(|e| e.tokens == vec![1, 2]));
        assert!(cache.iter().any(|e| e.tokens == vec![1, 2, 20, 21]));
        assert!(cache.iter().any(|e| e.tokens == vec![1, 2, 10, 11, 100, 101, 102]));
    }

    #[test]
    fn vram_linear_ancestor_updates_long_session_but_keeps_short_repeat_prompt() {
        let now = Instant::now();
        let short_toks: Vec<u32> = (0..940).collect();
        let long_toks: Vec<u32> = (0..4096).collect();
        let slots = vec![
            Some(PrefixEntry {
                tokens: short_toks.clone(),
                loop_depth: 1,
                prev2: 0,
                prev1: 0,
                last_used: 1,
                hits: 0,
                last_touch: now,
                is_system_prefix: false,
                is_post_decode: false,
                hidraft_pages: Vec::new(),
            }),
            Some(PrefixEntry {
                tokens: long_toks.clone(),
                loop_depth: 1,
                prev2: 0,
                prev1: 0,
                last_used: 2,
                hits: 1,
                last_touch: now,
                is_system_prefix: false,
                is_post_decode: false,
                hidraft_pages: Vec::new(),
            }),
        ];
        // Short 940-tok prompt + 20-tok completion must NOT overwrite slot 0 in-place.
        let mut short_ext = short_toks;
        short_ext.extend(940..960);
        assert_eq!(find_vram_linear_ancestor(&slots, &short_ext, 1, false), None);

        // Long 4096-tok agent turn + 200-tok pre-decode turn extension MUST update slot 1 in-place,
        // whereas a post-decode completion (which may hold stripped `<think>` tokens) must NOT.
        let mut long_ext = long_toks;
        long_ext.extend(4096..4296);
        assert_eq!(find_vram_linear_ancestor(&slots, &long_ext, 1, false), Some(1));
        assert_eq!(find_vram_linear_ancestor(&slots, &long_ext, 1, true), None);
    }

    #[test]
    fn post_decode_never_evicts_pre_decode_ancestor_and_lcp_diag_finds_divergence() {
        let mut cache = Vec::new();
        let mut pool = Vec::new();
        let mut used = 0usize;
        let max_bytes = 400usize;
        let mk = |toks: Vec<u32>, is_post_decode: bool, last_used: u64| ParkedPrefixEntry {
            tokens: toks,
            loop_depth: 1,
            prev2: 0,
            prev1: 0,
            use_t1: true,
            last_used,
            hits: 0,
            is_system_prefix: false,
            is_post_decode,
            data: ParkedPrefixData::flat(vec![0u8; 100]),
            hidraft_pages: Vec::new(),
        };

        // Pre-decode checkpoint (`prompt - 1`) followed by post-decode (`prompt + <think> + ans`).
        let pre: Vec<u32> = (0..100).collect();
        let mut post = pre.clone();
        post.extend([999, 1000, 1001]); // simulated thinking tokens
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(pre.clone(), false, 1)));
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(post.clone(), true, 2)));
        // Pre-decode checkpoint MUST survive alongside post-decode, and a post-decode-only DDR5
        // cache must NOT report a pre-decode VRAM entry as already covered.
        assert_eq!(cache.len(), 2);
        assert!(cache.iter().any(|e| !e.is_post_decode && e.tokens == pre));
        let mut post_only = vec![mk(post.clone(), true, 2)];
        assert!(!refresh_ddr5_mirror_or_covered(&mut post_only, &pre, 1, 3, 0, false, false));

        // Next turn strips thinking tokens (`999..`) and appends user reply: misses `post` but hits `pre`!
        let mut next_prompt = pre.clone();
        next_prompt.extend([500, 501, 502]);
        let hit = find_best_host_prefix_match(&cache, &next_prompt, 1, next_prompt.len(), 0);
        assert_eq!(hit.map(|(_, len)| len), Some(100));

        // LCP diagnostic against `post` (if `pre` were absent) pinpoints the exact divergence at idx 100.
        let diag = find_best_prefix_lcp(&[], &[mk(post, true, 2)], &next_prompt, 1).unwrap();
        assert_eq!(diag.lcp, 100);
        assert_eq!(diag.entry_len, 103);
        assert_eq!(diag.tok_in, Some(500));
        assert_eq!(diag.tok_cache, Some(999));
        assert!(diag.in_ddr5 && diag.is_post_decode);

        // Once the next turn's pre-decode checkpoint (`next_prompt`) arrives, it supersedes `pre`.
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(next_prompt.clone(), false, 4)));
        assert!(!cache.iter().any(|e| e.tokens == pre));
        assert!(cache.iter().any(|e| !e.is_post_decode && e.tokens == next_prompt));
    }

    #[test]
    fn hidraft_far_slot_diff_and_ring_bounds() {
        let mut slot = HiDraftSlot::new();
        for _ in 0..800 {
            slot.pages.push(Arc::<[u8]>::from(vec![0u8; 4]));
        }
        let mut sel = [0u32; 26];
        sel[0] = 24;
        sel[1] = 750;
        for j in 0..24 {
            sel[2 + j] = (j as u32) * 10;
        }
        // First install at pos=48748 -> all 24 slots installed, zero ring wrap collision with local window.
        let (far_start, target, installs) = plan_hidraft_installs(&slot, 48748, &sel).unwrap();
        assert_eq!(far_start, ((48748 - 512) & !63) - 24 * 64);
        assert_eq!(installs.len(), 24);
        assert!((48748 + 8) - (far_start as usize) <= DF2_RING_CAP as usize);
        slot.installed_far_start = far_start;
        slot.installed_slots = target;

        // Same local_start (pos advances +5) and identical selection -> 0 installs!
        let (far_start2, _, installs2) = plan_hidraft_installs(&slot, 48753, &sel).unwrap();
        assert_eq!(far_start2, far_start);
        assert!(installs2.is_empty());

        // <=6 changed pages in selection -> 75% hysteresis skips noisy tail reshuffle!
        for k in 0..6 {
            sel[2 + k * 3] = (k as u32) * 30 + 5;
        }
        let (_, _, installs3) = plan_hidraft_installs(&slot, 48753, &sel).unwrap();
        assert!(installs3.is_empty());

        // 7 changed pages in selection -> refreshes immediately (only changed indices uploaded)!
        sel[2 + 20] = 205;
        let (_, _, installs4) = plan_hidraft_installs(&slot, 48753, &sel).unwrap();
        assert_eq!(installs4.len(), 7);
        assert_eq!(installs4[0].0, 5);
        assert_eq!(installs4[6].0, 205);
    }

    #[test]
    fn premix_cost_gated_promotion_and_mirror_first_landlord_eviction() {
        let now = Instant::now();
        let mk_parked = |toks: Vec<u32>, hits: u64, last_used: u64, bytes: usize, is_sys: bool| {
            ParkedPrefixEntry {
                tokens: toks,
                loop_depth: 1,
                prev2: 0,
                prev1: 0,
                use_t1: true,
                last_used,
                hits,
                is_system_prefix: is_sys,
                is_post_decode: false,
                data: ParkedPrefixData::flat(vec![0u8; bytes]),
                hidraft_pages: Vec::new(),
            }
        };

        // 1. Cost-gated promotion (Premix Alg. 1, GA102 ~1.27 tok/ms prefill vs ~1.5 MiB/ms DMA):
        // a 150 MiB DDR5 entry only +64 tokens ahead of VRAM must NOT promote (~106 ms DMA > ~63 ms
        // prefill), while +512 tokens DOES promote (~508 ms prefill >> ~106 ms DMA).
        let base_prompt: Vec<u32> = (0u32..10_500).collect();
        let ddr5_tiny_gain = vec![mk_parked(
            base_prompt[..8064].to_vec(),
            2,
            10,
            150 * 1024 * 1024,
            false,
        )];
        assert_eq!(
            find_best_host_prefix_match(&ddr5_tiny_gain, &base_prompt, 1, base_prompt.len(), 8000),
            None,
            "150 MiB reload for +64 tokens loses to incremental prefill"
        );
        let ddr5_big_gain = vec![mk_parked(
            base_prompt[..8512].to_vec(),
            2,
            10,
            150 * 1024 * 1024,
            false,
        )];
        assert_eq!(
            find_best_host_prefix_match(&ddr5_big_gain, &base_prompt, 1, base_prompt.len(), 8000),
            Some((0, 8512))
        );

        // 2. Mirror-first DDR5 eviction (Premix §6.3): a DDR5 mirror of a hot VRAM system prompt
        // must evict ahead of a DDR5-only unique session so recomputation is never thrown away.
        let sys_toks = vec![10u32; 2000];
        let vram_slots = vec![Some(PrefixEntry {
            tokens: sys_toks.clone(),
            loop_depth: 1,
            prev2: 0,
            prev1: 0,
            last_used: 50,
            hits: 10,
            last_touch: now,
            is_system_prefix: true,
            is_post_decode: false,
            hidraft_pages: Vec::new(),
        })];
        let mut cache = Vec::new();
        let mut pool = Vec::new();
        let mut used = 0usize;
        assert!(insert_host_cache_entry_with_vram(
            &mut cache,
            &mut used,
            200,
            &mut pool,
            &vram_slots,
            mk_parked(sys_toks.clone(), 10, 50, 100, true),
        ));
        assert!(insert_host_cache_entry_with_vram(
            &mut cache,
            &mut used,
            200,
            &mut pool,
            &vram_slots,
            mk_parked(vec![20u32; 4000], 0, 1, 100, false),
        ));
        assert!(insert_host_cache_entry_with_vram(
            &mut cache,
            &mut used,
            200,
            &mut pool,
            &vram_slots,
            mk_parked(vec![30u32; 4000], 0, 2, 100, false),
        ));
        assert!(cache.iter().any(|e| e.tokens == vec![20u32; 4000]));
        assert!(!cache.iter().any(|e| e.tokens == sys_toks));

        // 3. Shadowed VRAM ancestor discounting (Premix §3): an ancestor shadowed by a live
        // VRAM descendant evicts before an unshadowed peer.
        let anc_toks: Vec<u32> = (0u32..8000).collect();
        let desc_toks: Vec<u32> = (0u32..16000).collect();
        let peer_toks: Vec<u32> = (100_000u32..108_000).collect();
        let mk_v = |toks: Vec<u32>, lu: u64| {
            Some(PrefixEntry {
                tokens: toks,
                loop_depth: 1,
                prev2: 0,
                prev1: 0,
                last_used: lu,
                hits: 2,
                last_touch: now - Duration::from_secs(10),
                is_system_prefix: false,
                is_post_decode: false,
                hidraft_pages: Vec::new(),
            })
        };
        let slots = vec![mk_v(anc_toks, 20), mk_v(desc_toks, 25), mk_v(peer_toks, 15)];
        assert_eq!(pick_prefix_eviction_slot(&slots, now, &[], 0), 0);
    }
}
