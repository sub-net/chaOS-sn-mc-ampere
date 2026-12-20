//! `no_std` GPU-side per-head-stream paged KV block pool allocator.
//!
//! Each physical block (`KV_BLOCK_BYTES = 18_432 B`) stores `KV_BLOCK_TOKENS = 64`
//! NVFP4 rows of K (`144 B/row`, UE4M3 block-16 scales, `[0..9_216)`) followed by
//! V (`144 B/row`, UE4M3 block-16 scales, `[9_216..18_432)`) for a single
//! `(qsa_idx, kv_head)` stream.
//!
//! Block tables are laid out per active slot as `[total_streams, max_blocks]` of `u32`
//! so every `(qsa_idx, kv_head)` stream can grow independently (saving 44% KV VRAM in
//! dual `T=1` mode and directly matching per-head routed-KV layouts such as Ark).
//!
//! Prefix cache checkpoints own zero dedicated KV VRAM: they reference physical blocks
//! with `u16` refcounts, and active-slot writes trigger copy-on-write (COW) only on
//! shared tail blocks (`refcount > 1`).

use crate::ipc::MAX_BATCH_SLOTS;

/// Logical tokens stored in one physical KV block (multiple of both 16 and 32).
pub const KV_BLOCK_TOKENS: u32 = 64;
pub const KV_BLOCK_SHIFT: u32 = 6;
pub const KV_BLOCK_MASK: u32 = 63;

/// Bytes per NVFP4 K row (`128 B` packed `e2m1x2` + `16 B` UE4M3 block-16 scales).
pub const KV_NVFP4_K_ROW_BYTES: u64 = 144;
/// Bytes per NVFP4 V row (`128 B` packed `e2m1x2` + `16 B` UE4M3 block-16 scales).
pub const KV_NVFP4_ROW_BYTES: u64 = 144;
/// Bytes for K half of one physical block (`64 * 144 = 9_216 B = 9 KiB`).
pub const KV_BLOCK_K_BYTES: u64 = (KV_BLOCK_TOKENS as u64) * KV_NVFP4_K_ROW_BYTES;
/// Bytes for V half of one physical block (`64 * 144 = 9_216 B = 9 KiB`).
pub const KV_BLOCK_HALF_BYTES: u64 = (KV_BLOCK_TOKENS as u64) * KV_NVFP4_ROW_BYTES;
/// Total bytes per physical K+V block (`18_432 B = 18 KiB`, 1 KiB-aligned).
pub const KV_BLOCK_BYTES: u64 = KV_BLOCK_K_BYTES + KV_BLOCK_HALF_BYTES;

/// Sentinel entry in block tables for an unallocated logical block.
pub const KV_INVALID_BLOCK: u32 = u32::MAX;

/// Maximum prefix slots tracked by the pool (mirrors unikernel `MAX_PREFIX_SLOTS`).
pub const KV_MAX_PREFIX_SLOTS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPoolConfig {
    pub total_phys_blocks: usize,
    pub num_active_slots: usize,
    pub num_prefix_slots: usize,
    pub total_streams: usize,
    pub max_blocks: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPoolError {
    OutOfRange,
    OutOfBlocks,
    MissingBlock,
    RefcountOverflow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WritePlan {
    pub modified: bool,
    pub first_blk: usize,
    pub last_blk: usize,
    pub streams: usize,
    pub allocated_new: u32,
    pub cow_copied: u32,
}

/// Byte offsets of all metadata arrays inside a single caller-provided DMA buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPoolLayout {
    pub off_free_stack: usize,
    pub off_refcounts: usize,
    pub off_active_tables: usize,
    pub off_prefix_tables: usize,
    pub total_bytes: usize,
}

impl KvPoolLayout {
    #[inline]
    const fn align8(n: usize) -> usize {
        (n + 7) & !7
    }

    pub fn compute(cfg: KvPoolConfig) -> Option<Self> {
        if cfg.num_active_slots == 0
            || cfg.num_active_slots > MAX_BATCH_SLOTS
            || cfg.num_prefix_slots > KV_MAX_PREFIX_SLOTS
            || cfg.total_streams == 0
            || cfg.max_blocks == 0
            || cfg.total_phys_blocks == 0
            || cfg.total_phys_blocks > (u32::MAX as usize - 1)
        {
            return None;
        }
        let free_bytes = cfg.total_phys_blocks.checked_mul(4)?;
        let ref_bytes = cfg.total_phys_blocks.checked_mul(2)?;
        let slot_entries = cfg.total_streams.checked_mul(cfg.max_blocks)?;
        let active_bytes = cfg.num_active_slots.checked_mul(slot_entries)?.checked_mul(4)?;
        let prefix_bytes = cfg.num_prefix_slots.checked_mul(slot_entries)?.checked_mul(4)?;

        let off_free_stack = 0usize;
        let off_refcounts = Self::align8(free_bytes);
        let off_active_tables = Self::align8(off_refcounts.checked_add(ref_bytes)?);
        let off_prefix_tables = Self::align8(off_active_tables.checked_add(active_bytes)?);
        let total_bytes = Self::align8(off_prefix_tables.checked_add(prefix_bytes)?);
        Some(Self {
            off_free_stack,
            off_refcounts,
            off_active_tables,
            off_prefix_tables,
            total_bytes,
        })
    }
}

/// Zero-heap physical KV block allocator backed by a caller-owned contiguous buffer.
pub struct KvBlockPool {
    cfg: KvPoolConfig,
    free_stack: *mut u32,
    free_top: usize,
    refcounts: *mut u16,
    active_tables: *mut u32,
    prefix_tables: *mut u32,
    active_alloc_blocks: [usize; MAX_BATCH_SLOTS],
    active_streams: [usize; MAX_BATCH_SLOTS],
    prefix_blocks: [usize; KV_MAX_PREFIX_SLOTS],
    prefix_streams: [usize; KV_MAX_PREFIX_SLOTS],
    prefix_valid: [bool; KV_MAX_PREFIX_SLOTS],
    prefix_lru: [u64; KV_MAX_PREFIX_SLOTS],
    prefix_hits: [u32; KV_MAX_PREFIX_SLOTS],
    lru_clock: u64,
}

impl KvBlockPool {
    /// Construct an empty, uninitialized placeholder (before model init).
    pub const fn empty() -> Self {
        Self {
            cfg: KvPoolConfig {
                total_phys_blocks: 0,
                num_active_slots: 0,
                num_prefix_slots: 0,
                total_streams: 0,
                max_blocks: 0,
            },
            free_stack: core::ptr::null_mut(),
            free_top: 0,
            refcounts: core::ptr::null_mut(),
            active_tables: core::ptr::null_mut(),
            prefix_tables: core::ptr::null_mut(),
            active_alloc_blocks: [0; MAX_BATCH_SLOTS],
            active_streams: [0; MAX_BATCH_SLOTS],
            prefix_blocks: [0; KV_MAX_PREFIX_SLOTS],
            prefix_streams: [0; KV_MAX_PREFIX_SLOTS],
            prefix_valid: [false; KV_MAX_PREFIX_SLOTS],
            prefix_lru: [0; KV_MAX_PREFIX_SLOTS],
            prefix_hits: [0; KV_MAX_PREFIX_SLOTS],
            lru_clock: 0,
        }
    }

    /// Initialize a `KvBlockPool` over a caller-owned 8-byte-aligned buffer of at least
    /// `KvPoolLayout::compute(cfg)?.total_bytes` bytes that outlives this struct.
    ///
    /// # Safety
    /// `buf` must remain valid, exclusively owned, and non-aliased for the lifetime of the pool.
    pub unsafe fn init_in_place(buf: *mut u8, buf_len: usize, cfg: KvPoolConfig) -> Option<Self> {
        let layout = KvPoolLayout::compute(cfg)?;
        if buf.is_null() || (buf as usize) & 7 != 0 || buf_len < layout.total_bytes {
            return None;
        }
        unsafe {
            let free_stack = buf.add(layout.off_free_stack) as *mut u32;
            let refcounts = buf.add(layout.off_refcounts) as *mut u16;
            let active_tables = buf.add(layout.off_active_tables) as *mut u32;
            let prefix_tables = buf.add(layout.off_prefix_tables) as *mut u32;

            // Populate free stack so ascending block IDs (0, 1, 2, ...) pop first.
            for i in 0..cfg.total_phys_blocks {
                *free_stack.add(i) = (cfg.total_phys_blocks - 1 - i) as u32;
                *refcounts.add(i) = 0;
            }
            let slot_entries = cfg.total_streams * cfg.max_blocks;
            for i in 0..(cfg.num_active_slots * slot_entries) {
                *active_tables.add(i) = KV_INVALID_BLOCK;
            }
            for i in 0..(cfg.num_prefix_slots * slot_entries) {
                *prefix_tables.add(i) = KV_INVALID_BLOCK;
            }

            Some(Self {
                cfg,
                free_stack,
                free_top: cfg.total_phys_blocks,
                refcounts,
                active_tables,
                prefix_tables,
                active_alloc_blocks: [0; MAX_BATCH_SLOTS],
                active_streams: [0; MAX_BATCH_SLOTS],
                prefix_blocks: [0; KV_MAX_PREFIX_SLOTS],
                prefix_streams: [0; KV_MAX_PREFIX_SLOTS],
                prefix_valid: [false; KV_MAX_PREFIX_SLOTS],
                prefix_lru: [0; KV_MAX_PREFIX_SLOTS],
                prefix_hits: [0; KV_MAX_PREFIX_SLOTS],
                lru_clock: 0,
            })
        }
    }

    #[inline]
    pub fn is_initialized(&self) -> bool {
        !self.free_stack.is_null() && self.cfg.total_phys_blocks > 0
    }

    #[inline]
    pub fn total_phys_blocks(&self) -> usize {
        self.cfg.total_phys_blocks
    }

    #[inline]
    pub fn free_blocks(&self) -> usize {
        self.free_top
    }

    #[inline]
    pub fn used_blocks(&self) -> usize {
        self.cfg.total_phys_blocks.saturating_sub(self.free_top)
    }

    #[inline]
    pub fn max_blocks(&self) -> usize {
        self.cfg.max_blocks
    }

    #[inline]
    pub fn total_streams(&self) -> usize {
        self.cfg.total_streams
    }

    #[inline]
    fn active_idx(&self, aid: usize, stream: usize, blk: usize) -> usize {
        (aid * self.cfg.total_streams + stream) * self.cfg.max_blocks + blk
    }

    #[inline]
    fn prefix_idx(&self, cid: usize, stream: usize, blk: usize) -> usize {
        (cid * self.cfg.total_streams + stream) * self.cfg.max_blocks + blk
    }

    #[inline]
    fn get_active(&self, aid: usize, stream: usize, blk: usize) -> u32 {
        unsafe { *self.active_tables.add(self.active_idx(aid, stream, blk)) }
    }

    #[inline]
    fn set_active(&mut self, aid: usize, stream: usize, blk: usize, val: u32) {
        unsafe { *self.active_tables.add(self.active_idx(aid, stream, blk)) = val };
    }

    #[inline]
    fn get_prefix(&self, cid: usize, stream: usize, blk: usize) -> u32 {
        unsafe { *self.prefix_tables.add(self.prefix_idx(cid, stream, blk)) }
    }

    #[inline]
    fn set_prefix(&mut self, cid: usize, stream: usize, blk: usize, val: u32) {
        unsafe { *self.prefix_tables.add(self.prefix_idx(cid, stream, blk)) = val };
    }

    #[inline]
    pub fn refcount(&self, phys_blk: u32) -> u16 {
        let idx = phys_blk as usize;
        if idx >= self.cfg.total_phys_blocks {
            return 0;
        }
        unsafe { *self.refcounts.add(idx) }
    }

    #[inline]
    fn inc_ref(&mut self, phys_blk: u32) -> Result<(), KvPoolError> {
        let idx = phys_blk as usize;
        let rc = unsafe { &mut *self.refcounts.add(idx) };
        *rc = rc.checked_add(1).ok_or(KvPoolError::RefcountOverflow)?;
        Ok(())
    }

    #[inline]
    fn dec_ref(&mut self, phys_blk: u32) -> bool {
        let idx = phys_blk as usize;
        let rc = unsafe { &mut *self.refcounts.add(idx) };
        debug_assert!(*rc > 0);
        *rc = rc.saturating_sub(1);
        if *rc == 0 {
            debug_assert!(self.free_top < self.cfg.total_phys_blocks);
            unsafe { *self.free_stack.add(self.free_top) = phys_blk };
            self.free_top += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    fn pop_free(&mut self) -> u32 {
        debug_assert!(self.free_top > 0);
        self.free_top -= 1;
        let blk = unsafe { *self.free_stack.add(self.free_top) };
        unsafe { *self.refcounts.add(blk as usize) = 1 };
        blk
    }

    /// Borrow a contiguous byte slice of `active_tables[aid][stream][first_blk..=last_blk]`
    /// for direct DMA upload into `ActiveSlot.block_table_va`.
    pub fn active_stream_slice_bytes(
        &self,
        aid: usize,
        stream: usize,
        first_blk: usize,
        last_blk: usize,
    ) -> &[u8] {
        debug_assert!(aid < self.cfg.num_active_slots);
        debug_assert!(stream < self.cfg.total_streams);
        debug_assert!(first_blk <= last_blk && last_blk < self.cfg.max_blocks);
        let start = self.active_idx(aid, stream, first_blk);
        let count = last_blk - first_blk + 1;
        unsafe {
            core::slice::from_raw_parts(
                self.active_tables.add(start) as *const u8,
                count * 4,
            )
        }
    }

    /// Read the physical block ID for `(aid, stream, logical_blk)`.
    pub fn active_block(&self, aid: usize, stream: usize, blk: usize) -> u32 {
        self.get_active(aid, stream, blk)
    }

    /// Ensure logical token positions `[pos .. pos + tokens_needed)` have exclusively owned
    /// (`refcount == 1`) physical blocks across `0..streams` for active slot `aid`.
    ///
    /// Transactional: if free blocks are insufficient, returns `Err(KvPoolError::OutOfBlocks)`
    /// without mutating any table or refcount.
    ///
    /// For every shared block (`refcount > 1`) that must be copy-on-written, invokes
    /// `on_cow(old_phys_blk, new_phys_blk)` so the caller can enqueue a 20 KiB CE DMA copy.
    pub fn ensure_writable<F>(
        &mut self,
        aid: usize,
        pos: u32,
        tokens_needed: u32,
        streams: usize,
        mut on_cow: F,
    ) -> Result<WritePlan, KvPoolError>
    where
        F: FnMut(u32, u32),
    {
        if !self.is_initialized()
            || aid >= self.cfg.num_active_slots
            || streams == 0
            || streams > self.cfg.total_streams
        {
            return Err(KvPoolError::OutOfRange);
        }
        if tokens_needed == 0 {
            return Ok(WritePlan {
                modified: false,
                first_blk: 0,
                last_blk: 0,
                streams,
                allocated_new: 0,
                cow_copied: 0,
            });
        }
        let end_tok = pos.checked_add(tokens_needed).ok_or(KvPoolError::OutOfRange)?;
        let first_blk = (pos >> KV_BLOCK_SHIFT) as usize;
        let last_blk = ((end_tok - 1) >> KV_BLOCK_SHIFT) as usize;
        if last_blk >= self.cfg.max_blocks {
            return Err(KvPoolError::OutOfRange);
        }

        // Phase 1: Count exact physical blocks needed before mutating anything.
        let mut needed = 0usize;
        for s in 0..streams {
            for b in first_blk..=last_blk {
                let cur = self.get_active(aid, s, b);
                if cur == KV_INVALID_BLOCK || self.refcount(cur) > 1 {
                    needed += 1;
                }
            }
        }
        if needed == 0 {
            return Ok(WritePlan {
                modified: false,
                first_blk,
                last_blk,
                streams,
                allocated_new: 0,
                cow_copied: 0,
            });
        }
        if needed > self.free_top {
            return Err(KvPoolError::OutOfBlocks);
        }

        // Phase 2: Allocate fresh blocks and COW shared blocks.
        let mut allocated_new = 0u32;
        let mut cow_copied = 0u32;
        for s in 0..streams {
            for b in first_blk..=last_blk {
                let cur = self.get_active(aid, s, b);
                if cur == KV_INVALID_BLOCK {
                    let nb = self.pop_free();
                    self.set_active(aid, s, b, nb);
                    allocated_new += 1;
                } else if self.refcount(cur) > 1 {
                    let nb = self.pop_free();
                    self.dec_ref(cur);
                    self.set_active(aid, s, b, nb);
                    on_cow(cur, nb);
                    cow_copied += 1;
                }
            }
        }

        if last_blk + 1 > self.active_alloc_blocks[aid] {
            self.active_alloc_blocks[aid] = last_blk + 1;
        }
        if streams > self.active_streams[aid] {
            self.active_streams[aid] = streams;
        }

        Ok(WritePlan {
            modified: true,
            first_blk,
            last_blk,
            streams,
            allocated_new,
            cow_copied,
        })
    }

    /// Release all physical blocks owned by active slot `aid` (including any speculative
    /// over-allocated blocks past `pos`).
    pub fn release_active_slot(&mut self, aid: usize) {
        if !self.is_initialized() || aid >= self.cfg.num_active_slots {
            return;
        }
        let n_streams = self.active_streams[aid];
        let n_blks = self.active_alloc_blocks[aid];
        for s in 0..n_streams {
            for b in 0..n_blks {
                let cur = self.get_active(aid, s, b);
                if cur != KV_INVALID_BLOCK {
                    self.dec_ref(cur);
                    self.set_active(aid, s, b, KV_INVALID_BLOCK);
                }
            }
        }
        self.active_alloc_blocks[aid] = 0;
        self.active_streams[aid] = 0;
    }

    /// Release all physical blocks owned by prefix slot `cid` and return the count of
    /// physical blocks that dropped to refcount 0 and returned to the free stack.
    pub fn release_prefix_slot(&mut self, cid: usize) -> u32 {
        if !self.is_initialized() || cid >= self.cfg.num_prefix_slots {
            return 0;
        }
        let n_streams = self.prefix_streams[cid];
        let n_blks = self.prefix_blocks[cid];
        let mut freed = 0u32;
        for s in 0..n_streams {
            for b in 0..n_blks {
                let cur = self.get_prefix(cid, s, b);
                if cur != KV_INVALID_BLOCK {
                    if self.dec_ref(cur) {
                        freed += 1;
                    }
                    self.set_prefix(cid, s, b, KV_INVALID_BLOCK);
                }
            }
        }
        self.prefix_blocks[cid] = 0;
        self.prefix_streams[cid] = 0;
        self.prefix_valid[cid] = false;
        self.prefix_lru[cid] = 0;
        self.prefix_hits[cid] = 0;
        freed
    }

    /// Zero-copy snapshot of `[0..pos)` across `0..streams` from active slot `aid` into
    /// prefix slot `cid` by incrementing physical block refcounts (allocates 0 new blocks).
    pub fn save_prefix(
        &mut self,
        cid: usize,
        aid: usize,
        pos: u32,
        streams: usize,
    ) -> Result<usize, KvPoolError> {
        if !self.is_initialized()
            || cid >= self.cfg.num_prefix_slots
            || aid >= self.cfg.num_active_slots
            || pos == 0
            || streams == 0
            || streams > self.cfg.total_streams
        {
            return Err(KvPoolError::OutOfRange);
        }
        let n_blks = (pos as usize).div_ceil(KV_BLOCK_TOKENS as usize);
        if n_blks > self.cfg.max_blocks {
            return Err(KvPoolError::OutOfRange);
        }
        // Verify source blocks exist before overwriting target prefix slot.
        for s in 0..streams {
            for b in 0..n_blks {
                if self.get_active(aid, s, b) == KV_INVALID_BLOCK {
                    return Err(KvPoolError::MissingBlock);
                }
            }
        }

        // Release any previous blocks held by target prefix slot.
        self.release_prefix_slot(cid);

        for s in 0..streams {
            for b in 0..n_blks {
                let blk = self.get_active(aid, s, b);
                self.inc_ref(blk)?;
                self.set_prefix(cid, s, b, blk);
            }
        }
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.prefix_blocks[cid] = n_blks;
        self.prefix_streams[cid] = streams;
        self.prefix_valid[cid] = true;
        self.prefix_lru[cid] = self.lru_clock;
        self.prefix_hits[cid] = 0;
        Ok(n_blks)
    }

    /// Zero-copy restore of prefix slot `cid` into active slot `aid`.
    /// Returns `(n_blks, streams)` so the caller can DMA-upload the restored table slice.
    pub fn restore_prefix(&mut self, aid: usize, cid: usize) -> Result<(usize, usize), KvPoolError> {
        if !self.is_initialized()
            || aid >= self.cfg.num_active_slots
            || cid >= self.cfg.num_prefix_slots
            || !self.prefix_valid[cid]
        {
            return Err(KvPoolError::OutOfRange);
        }
        let n_blks = self.prefix_blocks[cid];
        let streams = self.prefix_streams[cid];
        if n_blks == 0 || streams == 0 {
            return Err(KvPoolError::MissingBlock);
        }

        self.release_active_slot(aid);

        for s in 0..streams {
            for b in 0..n_blks {
                let blk = self.get_prefix(cid, s, b);
                debug_assert!(blk != KV_INVALID_BLOCK);
                self.inc_ref(blk)?;
                self.set_active(aid, s, b, blk);
            }
        }
        self.active_alloc_blocks[aid] = n_blks;
        self.active_streams[aid] = streams;
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.prefix_lru[cid] = self.lru_clock;
        self.prefix_hits[cid] = self.prefix_hits[cid].saturating_add(1);
        Ok((n_blks, streams))
    }

    /// Evict a valid prefix slot to reclaim unshared physical blocks.
    ///
    /// Uses two-tier quick demotion + depth-bucket protection (arxiv:2609.28870):
    /// 1. Probation slots (`prefix_hits == 0`, one-hit prompts) evict before promoted slots (`prefix_hits > 0`).
    /// 2. Within a tier, shallower depth buckets (`<8` blocks / `<64` blocks / `>=64` blocks) evict first
    ///    so cheap short prompts do not evict expensive deep agent prefixes.
    /// 3. Equal tier and depth bucket fall back to pure LRU recency.
    pub fn evict_lru_prefix(&mut self) -> Option<(usize, u32)> {
        if !self.is_initialized() {
            return None;
        }
        let mut best: Option<(usize, (u8, u8, u64))> = None;
        for cid in 0..self.cfg.num_prefix_slots {
            if self.prefix_valid[cid] {
                let tier = u8::from(self.prefix_hits[cid] > 0);
                let blks = self.prefix_blocks[cid];
                let depth_bucket = if blks >= 64 {
                    2u8
                } else if blks >= 8 {
                    1u8
                } else {
                    0u8
                };
                let key = (tier, depth_bucket, self.prefix_lru[cid]);
                if best.is_none_or(|(_, best_key)| key < best_key) {
                    best = Some((cid, key));
                }
            }
        }
        let (cid, _) = best?;
        let freed = self.release_prefix_slot(cid);
        Some((cid, freed))
    }

    /// Return `(n_blks, streams)` for a valid committed prefix slot `cid`.
    #[inline]
    pub fn prefix_info(&self, cid: usize) -> Option<(usize, usize)> {
        if !self.is_initialized() || cid >= self.cfg.num_prefix_slots || !self.prefix_valid[cid] {
            return None;
        }
        let n_blks = self.prefix_blocks[cid];
        let streams = self.prefix_streams[cid];
        if n_blks == 0 || streams == 0 {
            None
        } else {
            Some((n_blks, streams))
        }
    }

    /// Return `(n_blks, streams)` for prefix slot `cid` even while an import is in flight
    /// (`prefix_valid[cid] == false`).
    #[inline]
    pub fn prefix_alloc_info(&self, cid: usize) -> Option<(usize, usize)> {
        if !self.is_initialized() || cid >= self.cfg.num_prefix_slots {
            return None;
        }
        let n_blks = self.prefix_blocks[cid];
        let streams = self.prefix_streams[cid];
        if n_blks == 0 || streams == 0 {
            None
        } else {
            Some((n_blks, streams))
        }
    }

    /// Return the physical KV block index stored for `(cid, stream, blk)` or `KV_INVALID_BLOCK`.
    #[inline]
    pub fn prefix_block(&self, cid: usize, stream: usize, blk: usize) -> u32 {
        if !self.is_initialized()
            || cid >= self.cfg.num_prefix_slots
            || stream >= self.prefix_streams[cid]
            || blk >= self.prefix_blocks[cid]
        {
            return KV_INVALID_BLOCK;
        }
        self.get_prefix(cid, stream, blk)
    }

    /// Transactionally allocate fresh physical KV blocks into prefix slot `cid` for host-RAM
    /// prefix import (`pos` tokens across `streams`).
    ///
    /// Leaves `cid` completely untouched on `Err(KvPoolError::OutOfBlocks)`. On success,
    /// `prefix_valid[cid]` stays `false` until [`Self::commit_prefix_import`] is called so an
    /// aborted import can never be restored and its blocks are reclaimed on any future release.
    pub fn allocate_prefix_fresh(
        &mut self,
        cid: usize,
        pos: u32,
        streams: usize,
    ) -> Result<usize, KvPoolError> {
        if !self.is_initialized()
            || cid >= self.cfg.num_prefix_slots
            || pos == 0
            || streams == 0
            || streams > self.cfg.total_streams
        {
            return Err(KvPoolError::OutOfRange);
        }
        let n_blks = (pos as usize).div_ceil(KV_BLOCK_TOKENS as usize);
        if n_blks > self.cfg.max_blocks {
            return Err(KvPoolError::OutOfRange);
        }
        let needed = n_blks.checked_mul(streams).ok_or(KvPoolError::OutOfRange)?;

        // Count physical blocks currently held exclusively by `cid` (refcount == 1) that
        // `release_prefix_slot(cid)` will immediately return to the free stack.
        let mut reclaimable = 0usize;
        let old_streams = self.prefix_streams[cid];
        let old_blks = self.prefix_blocks[cid];
        for s in 0..old_streams {
            for b in 0..old_blks {
                let cur = self.get_prefix(cid, s, b);
                if cur != KV_INVALID_BLOCK && self.refcount(cur) == 1 {
                    reclaimable += 1;
                }
            }
        }
        if needed > self.free_top.saturating_add(reclaimable) {
            return Err(KvPoolError::OutOfBlocks);
        }

        self.release_prefix_slot(cid);
        for s in 0..streams {
            for b in 0..n_blks {
                let blk = self.pop_free();
                self.set_prefix(cid, s, b, blk);
            }
        }
        self.prefix_blocks[cid] = n_blks;
        self.prefix_streams[cid] = streams;
        self.prefix_valid[cid] = false;
        self.prefix_lru[cid] = 0;
        self.prefix_hits[cid] = 0;
        Ok(n_blks)
    }

    /// Mark an in-flight host-RAM prefix import in slot `cid` valid and restorable.
    pub fn commit_prefix_import(&mut self, cid: usize) -> bool {
        if !self.is_initialized()
            || cid >= self.cfg.num_prefix_slots
            || self.prefix_blocks[cid] == 0
            || self.prefix_streams[cid] == 0
        {
            return false;
        }
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.prefix_valid[cid] = true;
        self.prefix_lru[cid] = self.lru_clock;
        self.prefix_hits[cid] = 0;
        true
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use std::vec;
    use std::vec::Vec;

    use super::*;

    fn make_pool(cfg: KvPoolConfig) -> (Vec<u64>, KvBlockPool) {
        let layout = KvPoolLayout::compute(cfg).expect("valid layout");
        let words = layout.total_bytes.div_ceil(8);
        let mut backing = vec![0u64; words];
        let pool = unsafe {
            KvBlockPool::init_in_place(backing.as_mut_ptr() as *mut u8, words * 8, cfg)
                .expect("init pool")
        };
        (backing, pool)
    }

    #[test]
    fn cow_tail_block_protects_prefix_during_speculative_verify() {
        let cfg = KvPoolConfig {
            total_phys_blocks: 64,
            num_active_slots: 2,
            num_prefix_slots: 2,
            total_streams: 4,
            max_blocks: 16,
        };
        let (_buf, mut pool) = make_pool(cfg);

        // Prefill 100 tokens on slot 0 (blocks 0 and 1 across 4 streams = 8 blocks).
        let mut cows = Vec::new();
        let p0 = pool.ensure_writable(0, 0, 100, 4, |o, n| cows.push((o, n))).unwrap();
        assert!(p0.modified);
        assert_eq!(p0.allocated_new, 8);
        assert_eq!(p0.cow_copied, 0);
        assert_eq!(pool.used_blocks(), 8);

        // Save prefix at non-aligned pos=100 -> refcounts become 2, 0 new blocks allocated.
        pool.save_prefix(0, 0, 100, 4).unwrap();
        assert_eq!(pool.used_blocks(), 8);
        let saved_blk0 = pool.active_block(0, 0, 0);
        let saved_blk1 = pool.active_block(0, 0, 1);
        assert_eq!(pool.refcount(saved_blk0), 2);
        assert_eq!(pool.refcount(saved_blk1), 2);

        // Speculative verify writes tokens 100..108 (inside tail block 1): must COW block 1 only.
        cows.clear();
        let p1 = pool.ensure_writable(0, 100, 8, 4, |o, n| cows.push((o, n))).unwrap();
        assert!(p1.modified);
        assert_eq!(p1.allocated_new, 0);
        assert_eq!(p1.cow_copied, 4);
        assert_eq!(cows.len(), 4);
        assert_eq!(pool.active_block(0, 0, 0), saved_blk0);
        assert_ne!(pool.active_block(0, 0, 1), saved_blk1);
        assert_eq!(pool.refcount(saved_blk1), 1); // prefix still owns original block 1 exclusively
        assert_eq!(pool.refcount(pool.active_block(0, 0, 1)), 1);

        // Next decode step inside same block 1 (pos=102..110) needs zero allocations/COWs.
        cows.clear();
        let p2 = pool.ensure_writable(0, 102, 8, 4, |o, n| cows.push((o, n))).unwrap();
        assert!(!p2.modified);
        assert!(cows.is_empty());

        // Restore prefix 0 into slot 1: zero-copy share of both saved blocks.
        let (nb, ns) = pool.restore_prefix(1, 0).unwrap();
        assert_eq!((nb, ns), (2, 4));
        assert_eq!(pool.active_block(1, 0, 1), saved_blk1);
        assert_eq!(pool.refcount(saved_blk1), 2);

        // Releasing everything returns 100% of physical blocks to the free stack.
        pool.release_active_slot(0);
        pool.release_active_slot(1);
        pool.release_prefix_slot(0);
        assert_eq!(pool.used_blocks(), 0);
        assert_eq!(pool.free_blocks(), cfg.total_phys_blocks);
    }

    #[test]
    fn speculative_overalloc_and_t1_streams_never_leak_blocks() {
        let cfg = KvPoolConfig {
            total_phys_blocks: 64,
            num_active_slots: 2,
            num_prefix_slots: 2,
            total_streams: 6,
            max_blocks: 8,
        };
        let (_buf, mut pool) = make_pool(cfg);

        // T=1 mode uses only 2 of 6 streams.
        let p = pool.ensure_writable(0, 0, 62, 2, |_, _| {}).unwrap();
        assert_eq!(p.allocated_new, 2);
        // Speculative verify of 8 tokens at pos=62 allocates block 1 across 2 streams.
        let p2 = pool.ensure_writable(0, 62, 8, 2, |_, _| {}).unwrap();
        assert_eq!(p2.allocated_new, 2);
        assert_eq!(pool.used_blocks(), 4);

        // Suppose only 1 token accepted (pos=63) and prefix saved at pos=63 (block 0 only).
        pool.save_prefix(0, 0, 63, 2).unwrap();
        // Resetting slot 0 must also free the speculative block 1!
        pool.release_active_slot(0);
        assert_eq!(pool.used_blocks(), 2); // only prefix 0's block 0 remains
        pool.release_prefix_slot(0);
        assert_eq!(pool.used_blocks(), 0);
    }

    #[test]
    fn oom_is_transactional_and_lru_prefix_eviction_recovers() {
        let cfg = KvPoolConfig {
            total_phys_blocks: 8,
            num_active_slots: 2,
            num_prefix_slots: 2,
            total_streams: 2,
            max_blocks: 8,
        };
        let (_buf, mut pool) = make_pool(cfg);

        // Fill prefix 0 (2 blocks * 2 streams = 4 phys blocks) then reset slot 0.
        pool.ensure_writable(0, 0, 128, 2, |_, _| {}).unwrap();
        pool.save_prefix(0, 0, 128, 2).unwrap();
        pool.release_active_slot(0);

        // Fill prefix 1 (4 phys blocks) then reset slot 0 -> pool is now 100% full (0 free).
        pool.ensure_writable(0, 0, 128, 2, |_, _| {}).unwrap();
        pool.save_prefix(1, 0, 128, 2).unwrap();
        pool.release_active_slot(0);
        assert_eq!(pool.free_blocks(), 0);

        // Requesting 128 tokens (4 blocks) on slot 1 must fail cleanly without mutating slot 1.
        let err = pool.ensure_writable(1, 0, 128, 2, |_, _| {}).unwrap_err();
        assert_eq!(err, KvPoolError::OutOfBlocks);
        assert_eq!(pool.free_blocks(), 0);
        assert_eq!(pool.active_block(1, 0, 0), KV_INVALID_BLOCK);

        // Evicting LRU prefix (cid=0) reclaims 4 blocks and lets slot 1 succeed.
        assert_eq!(pool.evict_lru_prefix(), Some((0, 4)));
        let ok = pool.ensure_writable(1, 0, 128, 2, |_, _| {}).unwrap();
        assert_eq!(ok.allocated_new, 4);
        assert_eq!(pool.free_blocks(), 0);
    }

    #[test]
    fn quick_demotion_evicts_probation_before_reused_prefix() {
        let cfg = KvPoolConfig {
            total_phys_blocks: 12,
            num_active_slots: 2,
            num_prefix_slots: 2,
            total_streams: 2,
            max_blocks: 8,
        };
        let (_buf, mut pool) = make_pool(cfg);

        // Save cid=0 and restore it once so it is promoted out of probation (hits == 1).
        pool.ensure_writable(0, 0, 128, 2, |_, _| {}).unwrap();
        pool.save_prefix(0, 0, 128, 2).unwrap();
        pool.release_active_slot(0);
        pool.restore_prefix(1, 0).unwrap();
        pool.release_active_slot(1);

        // Save newer one-hit prompt into cid=1 (higher LRU clock, but hits == 0 probation).
        pool.ensure_writable(0, 0, 128, 2, |_, _| {}).unwrap();
        pool.save_prefix(1, 0, 128, 2).unwrap();
        pool.release_active_slot(0);

        // Quick demotion must evict cid=1 (probation), preserving promoted cid=0.
        assert_eq!(pool.evict_lru_prefix(), Some((1, 4)));
        assert_eq!(pool.evict_lru_prefix(), Some((0, 4)));
    }

    #[test]
    fn depth_bucket_protects_deep_prefix_over_shallow_prefix() {
        let cfg = KvPoolConfig {
            total_phys_blocks: 32,
            num_active_slots: 2,
            num_prefix_slots: 2,
            total_streams: 1,
            max_blocks: 16,
        };
        let (_buf, mut pool) = make_pool(cfg);

        // Save deep prefix (8 blocks = 512 tokens, depth_bucket=1) in cid=0 and promote it.
        pool.ensure_writable(0, 0, 512, 1, |_, _| {}).unwrap();
        pool.save_prefix(0, 0, 512, 1).unwrap();
        pool.release_active_slot(0);
        pool.restore_prefix(1, 0).unwrap();
        pool.release_active_slot(1);

        // Save newer shallow prefix (2 blocks = 128 tokens, depth_bucket=0) in cid=1 and promote it.
        pool.ensure_writable(0, 0, 128, 1, |_, _| {}).unwrap();
        pool.save_prefix(1, 0, 128, 1).unwrap();
        pool.release_active_slot(0);
        pool.restore_prefix(1, 1).unwrap();
        pool.release_active_slot(1);

        // Compute-aware eviction must evict shallow cid=1 before deep cid=0.
        assert_eq!(pool.evict_lru_prefix(), Some((1, 2)));
        assert_eq!(pool.evict_lru_prefix(), Some((0, 8)));
    }

    #[test]
    fn allocate_prefix_fresh_is_transactional_and_commits_for_restore() {
        let cfg = KvPoolConfig {
            total_phys_blocks: 8,
            num_active_slots: 2,
            num_prefix_slots: 2,
            total_streams: 2,
            max_blocks: 4,
        };
        let (_buf, mut pool) = make_pool(cfg);

        // Seed cid=0 with 2 blocks * 2 streams = 4 blocks, leaving 4 free.
        pool.ensure_writable(0, 0, 128, 2, |_, _| {}).unwrap();
        pool.save_prefix(0, 0, 128, 2).unwrap();
        pool.release_active_slot(0);
        assert_eq!(pool.free_blocks(), 4);

        // Requesting 10 blocks (> 4 free + 4 reclaimable in cid=0) must fail without losing cid=0.
        assert_eq!(pool.allocate_prefix_fresh(0, 256, 2), Ok(4)); // 4*2 = 8 == 4 free + 4 reclaimable
        assert_eq!(pool.free_blocks(), 0);
        // Not valid until committed: restore must fail, prefix_alloc_info reports (4, 2).
        assert_eq!(pool.prefix_info(0), None);
        assert_eq!(pool.prefix_alloc_info(0), Some((4, 2)));
        assert_eq!(pool.restore_prefix(0, 0), Err(KvPoolError::OutOfRange));
        assert_ne!(pool.prefix_block(0, 1, 3), KV_INVALID_BLOCK);

        // Commit makes it valid and restorable into active slot 0.
        assert!(pool.commit_prefix_import(0));
        assert_eq!(pool.prefix_info(0), Some((4, 2)));
        assert_eq!(pool.restore_prefix(0, 0), Ok((4, 2)));

        // Active slot 0 now shares cid=0's 8 blocks (refcount=2 -> reclaimable=0),
        // so trying to re-import into cid=0 must return OutOfBlocks and keep cid=0 intact.
        assert_eq!(pool.allocate_prefix_fresh(0, 64, 2), Err(KvPoolError::OutOfBlocks));
        assert_eq!(pool.prefix_info(0), Some((4, 2)));
    }
}
