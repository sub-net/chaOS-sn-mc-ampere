//! Single-threaded GPU scheduler owning `ShmClient`.
//!
//! Dispatches:
//! - `c = 1` solo fast path: TC prefill + GDDR7 prefix cache + DFlash2 / host suffix speculative decode
//! - `c = 2..MAX_BATCH_SLOTS` continuous batching: multi-slot `STEP_MODE_MB_*` sharing weight reads

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use inference::ipc::{MAX_BATCH_SLOTS, SamplingParams};

use crate::model_store::{ClockApplyResp, MappedModel, ShmClient, VisionPayload, VisionSpan, advance_ple};
use crate::server::ProxyMetrics;
use crate::suffix_drafter::{DraftSource, SuffixDrafter};
use crate::vision::PreprocessedImage;

pub struct PendingVision {
    pub images: Vec<(usize, PreprocessedImage)>,
    pub pos_thw: Vec<[u32; 3]>,
    pub rope_delta: i32,
}

pub enum JobEvent {
    PrefillDone {
        ttft_ms: f64,
        prefill_gpu_ns: u64,
        cached_tokens: usize,
        cache_restore_ms: f64,
    },
    Token {
        tok: u32,
        gpu_ns: u64,
        spec_round_inc: u32,
        spec_acc_inc: u32,
    },
    Done {
        finish_reason: &'static str,
    },
    Error(String),
}

pub struct ClockJob {
    pub gpc_mhz: i32,
    pub mem_eff_mhz: i32,
    pub probe_only: bool,
    pub gpc_max_wire: u32,
    pub reply_tx: mpsc::Sender<Result<ClockApplyResp, String>>,
}

pub struct PowerJob {
    pub target_mw: u32,
    pub reply_tx: mpsc::Sender<Result<u32, String>>,
}

pub enum SchedulerMsg {
    Chat(ChatJob),
    Clocks(ClockJob),
    Power(PowerJob),
}

pub struct ChatJob {
    pub prompt_tokens: Vec<u32>,
    pub vision: Option<PendingVision>,
    pub split_points: Vec<usize>,
    pub tool_templates: Vec<Vec<u32>>,
    pub drafter: SuffixDrafter,
    pub initial_pmi_table: Option<Vec<u8>>,
    pub max_tokens: u32,
    pub sampling: SamplingParams,
    pub seed: u64,
    pub loop_depth: u32,
    pub eos_id: u32,
    pub stop_tokens: &'static [u32],
    pub created_at: Instant,
    pub cancelled: Arc<AtomicBool>,
    pub tx: mpsc::Sender<JobEvent>,
}

enum SlotPhase {
    Prefill {
        next_idx: usize,
        cached_tokens: usize,
        restore_ns: u64,
        prefill_gpu_ns: u64,
        checkpoints: Vec<usize>,
        cp_idx: usize,
    },
    Decode {
        last_tok: u32,
    },
}

#[derive(Clone, Copy)]
struct FinishOutcome {
    reason: &'static str,
    clean_save: bool,
}

impl FinishOutcome {
    const fn new(reason: &'static str, clean_save: bool) -> Self {
        Self { reason, clean_save }
    }
}

struct ActiveJob {
    slot_id: u32,
    slot_max_seq: usize,
    job: ChatJob,
    phase: SlotPhase,
    prev2: u32,
    prev1: u32,
    comp_tokens: u32,
    df_ema_acc: f32,
    nc_spec_depth: u32,
    nc_spec_full_streak: u8,
    nc_spec_ema: f32,
    solo_pos_acc: [f32; 7],
    solo_pos_obs: [u32; 7],
    pmi_next_refresh: u32,
    committed_tokens: Vec<u32>,
    drafter: SuffixDrafter,
}

impl ActiveJob {
    /// Right-censored `CurveK` (`arxiv:2612.05252`) per-position acceptance update for solo decode.
    fn observe_solo_curvek(&mut self, verify_batch: usize, accepted: usize) {
        let n_drafts = verify_batch.saturating_sub(1).min(7);
        for j in 0..n_drafts {
            let obs = if j + 1 < accepted {
                1.0f32
            } else if j + 1 == accepted {
                0.0f32
            } else {
                break; // right-censored positions >= first rejection
            };
            let n = self.solo_pos_obs[j];
            let alpha = if n < 4 { 0.35 } else { 0.15 };
            self.solo_pos_acc[j] = if n == 0 {
                obs
            } else {
                (1.0 - alpha) * self.solo_pos_acc[j] + alpha * obs
            };
            self.solo_pos_obs[j] = n.saturating_add(1);
        }
    }
    /// Commit a speculative round's accepted tokens, emit `JobEvent::Token`s, and return a
    /// finish outcome if the job stopped, hit `max_tokens`/`slot_max_seq`, or aborted.
    #[allow(clippy::too_many_arguments)]
    fn apply_spec_tokens(
        &mut self,
        anchor_tok: u32,
        toks: &[u32],
        np2: u32,
        np1: u32,
        first_gpu_ns: u64,
        host_draft_enabled: bool,
    ) -> Option<FinishOutcome> {
        self.prev2 = np2;
        self.prev1 = np1;
        let n_toks = toks.len();
        self.committed_tokens.push(anchor_tok);
        self.committed_tokens.extend_from_slice(&toks[..n_toks.saturating_sub(1)]);
        if host_draft_enabled {
            self.drafter.append(&[anchor_tok]);
            if n_toks > 1 {
                self.drafter.append(&toks[..n_toks - 1]);
            }
        }
        for (ti, &t) in toks.iter().enumerate() {
            if self.job.stop_tokens.contains(&t) {
                return Some(FinishOutcome::new("stop", ti + 1 == n_toks));
            }
            self.comp_tokens += 1;
            let send_res = self.job.tx.send(JobEvent::Token {
                tok: t,
                gpu_ns: if ti == 0 { first_gpu_ns } else { 0 },
                spec_round_inc: if ti == 0 { 1 } else { 0 },
                spec_acc_inc: if ti == 0 { n_toks as u32 } else { 0 },
            });
            if send_res.is_err() {
                return Some(FinishOutcome::new("abort", false));
            }
            self.phase = SlotPhase::Decode { last_tok: t };
            if self.comp_tokens >= self.job.max_tokens
                || (self.job.prompt_tokens.len() + self.comp_tokens as usize) >= self.slot_max_seq
            {
                return Some(FinishOutcome::new("length", ti + 1 == n_toks));
            }
        }
        None
    }

    /// Commit one single-token decode step, emit `JobEvent::Token`, and return a finish outcome
    /// if the job stopped, hit `max_tokens`/`slot_max_seq`, or aborted.
    fn apply_single_token(
        &mut self,
        cur_tok: u32,
        next_tok: u32,
        np2: u32,
        np1: u32,
        gpu_ns: u64,
        host_draft_enabled: bool,
    ) -> Option<FinishOutcome> {
        self.prev2 = np2;
        self.prev1 = np1;
        self.committed_tokens.push(cur_tok);
        if host_draft_enabled {
            self.drafter.append(&[cur_tok]);
        }
        if self.job.stop_tokens.contains(&next_tok) {
            return Some(FinishOutcome::new("stop", true));
        }
        self.comp_tokens += 1;
        let send_res = self.job.tx.send(JobEvent::Token {
            tok: next_tok,
            gpu_ns,
            spec_round_inc: 0,
            spec_acc_inc: 0,
        });
        if send_res.is_err() {
            return Some(FinishOutcome::new("abort", false));
        }
        self.phase = SlotPhase::Decode { last_tok: next_tok };
        if self.comp_tokens >= self.job.max_tokens
            || self.committed_tokens.len() + 1 >= self.slot_max_seq
        {
            return Some(FinishOutcome::new("length", true));
        }
        None
    }
}

pub(crate) fn make_job_drafter(
    prompt_tokens: &[u32],
    tool_templates: Vec<Vec<u32>>,
    max_tokens: u32,
    digit0: Option<u32>,
    enabled: bool,
    is_glimmer: bool,
) -> SuffixDrafter {
    let cap = if enabled {
        prompt_tokens.len().saturating_add(max_tokens as usize).clamp(2048, 32_768)
    } else {
        64
    };
    let mut drafter = SuffixDrafter::new(3, 64, cap, digit0);
    // On Glimmer, host suffix tokens are grafted non-preemptively after 8 best-first DFlash-2
    // nodes (`k_gl_df_tree_build`, `slen >= 4`), so `cons_single = 5` boosts code/quote grafts
    // without wasting verify rounds like preemptive host drafting (`cons_single = 8`).
    drafter.set_consensus(if is_glimmer { 5 } else { 8 });
    if enabled {
        drafter.append(prompt_tokens);
        if !tool_templates.is_empty() {
            drafter.set_grammar_templates(tool_templates);
        }
    }
    drafter
}

/// First in-decode PMI refresh threshold for short prompts that started with an empty table.
const PMI_SHORT_REFRESH_TOK: u32 = 128;
/// Subsequent periodic in-decode PMI refresh cadence (generated tokens).
const PMI_REFRESH_INTERVAL_TOK: u32 = 512;

/// Return the next refresh threshold when `comp_tokens` crosses `next_refresh`, else `None`.
#[inline]
fn should_refresh_pmi(comp_tokens: u32, next_refresh: u32) -> Option<u32> {
    if comp_tokens >= next_refresh {
        Some(comp_tokens.saturating_add(PMI_REFRESH_INTERVAL_TOK))
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum B0PrefillStepPlan {
    PfLarge { end: usize },
    SlotPrefill { end: usize, is_last: bool },
}

/// Plan the next `B0` prefill chunk. On Glimmer, when no checkpoint precedes `plen` and the
/// remaining tail fits within `tc_chunk.min(256)`, fuse prefill + final-token sampling into ONE
/// `step_slot_prefill` pass (`g_prefill_b128_sample`/`g_prefill_b256_sample`) instead of
/// `pf_large(rem-1)` + cooldown + `decode1` (or two 64-tok passes for `rem = 65..=96`).
fn plan_b0_prefill_step(
    is_glimmer: bool,
    next_idx: usize,
    plen: usize,
    next_cp: Option<usize>,
    pf_cap: usize,
    tc_chunk: usize,
) -> B0PrefillStepPlan {
    let target_end = next_cp.unwrap_or(plen);
    let rem = plen.saturating_sub(next_idx);
    if is_glimmer && next_cp.is_none() && rem <= tc_chunk.min(256) {
        return B0PrefillStepPlan::SlotPrefill {
            end: plen,
            is_last: true,
        };
    }
    let tc_target = next_cp.unwrap_or_else(|| plen.saturating_sub(1));
    let tc_avail = tc_target.saturating_sub(next_idx);
    if pf_cap >= 96 && tc_avail >= 96 {
        B0PrefillStepPlan::PfLarge {
            end: next_idx + tc_avail.min(tc_chunk),
        }
    } else {
        let fallback_cap = if is_glimmer { 128 } else { 64 };
        let end = (next_idx + fallback_cap).min(target_end);
        B0PrefillStepPlan::SlotPrefill {
            end,
            is_last: end == plen,
        }
    }
}

/// Emit `PrefillDone` + the first sampled token and report whether the job should enter
/// `Decode` (`true`) or has already finished/aborted (`false`).
fn emit_prefill_first_token(
    job: &ChatJob,
    slot_max_seq: usize,
    first_tok: u32,
    prefill_gpu_ns: u64,
    cached_tokens: usize,
    restore_ns: u64,
) -> bool {
    let ttft_ms = job.created_at.elapsed().as_secs_f64() * 1e3;
    let _ = job.tx.send(JobEvent::PrefillDone {
        ttft_ms,
        prefill_gpu_ns,
        cached_tokens,
        cache_restore_ms: (restore_ns as f64) * 1e-6,
    });
    if job.stop_tokens.contains(&first_tok) {
        let _ = job.tx.send(JobEvent::Done { finish_reason: "stop" });
        return false;
    }
    let send_res = job.tx.send(JobEvent::Token {
        tok: first_tok,
        gpu_ns: 0,
        spec_round_inc: 0,
        spec_acc_inc: 0,
    });
    if send_res.is_err() {
        return false;
    }
    if job.max_tokens <= 1 || job.prompt_tokens.len() + 1 >= slot_max_seq {
        let _ = job.tx.send(JobEvent::Done { finish_reason: "length" });
        return false;
    }
    true
}

/// Target GPU time for an interleaved `B0` prefill chunk while decoders are streaming (450 ms on GA102).
/// Calibrated to GA102 `Nvfp4GemmPf` (`BM=128`): `B=384` (`3 * BM=128`) runs ~360-405 ms (~1,000-1,035 tok/s,
/// +7-9% over `B=256`'s 949 tok/s p50) at <65k, stepping down to `B=256` (~270-370 ms) and `B=128` on overrun,
/// avoiding the `B=96` 25% tile-waste cliff (~464 tok/s).
const B0_TARGET_NS: u64 = 450_000_000;
/// GPU time quantum per `Case B` decode round after a `B0` prefill chunk (105 ms on GA102):
/// yields 2 rounds after a ~220 ms `B=256` chunk and 3 rounds after a ~330 ms deep-context chunk
/// (~30 tok/s live stream during concurrent prefill while keeping ~600-850 tok/s wall prefill).
const B0_COOLDOWN_UNIT_NS: u64 = 105_000_000;
/// Maximum remaining tokens for a short prompt or deep prefix hit to preempt a long cold prefill.
/// 8,192 tokens (~7 s) lets `<8k` prompts finish in seconds instead of waiting 100s+ behind a 100k miss.
const B0_FAST_HIT_REM_TOK: usize = 8_192;
/// Maximum remaining tokens for a fast prefix-hit tail eligible for zero-cooldown batch join.
const B0_FAST_TAIL_REM_TOK: usize = 64;
/// Maximum GPU step latency (45 ms) for a finished tail prefill to chain another fast tail without
/// waiting for a decode cooldown round.
const B0_FAST_TAIL_NS: u64 = 45_000_000;
/// Cap consecutive zero-cooldown fast-tail joins so active decoders stay responsive (< 180 ms).
const B0_MAX_FAST_CHAIN: u32 = 4;
/// Maximum consecutive fast-hit preemptions before serving one chunk of the FIFO head.
/// Kept low (`3`) so a cold 20K first-turn prefill inside `SlotPhase::Prefill` gets >= 25% of
/// prefill turns instead of starving for 500-650 s behind warm cached turns.
const B0_MAX_FAST_PREEMPTS: u32 = 3;
/// Maximum consecutive ORAS VRAM-resident / fast-hit admission bypasses before admitting FIFO head.
/// Set to `1` (1:1 alternation between VRAM-hot fast-hits and FIFO head, no age cliff) so every
/// queued cold first-turn advances 1 slot every 2 completions (bounding TTFT p99/max) while still
/// prioritizing VRAM-resident turns to keep parks minimal.
const ORAS_MAX_BYPASS: u32 = 1;
/// SLOWeave (`arxiv:2609.07883`) multiplicative safety margin (`delta = 8%`) for deadline chunking.
const SLOWEAVE_SAFETY_MARGIN: f64 = 1.08;

/// Online monotone prefill iteration-cost model (`SLOWeave`, `arxiv:2609.07883`, Algorithm 1).
/// Tracks short-context (`0` tok) and deep-context (`65,536` tok) per-token GPU latency EMAs
/// from real `step_slot_pf_large` timings and selects the largest `BM=128`-aligned chunk
/// (`128..=384`) predicted to finish within `budget_ns` (including safety margin `delta`),
/// replacing 1-bit overrun ping-pong with smooth context- and load-aware chunking.
#[derive(Clone, Copy, Debug)]
struct B0PrefillCostModel {
    overhead_ns: f64,
    short_ns_per_tok: f64,
    deep_ns_per_tok: f64,
    observations: u64,
}

impl B0PrefillCostModel {
    fn new() -> Self {
        Self {
            overhead_ns: 15_000_000.0,
            // Calibrated to GA102 RTX 3090 (~1,315 tok/s short ctx, ~850 tok/s at 65k ctx).
            short_ns_per_tok: 760_000.0,
            deep_ns_per_tok: 1_180_000.0,
            observations: 0,
        }
    }

    #[inline]
    fn ns_per_tok_at(&self, ctx_len: usize) -> f64 {
        let frac = (ctx_len as f64) / 65_536.0;
        let slope = (self.deep_ns_per_tok - self.short_ns_per_tok).max(0.0);
        self.short_ns_per_tok + slope * frac
    }

    #[inline]
    fn predict_ns(&self, chunk_toks: usize, ctx_len: usize) -> f64 {
        self.overhead_ns + (chunk_toks as f64) * self.ns_per_tok_at(ctx_len)
    }

    fn observe(&mut self, chunk_toks: usize, ctx_len: usize, dt_ns: u64) {
        if chunk_toks < 64 || dt_ns == 0 {
            return;
        }
        let eff_ns = ((dt_ns as f64) - self.overhead_ns).max(1.0);
        let obs_per_tok = (eff_ns / (chunk_toks as f64)).clamp(150_000.0, 6_000_000.0);
        let alpha = if self.observations < 4 { 0.40 } else { 0.25 };
        if ctx_len < 32_768 {
            self.short_ns_per_tok = (1.0 - alpha) * self.short_ns_per_tok + alpha * obs_per_tok;
            if self.deep_ns_per_tok < self.short_ns_per_tok {
                self.deep_ns_per_tok = self.short_ns_per_tok;
            }
        } else {
            // Normalize observation at `ctx_len` back to the 65,536-token anchor point.
            let frac = ((ctx_len as f64) / 65_536.0).clamp(0.5, 2.0);
            let implied_deep =
                self.short_ns_per_tok + ((obs_per_tok - self.short_ns_per_tok) / frac);
            let clamped = implied_deep.clamp(self.short_ns_per_tok, 6_000_000.0);
            self.deep_ns_per_tok = (1.0 - alpha) * self.deep_ns_per_tok + alpha * clamped;
        }
        self.observations += 1;
    }

    /// Select the largest `BM=128`-aligned chunk in `{128, 256, 384}` (capped by `pf_cap`) whose
    /// predicted latency with safety margin fits within `budget_ns` while decoders are active.
    fn pick_chunk_cap(
        &self,
        pf_cap: usize,
        next_idx: usize,
        has_active_decoders: bool,
        budget_ns: u64,
    ) -> usize {
        if !has_active_decoders {
            return pf_cap;
        }
        let max_interleaved = pf_cap.min(384);
        let limit = budget_ns as f64;
        for &cand in &[384usize, 256, 128] {
            if cand <= max_interleaved
                && self.predict_ns(cand, next_idx) * SLOWEAVE_SAFETY_MARGIN <= limit
            {
                return cand;
            }
        }
        max_interleaved.min(128)
    }
}

/// Candidate entry for ORAS (`arxiv:2612.31797`) VRAM-resident waiting-queue admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WaitingAdmissionCandidate {
    queue_idx: usize,
    rem_tokens: usize,
    matched_len: usize,
    in_vram: bool,
    is_pinned_system: bool,
}

/// Choose which eligible waiting job to admit next (ORAS VRAM-resident bypass + fast-hit bypass):
/// 1. Respect hard starvation bound `ORAS_MAX_BYPASS`: admit FIFO head once reached.
/// 2. Prefer waiting jobs whose best prefix match is an evictable (non-pinned-system) fast hit
///    still hot in VRAM (`in_vram && !is_pinned_system && rem_tokens <= B0_FAST_HIT_REM_TOK`) so
///    resident VRAM KV is consumed before eviction without letting cold prompts matching only a
///    Tier-2 pinned shared system prompt hijack ORAS ahead of DDR5 warm hits.
/// 3. Otherwise, when FIFO head is a long uncached miss (`rem > B0_FAST_HIT_REM_TOK`), let a
///    short or DDR5-cached fast hit (`rem <= B0_FAST_HIT_REM_TOK`) bypass it.
fn select_waiting_admission_index(
    candidates: &[WaitingAdmissionCandidate],
    bypasses: u32,
) -> Option<(usize, bool)> {
    let &fifo = candidates.first()?;
    if bypasses >= ORAS_MAX_BYPASS {
        return Some((fifo.queue_idx, false));
    }
    if let Some(&best_vram) = candidates
        .iter()
        .filter(|c| {
            c.in_vram
                && !c.is_pinned_system
                && c.matched_len > 0
                && c.rem_tokens <= B0_FAST_HIT_REM_TOK
        })
        .min_by_key(|c| (c.rem_tokens, std::cmp::Reverse(c.matched_len), c.queue_idx))
    {
        return Some((best_vram.queue_idx, best_vram.queue_idx != fifo.queue_idx));
    }
    if fifo.rem_tokens > B0_FAST_HIT_REM_TOK
        && let Some(&best_fast) = candidates
            .iter()
            .filter(|c| c.rem_tokens <= B0_FAST_HIT_REM_TOK)
            .min_by_key(|c| (c.rem_tokens, c.queue_idx))
        && best_fast.queue_idx != fifo.queue_idx
    {
        return Some((best_fast.queue_idx, true));
    }
    Some((fifo.queue_idx, false))
}

/// Number of `Case B` decode rounds to run after a `B0` prefill step that took `dt_ns` while
/// decoders are streaming: `< 210 ms` keeps 1:1 alternation; heavier steps yield 2..=3 rounds so
/// active solo (`L=1`) decoders stay at full wall speed (~40 tok/s) and clear slots cleanly
/// without spiraling into congestion-collapsed multi-batch queues.
#[inline]
fn b0_cooldown_for_load(dt_ns: u64, _n_decoders: usize, _n_prefillers: usize) -> u32 {
    ((dt_ns / B0_COOLDOWN_UNIT_NS) as u32).clamp(1, 3)
}

/// Choose the next prefilling slot index from `(index, remaining_tokens)` pairs.
/// Allows ultra-short fast tails (`<= B0_FAST_TAIL_REM_TOK`, bounded by `B0_MAX_FAST_CHAIN = 4`)
/// to join `Case B` decode immediately, and otherwise prefers short prefix hits
/// (`remaining <= B0_FAST_HIT_REM_TOK`) with a hard `B0_MAX_FAST_PREEMPTS` cap so long cold misses
/// never starve.
fn select_b0_prefill_candidate(
    candidates: &[(usize, usize)],
    fast_preempts: u32,
    fast_chain: u32,
) -> Option<(usize, bool)> {
    let &(fifo_idx, _) = candidates.first()?;
    if fast_chain < B0_MAX_FAST_CHAIN
        && let Some(&(tail_idx, _)) = candidates
            .iter()
            .filter(|&&(_, rem)| rem <= B0_FAST_TAIL_REM_TOK)
            .min_by_key(|&&(idx, rem)| (rem, idx))
        && tail_idx != fifo_idx
    {
        return Some((tail_idx, true));
    }
    if fast_preempts < B0_MAX_FAST_PREEMPTS
        && let Some(&(best_idx, _)) = candidates
            .iter()
            .filter(|&&(_, rem)| rem <= B0_FAST_HIT_REM_TOK)
            .min_by_key(|&&(idx, rem)| (rem, idx))
        && best_idx != fifo_idx
    {
        return Some((best_idx, true));
    }
    Some((fifo_idx, false))
}

/// Piecewise-linear acceptance probability `q = cal(j, p)` for DFlash2 draft position `j in 0..7`
/// across 11 confidence bins `p = i / 10` (calibrated from QEngine `[q4-dfl-adapt]` on Qwen4-35B-A3B).
const DF2_CONF_CAL: [[f32; 11]; 7] = [
    [0.050, 0.062, 0.098, 0.188, 0.290, 0.353, 0.445, 0.535, 0.625, 0.804, 0.919],
    [0.050, 0.060, 0.096, 0.185, 0.252, 0.324, 0.434, 0.532, 0.643, 0.816, 0.935],
    [0.050, 0.060, 0.069, 0.075, 0.202, 0.367, 0.440, 0.497, 0.641, 0.853, 0.950],
    [0.050, 0.060, 0.088, 0.162, 0.256, 0.320, 0.422, 0.539, 0.665, 0.842, 0.936],
    [0.050, 0.060, 0.088, 0.166, 0.260, 0.339, 0.441, 0.539, 0.641, 0.827, 0.953],
    [0.050, 0.060, 0.088, 0.166, 0.260, 0.339, 0.441, 0.539, 0.641, 0.826, 0.950],
    [0.050, 0.060, 0.088, 0.166, 0.260, 0.339, 0.441, 0.539, 0.641, 0.828, 0.954],
];

/// Concave relative step cost `cost[k]` for verifying `k` drafts (`k = 0`: `decode_one`,
/// `k = 1..=7`: `ver(k+1)`). Calibrated to live GB202 `ver8 / dec1 ~= 1.94x` and updated online
/// via per-batch GPU timing EMA inside [`Scheduler`].
const DF2_STEP_COSTS: [f32; 8] = [1.00, 1.35, 1.48, 1.59, 1.69, 1.78, 1.86, 1.94];

#[inline]
fn df2_calibrated_accept(pos: usize, conf: f32) -> f32 {
    let x = conf.clamp(0.0, 1.0) * 10.0;
    let i = (x as usize).min(9);
    let frac = x - (i as f32);
    let row = &DF2_CONF_CAL[pos.min(6)];
    row[i] + (row[i + 1] - row[i]) * frac
}

/// Pick draft count `k in 0..=max_k` maximizing `E_k / costs[k]`, blending `DF2_CONF_CAL`
/// with per-session right-censored empirical `CurveK` (`arxiv:2612.05252`) acceptance rates.
fn pick_adaptive_df2_k_curvek(
    confs: &[f32; 7],
    max_k: usize,
    costs: &[f32; 8],
    emp_acc: &[f32; 7],
    emp_obs: &[u32; 7],
) -> usize {
    let limit = max_k.min(7);
    let mut survival = 1.0f32;
    let mut expected = 1.0f32;
    let mut best_k = 0usize;
    let mut best_rate = 1.0 / costs[0].max(1e-3);
    for j in 0..limit {
        let p_cal = df2_calibrated_accept(j, confs[j]);
        let n = emp_obs[j] as f32;
        let p_eff = if n > 0.0 {
            let w = (n / (n + 10.0)).min(0.55);
            (1.0 - w) * p_cal + w * emp_acc[j]
        } else {
            p_cal
        };
        survival *= p_eff;
        expected += survival;
        let k = j + 1;
        let rate = expected / costs[k].max(1e-3);
        if rate > best_rate {
            best_rate = rate;
            best_k = k;
        }
    }
    best_k
}

#[cfg(test)]
fn pick_adaptive_df2_k(confs: &[f32; 7], max_k: usize) -> usize {
    pick_adaptive_df2_k_curvek(confs, max_k, &DF2_STEP_COSTS, &[0.5; 7], &[0; 7])
}

/// Online batched throughput-curve estimator (`CurveK`, arxiv:2612.05252) for `Case B` (`B=2..8`).
/// Estimates right-censored per-position acceptance `pos_accept[0..7]` from verifier depths and
/// per-`(batch_size, k_blk)` GPU step latency EMA, selecting `k_blk in 1..=max_k` maximizing
/// `E[accepted(k_blk)] / T_step(B, k_blk)`.
struct CurveKTracker {
    pos_accept: [f32; 7],
    step_us: [[f32; 8]; MAX_BATCH_SLOTS],
    rounds: u64,
}

impl CurveKTracker {
    fn new() -> Self {
        let mut step_us = [[0.0f32; 8]; MAX_BATCH_SLOTS];
        for (bi, row) in step_us.iter_mut().enumerate() {
            let b = (bi + 1) as f32;
            // Base per-step latency prior grows weakly with B (`~7 ms` at B=1, `~10 ms` at B=8),
            // scaled by total verify tokens `(1 + 0.14 * B * (k - 1))` until live EMA calibrates.
            let base = 6800.0 + 380.0 * (b - 1.0);
            for (ki, cell) in row.iter_mut().enumerate() {
                let k = (ki + 1) as f32;
                let draft_overhead = if ki == 0 { 0.0 } else { 700.0 + 90.0 * b };
                *cell = base * (1.0 + 0.13 * (k - 1.0) * (1.0 + 0.18 * (b - 1.0))) + draft_overhead;
            }
        }
        Self {
            pos_accept: [0.74, 0.58, 0.45, 0.35, 0.28, 0.22, 0.18],
            step_us,
            rounds: 0,
        }
    }

    #[inline]
    fn expected_tokens(&self, k_blk: usize) -> f32 {
        let mut survival = 1.0f32;
        let mut expected = 1.0f32;
        for &p in self.pos_accept.iter().take(k_blk.saturating_sub(1).min(7)) {
            survival *= p.clamp(0.02, 0.99);
            expected += survival;
        }
        expected
    }

    fn pick_k_blk(&mut self, l_cnt: usize, max_k_blk: usize) -> usize {
        let b_idx = l_cnt.saturating_sub(1).min(MAX_BATCH_SLOTS - 1);
        let cap = max_k_blk.clamp(1, 8);
        let mut best_k = 1usize;
        let mut best_rate = 0.0f32;
        for k in 1..=cap {
            let rate = self.expected_tokens(k) / self.step_us[b_idx][k - 1].max(100.0);
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
        self.rounds = self.rounds.wrapping_add(1);
        // Periodic right-censor exploration (+1 every 16 rounds) so higher draft depths stay calibrated.
        if (self.rounds & 0xF) == 0 && best_k < cap {
            best_k += 1;
        }
        best_k
    }

    fn observe_step_us(&mut self, l_cnt: usize, k_blk: usize, dt_us: f32) {
        if dt_us <= 100.0 || k_blk == 0 || k_blk > 8 {
            return;
        }
        let b_idx = l_cnt.saturating_sub(1).min(MAX_BATCH_SLOTS - 1);
        let slot = &mut self.step_us[b_idx][k_blk - 1];
        *slot = 0.80 * *slot + 0.20 * dt_us;
    }

    fn observe_round(&mut self, l_cnt: usize, k_blk: usize, accepted_per_lane: &[usize], dt_us: f32) {
        self.observe_step_us(l_cnt, k_blk, dt_us);
        let n_drafts = k_blk.saturating_sub(1).min(7);
        for &acc in accepted_per_lane {
            for j in 0..n_drafts {
                let obs = if j + 1 < acc {
                    1.0f32
                } else if j + 1 == acc {
                    0.0f32
                } else {
                    break; // right-censored
                };
                self.pos_accept[j] = 0.90 * self.pos_accept[j] + 0.10 * obs;
            }
        }
    }
}

struct Scheduler {
    model: Arc<MappedModel>,
    client: ShmClient,
    digit0: Option<u32>,
    metrics: Arc<ProxyMetrics>,
    max_slots: usize,
    slot0_max_seq: usize,
    extra_slot_max_seq: usize,
    use_dflash2: bool,
    nc_df_verify_b: u32,
    spec_draft_len: usize,
    has_ple: bool,
    adaptive_df2: bool,
    df2_cost_us: [f32; 8],
    curvek_mb: CurveKTracker,
    host_draft_enabled: bool,
    free_slots: [bool; MAX_BATCH_SLOTS],
    waiting: VecDeque<ChatJob>,
    active: Vec<ActiveJob>,
    rr_prefer_t1: bool,
    b0_decode_cooldown: u32,
    b0_fast_chain: u32,
    b0_cost_model: B0PrefillCostModel,
    b0_fast_preempts: u32,
    oras_bypasses: u32,
}

impl Scheduler {
    fn new(
        model: Arc<MappedModel>,
        client: ShmClient,
        digit0: Option<u32>,
        host_draft_enabled: bool,
        metrics: Arc<ProxyMetrics>,
    ) -> Self {
        let _ = digit0;
        let max_slots = client.active_slot_count().clamp(1, MAX_BATCH_SLOTS);
        let slot0_max_seq = client.max_seq_len() as usize;
        let extra_slot_max_seq = slot0_max_seq.min(client.aux_slot_max_seq());
        let use_dflash2 = model.has_dflash2();
        let nc_df_verify_b: u32 = if model.nc_has_dflash2() {
            std::env::var("CHAOS_NC_DF_B")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map(|v| if v == 0 { 0 } else { v.clamp(2, 16) })
                .unwrap_or(16)
        } else {
            0
        };
        if nc_df_verify_b > 0 {
            eprintln!(
                "[sched] NemoChonk DFlash-2 enabled (verify_b={}, override via CHAOS_NC_DF_B=0|2..16)",
                nc_df_verify_b
            );
        }
        let spec_draft_len = model.spec_draft_len();
        let has_ple = model.has_ple();
        let adaptive_df2 = use_dflash2;
        let mut free_slots = [false; MAX_BATCH_SLOTS];
        for s in free_slots.iter_mut().take(max_slots) {
            *s = true;
        }
        let mut df2_cost_us = [0.0f32; 8];
        for (k, c) in DF2_STEP_COSTS.iter().enumerate() {
            df2_cost_us[k] = 6600.0 * c;
        }
        Self {
            model,
            client,
            digit0,
            metrics,
            max_slots,
            slot0_max_seq,
            extra_slot_max_seq,
            use_dflash2,
            nc_df_verify_b,
            spec_draft_len,
            has_ple,
            adaptive_df2,
            df2_cost_us,
            curvek_mb: CurveKTracker::new(),
            host_draft_enabled,
            free_slots,
            waiting: VecDeque::new(),
            active: Vec::with_capacity(max_slots),
            rr_prefer_t1: false,
            b0_decode_cooldown: 0,
            b0_fast_chain: 0,
            b0_cost_model: B0PrefillCostModel::new(),
            b0_fast_preempts: 0,
            oras_bypasses: 0,
        }
    }

    fn handle_msg(&mut self, msg: SchedulerMsg) {
        match msg {
            SchedulerMsg::Chat(j) => {
                if !j.cancelled.load(Ordering::Relaxed) {
                    self.waiting.push_back(j);
                }
            }
            SchedulerMsg::Clocks(cj) => {
                let res = self.client.set_clock_offsets(
                    cj.gpc_mhz,
                    cj.mem_eff_mhz,
                    cj.probe_only,
                    cj.gpc_max_wire,
                );
                let _ = cj.reply_tx.send(res);
            }
            SchedulerMsg::Power(pj) => {
                let res = self.client.set_power_limit_mw(pj.target_mw);
                let _ = pj.reply_tx.send(res);
            }
        }
    }

    fn run(mut self, job_rx: mpsc::Receiver<SchedulerMsg>) {
        loop {
            // Drop any cancelled active jobs before scheduling the next GPU step.
            self.active.retain(|aj| {
                if aj.job.cancelled.load(Ordering::Relaxed) {
                    self.free_slots[aj.slot_id as usize] = true;
                    false
                } else {
                    true
                }
            });
            self.waiting.retain(|j| !j.cancelled.load(Ordering::Relaxed));

            if self.active.is_empty() && self.waiting.is_empty() {
                if self.client.host_cache_enabled() {
                    match job_rx.recv_timeout(Duration::from_secs(2)) {
                        Ok(m) => self.handle_msg(m),
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            self.sync_queued_vram_pins();
                            if self.client.maybe_park_one_idle_prefix() {
                                self.sync_host_cache_metrics();
                            }
                            continue;
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                } else {
                    match job_rx.recv() {
                        Ok(m) => self.handle_msg(m),
                        Err(_) => break,
                    }
                }
            }
            while let Ok(m) = job_rx.try_recv() {
                self.handle_msg(m);
            }

            self.admit_waiting();
            if self.active.is_empty() {
                continue;
            }

            // Case A: Solo `c=1` in slot 0 (or any active slot `0..4` on Glimmer with headroom
            // for fused B=16 + Host Suffix Grafting) -> run full-speed DFlash2 or `decode_one`.
            let solo_gl_aux = self.active.len() == 1
                && self.model.engine_kind() == inference::ipc::EngineKind::Glimmer
                && self.spec_draft_len > 0
                && self.active[0].slot_id < 4
                && matches!(self.active[0].phase, SlotPhase::Decode { .. })
                && self.active[0].job.max_tokens.saturating_sub(self.active[0].comp_tokens) >= 2
                && self.active[0]
                    .slot_max_seq
                    .saturating_sub(self.active[0].committed_tokens.len() + 1)
                    >= 16;
            if self.active.len() == 1
                && (self.active[0].slot_id == 0 || solo_gl_aux)
                && matches!(self.active[0].phase, SlotPhase::Decode { .. })
            {
                self.step_solo_decode();
                continue;
            }

            // Case B0: Context-aware batched slot prefill for concurrently admitted jobs still in
            // Prefill. Uses decode-slack cooldown (`b0_decode_cooldown`) and hit-first selection
            // so deep prefix hits do not stall streaming decoders and short hits join decode fast.
            let has_active_decoders = self.active.iter().any(|a| matches!(a.phase, SlotPhase::Decode { .. }));
            if !has_active_decoders {
                self.b0_decode_cooldown = 0;
                self.b0_fast_chain = 0;
            }
            if (self.b0_decode_cooldown == 0 || !has_active_decoders)
                && let Some((pidx, preempted)) = self.pick_b0_prefill_slot()
            {
                if preempted {
                    self.b0_fast_preempts = self.b0_fast_preempts.saturating_add(1);
                } else {
                    self.b0_fast_preempts = 0;
                }
                self.step_b0_prefill(pidx);
                continue;
            }
            self.b0_decode_cooldown = self.b0_decode_cooldown.saturating_sub(1);

            // Case B: Multi-slot continuous batching (`bs = 1..MAX_BATCH_SLOTS` sharing weights in one GPU launch!)
            self.b0_fast_chain = 0;
            self.step_multi_batch();
        }
    }

    /// Admit waiting jobs into free GPU active slots (prefer slot 0 for 128K + DFlash2).
    /// Uses ORAS (`arxiv:2612.31797`) VRAM-resident prefix bypass (bounded by `ORAS_MAX_BYPASS`)
    /// so waiting requests whose prefix KV is still hot in VRAM run before eviction to DDR5, while
    /// preserving exclusive slot-0 drain when the FIFO head is a multimodal vision request.
    fn sync_queued_vram_pins(&mut self) {
        let max_len = self.slot0_max_seq;
        let waiting_iter = self
            .waiting
            .iter()
            .filter(|j| !j.cancelled.load(Ordering::Relaxed) && j.vision.is_none())
            .map(|j| (j.prompt_tokens.as_slice(), j.loop_depth, max_len));
        self.client.set_queued_vram_pins(waiting_iter);
    }

    fn admit_waiting(&mut self) {
        loop {
            while self
                .waiting
                .front()
                .is_some_and(|j| j.cancelled.load(Ordering::Relaxed))
            {
                self.waiting.pop_front();
            }
            let Some(head) = self.waiting.front() else {
                break;
            };
            // Preserve exclusive slot-0 drain when a multimodal vision job sits at FIFO head.
            if head.vision.is_some() && (!self.active.is_empty() || !self.free_slots[0]) {
                break;
            }
            let has_free_slot0 = self.free_slots[0];
            let free_aux_slot = (1..self.max_slots).find(|&s| self.free_slots[s]).map(|s| s as u32);
            if !has_free_slot0 && free_aux_slot.is_none() {
                break;
            }

            let mut cands = Vec::with_capacity(self.waiting.len());
            for (qidx, j) in self.waiting.iter().enumerate() {
                if j.cancelled.load(Ordering::Relaxed) {
                    continue;
                }
                let is_vision = j.vision.is_some();
                if is_vision && (!self.active.is_empty() || !has_free_slot0) {
                    continue;
                }
                let need_long = j.prompt_tokens.len() + (j.max_tokens as usize) > self.extra_slot_max_seq;
                if need_long && !has_free_slot0 {
                    continue;
                }
                let slot_max_seq = if has_free_slot0 { self.slot0_max_seq } else { self.extra_slot_max_seq };
                let peek = if is_vision {
                    crate::model_store::PrefixMatchPeek {
                        matched_len: 0,
                        in_vram: false,
                        is_pinned_system: false,
                    }
                } else {
                    self.client.peek_prefix_match_tier(&j.prompt_tokens, j.loop_depth, slot_max_seq)
                };
                let rem_tokens = j.prompt_tokens.len().saturating_sub(peek.matched_len);
                cands.push(WaitingAdmissionCandidate {
                    queue_idx: qidx,
                    rem_tokens,
                    matched_len: peek.matched_len,
                    in_vram: peek.in_vram,
                    is_pinned_system: peek.is_pinned_system,
                });
            }
            let Some((chosen_qidx, bypassed)) =
                select_waiting_admission_index(&cands, self.oras_bypasses)
            else {
                break;
            };
            let Some(job) = self.waiting.remove(chosen_qidx) else {
                break;
            };
            if bypassed {
                self.oras_bypasses = self.oras_bypasses.saturating_add(1);
            } else {
                self.oras_bypasses = 0;
            }
            self.sync_queued_vram_pins();

            let is_vision = job.vision.is_some();
            let chosen_slot = if has_free_slot0 {
                0u32
            } else {
                free_aux_slot.expect("checked free_aux_slot above")
            };
            let slot_max_seq = if chosen_slot == 0 { self.slot0_max_seq } else { self.extra_slot_max_seq };
            if job.prompt_tokens.len() >= slot_max_seq {
                let _ = job.tx.send(JobEvent::Error(format!(
                    "400:prompt length {} exceeds slot capacity {}",
                    job.prompt_tokens.len(),
                    slot_max_seq
                )));
                continue;
            }
            self.free_slots[chosen_slot as usize] = false;

            // Only multimodal vision jobs (mRoPE + ViT) run synchronous `admit_solo`.
            // All text jobs enter `admit_concurrent` so long cold prefills run full-speed
            // `pf_cap` chunks when solo and yield between chunks (~390 ms) to admit arriving
            // short or cached requests into free slots 1..N without 90s+ TTFT blackouts.
            if is_vision && self.active.is_empty() && chosen_slot == 0 {
                self.admit_solo(job, slot_max_seq);
            } else {
                self.admit_concurrent(job, chosen_slot, slot_max_seq);
            }
        }
    }

    fn admit_solo(&mut self, mut job: ChatJob, slot_max_seq: usize) {
        let pf_res = if let Some(ref pend) = job.vision {
            let mut spans = Vec::with_capacity(pend.images.len());
            let mut vis_err: Option<String> = None;
            let vis_out_hidden = self.model.hidden_size();
            let is_pixtral = self.model.engine_kind() == inference::ipc::EngineKind::NemoChonk;
            let patch_px = if is_pixtral
                || self.model.engine_kind() == inference::ipc::EngineKind::Glimmer
            {
                14
            } else {
                16
            };
            for (start_idx, prep) in &pend.images {
                match self.client.encode_vision_gpu(prep, vis_out_hidden) {
                    Ok((embeds_bf16, v_ns)) => {
                        eprintln!(
                            "[vis]  Ring-0 GPU ViT {}x{} ({} tok) in {:.2}ms",
                            prep.grid_w * patch_px,
                            prep.grid_h * patch_px,
                            prep.num_tokens,
                            (v_ns as f64) * 1e-6,
                        );
                        if is_pixtral {
                            let llm_h = (prep.grid_h / 2) as usize;
                            let llm_w = (prep.grid_w / 2) as usize;
                            let eb = vis_out_hidden * 2;
                            for r in 0..llm_h {
                                let row_off = r * llm_w * eb;
                                spans.push(VisionSpan {
                                    start_idx: *start_idx + r * (llm_w + 1),
                                    num_tokens: llm_w,
                                    embeds_bf16: embeds_bf16[row_off..row_off + llm_w * eb].to_vec(),
                                });
                            }
                        } else {
                            spans.push(VisionSpan {
                                start_idx: *start_idx,
                                num_tokens: prep.num_tokens,
                                embeds_bf16,
                            });
                        }
                    }
                    Err(e) => {
                        vis_err = Some(e);
                        break;
                    }
                }
            }
            if let Some(e) = vis_err {
                Err(format!("Ring-0 GPU ViT failed: {e}"))
            } else {
                let vis_payload = VisionPayload {
                    spans,
                    pos_thw: pend.pos_thw.clone(),
                    rope_delta: pend.rope_delta,
                };
                self.client.prefill_multimodal(
                    &self.model, &job.prompt_tokens, &vis_payload, job.eos_id,
                    job.sampling, job.seed, job.loop_depth, &job.cancelled,
                )
            }
        } else {
            self.client.prefill_cached(
                &self.model, &job.prompt_tokens, job.eos_id, job.sampling,
                job.seed, job.loop_depth, &job.split_points, &job.cancelled,
            )
        };
        match pf_res {
            Ok(pf) => {
                self.sync_host_cache_metrics();
                if !emit_prefill_first_token(
                    &job, slot_max_seq, pf.first_tok, pf.prefill_gpu_ns,
                    pf.cached_tokens, pf.restore_ns,
                ) {
                    self.free_slots[0] = true;
                    return;
                }
                let committed = job.prompt_tokens.clone();
                let mut pmi_empty = true;
                if self.model.engine_kind() == inference::ipc::EngineKind::Glimmer
                    && self.spec_draft_len > 0
                {
                    if let Some(tbl) = job.initial_pmi_table.take() {
                        pmi_empty = tbl.is_empty();
                        self.client.upload_gl_pmi_table_bytes(0, &tbl);
                    } else {
                        self.client.upload_gl_pmi_table(0, &job.prompt_tokens, &job.tool_templates);
                        pmi_empty = job.prompt_tokens.len() < 64 && job.tool_templates.is_empty();
                    }
                }
                let drafter = std::mem::replace(
                    &mut job.drafter,
                    SuffixDrafter::new(3, 64, 64, self.digit0),
                );
                self.active.push(ActiveJob {
                    slot_id: 0,
                    slot_max_seq,
                    job,
                    phase: SlotPhase::Decode { last_tok: pf.first_tok },
                    prev2: pf.prev2,
                    prev1: pf.prev1,
                    comp_tokens: 1,
                    df_ema_acc: 8.0,
                    nc_spec_depth: 4,
                    nc_spec_full_streak: 0,
                    nc_spec_ema: 3.0,
                    solo_pos_acc: [0.5; 7],
                    solo_pos_obs: [0; 7],
                    pmi_next_refresh: if pmi_empty {
                        PMI_SHORT_REFRESH_TOK
                    } else {
                        PMI_REFRESH_INTERVAL_TOK
                    },
                    committed_tokens: committed,
                    drafter,
                });
            }
            Err(e) => {
                let _ = job.tx.send(JobEvent::Error(e));
                self.free_slots[0] = true;
            }
        }
    }

    fn admit_concurrent(&mut self, job: ChatJob, slot_id: u32, slot_max_seq: usize) {
        let mut restored = None;
        if let Some((cid, hlen, hp2, hp1, promote_ns)) =
            self.client.find_or_promote_prefix_match(&job.prompt_tokens, job.loop_depth, slot_max_seq)
            && let Ok((rpos, dma_ns)) = self.client.restore_prefix_to_slot(
                slot_id, cid, job.sampling, job.seed, job.loop_depth,
            )
            && rpos == hlen
        {
            restored = Some((hlen, hp2, hp1, dma_ns.saturating_add(promote_ns)));
        }
        self.sync_host_cache_metrics();
        let (start_idx, p2, p1, cached, r_ns) = match restored {
            Some((hlen, hp2, hp1, dma_ns)) => (hlen, hp2, hp1, hlen, dma_ns),
            None => {
                if let Err(e) = self.client.reset_active_slot(
                    slot_id, job.sampling, job.seed, job.loop_depth,
                ) {
                    let _ = job.tx.send(JobEvent::Error(e));
                    self.free_slots[slot_id as usize] = true;
                    return;
                }
                (0, job.eos_id, job.eos_id, 0, 0)
            }
        };
        self.client.log_prefix_miss_diag(&job.prompt_tokens, job.loop_depth, cached);
        let mut job = job;
        let mut pmi_empty = true;
        if self.model.engine_kind() == inference::ipc::EngineKind::Glimmer
            && self.spec_draft_len > 0
            && slot_id < 4
        {
            if let Some(tbl) = job.initial_pmi_table.take() {
                pmi_empty = tbl.is_empty();
                self.client.upload_gl_pmi_table_bytes(slot_id, &tbl);
            } else {
                self.client
                    .upload_gl_pmi_table(slot_id, &job.prompt_tokens, &job.tool_templates);
                pmi_empty = job.prompt_tokens.len() < 64 && job.tool_templates.is_empty();
            }
        }
        let checkpoints = if job.vision.is_none() {
            self.client.plan_prefix_checkpoints(
                start_idx,
                job.prompt_tokens.len(),
                &job.split_points,
                256,
            )
        } else {
            Vec::new()
        };
        let committed = job.prompt_tokens[..start_idx].to_vec();
        let drafter = std::mem::replace(
            &mut job.drafter,
            SuffixDrafter::new(3, 64, 64, self.digit0),
        );
        self.active.push(ActiveJob {
            slot_id,
            slot_max_seq,
            job,
            phase: SlotPhase::Prefill {
                next_idx: start_idx,
                cached_tokens: cached,
                restore_ns: r_ns,
                prefill_gpu_ns: 0,
                checkpoints,
                cp_idx: 0,
            },
            prev2: p2,
            prev1: p1,
            comp_tokens: 0,
            df_ema_acc: 8.0,
            nc_spec_depth: 4,
            nc_spec_full_streak: 0,
            nc_spec_ema: 3.0,
            solo_pos_acc: [0.5; 7],
            solo_pos_obs: [0; 7],
            pmi_next_refresh: if pmi_empty {
                PMI_SHORT_REFRESH_TOK
            } else {
                PMI_REFRESH_INTERVAL_TOK
            },
            committed_tokens: committed,
            drafter,
        });
    }

    fn step_solo_decode(&mut self) {
        let outcome = {
            let aj = &mut self.active[0];
            let SlotPhase::Decode { last_tok } = aj.phase else { unreachable!() };
            let rem = (aj.job.max_tokens.saturating_sub(aj.comp_tokens)) as usize;
            let eos_id = aj.job.eos_id;

            let max_spec_batch = self.spec_draft_len.saturating_add(1);
            if self.spec_draft_len > 0
                && rem >= 2
                && (aj.committed_tokens.len() + max_spec_batch) < aj.slot_max_seq
            {
                let seq_headroom = aj.slot_max_seq.saturating_sub(aj.committed_tokens.len() + 1);
                let max_emit_df = if self.adaptive_df2 {
                    let cap = if aj.df_ema_acc < 3.6 { 5 } else if aj.df_ema_acc < 5.2 { 6 } else { max_spec_batch };
                    rem.min(cap).min(max_spec_batch).min(seq_headroom)
                } else {
                    rem.min(max_spec_batch).min(seq_headroom)
                };
                let max_emit_16 = rem.min(16).min(seq_headroom);
                let is_nc = self.model.engine_kind() == inference::ipc::EngineKind::NemoChonk;
                let is_gl = self.model.engine_kind() == inference::ipc::EngineKind::Glimmer
                    && self.spec_draft_len > 0;
                let mut host_buf = [0u32; 24];
                let max_host_k = max_emit_16.saturating_sub(1).min(15);
                let (mut host_k, host_src) = if self.host_draft_enabled && max_host_k >= 2 {
                    aj.drafter.propose_after(&[last_tok], max_host_k, &mut host_buf)
                } else {
                    (0, DraftSource::None)
                };
                // GaaD merge (arxiv:2611.28349) for NemoChonk: if host grammar yields a forced
                // prefix (JSON/tool/code syntax), extend it via suffix automaton before target verify.
                if self.model.engine_kind() == inference::ipc::EngineKind::NemoChonk
                    && self.host_draft_enabled
                    && host_k > 0
                    && host_k < max_host_k
                    && matches!(host_src, DraftSource::Grammar)
                {
                    let mut ctx = [0u32; 16];
                    ctx[0] = last_tok;
                    let n_g = host_k.min(15);
                    ctx[1..1 + n_g].copy_from_slice(&host_buf[..n_g]);
                    let ext_cap = (max_host_k - host_k).min(15 - n_g);
                    if ext_cap > 0 {
                        let (ext_k, _) = aj.drafter.propose_after(
                            &ctx[..1 + n_g],
                            ext_cap,
                            &mut host_buf[n_g..n_g + ext_cap],
                        );
                        host_k += ext_k;
                    }
                }
                // For Glimmer, host suffix/numeric/grammar drafts are grafted directly into the
                // B=32 DFlash-2 + ReAnchor + DForkTree lattice in one submit (no preemption needed!).
                let use_host = if is_gl {
                    false
                } else if is_nc && self.nc_df_verify_b >= 2 {
                    false
                } else {
                    host_k >= if is_nc { 3 } else { 4 }
                        || (matches!(host_src, DraftSource::Numeric | DraftSource::Grammar)
                            && host_k >= 2)
                        || (host_k == max_emit_16.saturating_sub(1) && host_k >= 2)
                };
                let mut df2_verify_batch = 0usize;
                let mut nc_used_depth = 0u32;
                let step_res = if use_host {
                    let mut host_15 = [0u32; 15];
                    host_15.copy_from_slice(&host_buf[..15]);
                    self.client.verify_draft_tokens(
                        &self.model, aj.prev2, aj.prev1, last_tok, &host_15, host_k.min(15) + 1, eos_id,
                    )
                } else if is_gl && rem >= 2 && seq_headroom >= 16 {
                    // Single-RPC, single-GPU-submit fused GA102 B=16 Bayes-Optimal Adaptive Tree + Host Suffix
                    // on any active slot `0..4`. Skip bulk suffix upload when `host_k < 4` because
                    // `k_gl_df_tree_build` only grafts suffix proposals with `slen >= 4`.
                    let suffix_slice = if host_k >= 4 {
                        &host_buf[..host_k.min(15)]
                    } else {
                        &[]
                    };
                    self.client
                        .step_gl_df16_slot(aj.slot_id, last_tok, suffix_slice)
                        .map(|(toks, dt_ns)| {
                            let (mut p2, mut p1) = (aj.prev2, aj.prev1);
                            let mut cur = last_tok;
                            for &t in &toks {
                                p2 = p1;
                                p1 = cur;
                                cur = t;
                            }
                            (toks, dt_ns, p2, p1)
                        })
                } else if self.model.engine_kind() == inference::ipc::EngineKind::NemoChonk
                    && self.nc_df_verify_b >= 2
                    && rem >= 2
                    && seq_headroom >= 2
                {
                    let vb = self
                        .nc_df_verify_b
                        .min(rem as u32)
                        .min(seq_headroom as u32)
                        .clamp(2, 16);
                    let df_res = self.client.step_nc_df16(last_tok, vb).map(|(toks, dt_ns)| {
                        let (mut p2, mut p1) = (aj.prev2, aj.prev1);
                        let mut cur = last_tok;
                        for &t in &toks {
                            p2 = p1;
                            p1 = cur;
                            cur = t;
                        }
                        (toks, dt_ns, p2, p1)
                    });
                    match df_res {
                        Ok(ok) => Ok(ok),
                        Err(_) if rem >= 3 && seq_headroom >= 3 => {
                            // Fallback to MTP if slot 0 DFlash-2 ring was not synced (e.g. DDR5 prefix import)
                            let avail = rem.min(seq_headroom);
                            let max_d = if avail >= 8 {
                                8u32
                            } else if avail >= 6 {
                                6u32
                            } else if avail >= 4 {
                                4u32
                            } else {
                                3u32
                            };
                            let depth = aj.nc_spec_depth.min(max_d);
                            nc_used_depth = depth;
                            self.client.step_nc_spec(last_tok, depth).map(|(toks, dt_ns)| {
                                let (mut p2, mut p1) = (aj.prev2, aj.prev1);
                                let mut cur = last_tok;
                                for &t in &toks {
                                    p2 = p1;
                                    p1 = cur;
                                    cur = t;
                                }
                                (toks, dt_ns, p2, p1)
                            })
                        }
                        Err(e) => Err(e),
                    }
                } else if self.model.engine_kind() == inference::ipc::EngineKind::NemoChonk
                    && rem >= 3
                    && seq_headroom >= 3
                {
                    // Single-RPC, single-GPU-submit adaptive deep MTP (spec3/spec4/spec6/spec8)
                    // + on-GPU accept/rollback/sync!
                    let avail = rem.min(seq_headroom);
                    let max_d = if avail >= 8 {
                        8u32
                    } else if avail >= 6 {
                        6u32
                    } else if avail >= 4 {
                        4u32
                    } else {
                        3u32
                    };
                    let depth = aj.nc_spec_depth.min(max_d);
                    nc_used_depth = depth;
                    self.client.step_nc_spec(last_tok, depth).map(|(toks, dt_ns)| {
                        let (mut p2, mut p1) = (aj.prev2, aj.prev1);
                        let mut cur = last_tok;
                        for &t in &toks {
                            p2 = p1;
                            p1 = cur;
                            cur = t;
                        }
                        (toks, dt_ns, p2, p1)
                    })
                } else {
                    match self.client.draft_dflash2(&self.model, last_tok) {
                        Ok((df_ids, confs, dt_draft)) => {
                            let max_emit_8 = rem.min(8).min(seq_headroom);
                            let picked_k = if self.adaptive_df2
                                && let Some(ref c) = confs
                            {
                                pick_adaptive_df2_k_curvek(
                                    c,
                                    max_emit_8.saturating_sub(1),
                                    &self.df2_cost_us,
                                    &aj.solo_pos_acc,
                                    &aj.solo_pos_obs,
                                )
                            } else {
                                max_emit_df.saturating_sub(1).clamp(1, 7)
                            };
                            if picked_k == 0 {
                                let res = self.client
                                    .decode_one(&self.model, aj.prev2, aj.prev1, last_tok, eos_id);
                                if let Ok((_, dt_dec, _, _)) = &res {
                                    let us = (*dt_dec as f32) * 1e-3;
                                    if us > 100.0 {
                                        self.df2_cost_us[0] = 0.85 * self.df2_cost_us[0] + 0.15 * us;
                                    }
                                }
                                res.map(|(tok, dt_dec, np2, np1)| {
                                    (vec![tok], dt_draft.saturating_add(dt_dec), np2, np1)
                                })
                            } else {
                                let mut draft_15 = [0u32; 15];
                                draft_15[..7].copy_from_slice(&df_ids);
                                let mut batch = (picked_k + 1).clamp(2, max_emit_8.max(2));
                                // GaaD merge (arxiv:2611.28349): append out-degree-1 tool/grammar
                                // forced tokens onto DFlash2's proposal before target verify.
                                if self.host_draft_enabled && max_emit_16 > batch {
                                    let mut ctx = [0u32; 8];
                                    ctx[0] = last_tok;
                                    let n_d = batch - 1;
                                    ctx[1..1 + n_d].copy_from_slice(&df_ids[..n_d]);
                                    let ext_cap = (max_emit_16 - batch).min(15 - n_d);
                                    let g_ext = aj.drafter.propose_grammar_after(
                                        &ctx[..1 + n_d],
                                        ext_cap,
                                        &mut draft_15[n_d..n_d + ext_cap],
                                    );
                                    if g_ext >= 2 {
                                        batch += g_ext;
                                    } else if batch == max_spec_batch {
                                        // Zero-cost suffix extension after full on-GPU draft row.
                                        let (ext_k, _) = aj.drafter.propose_after(
                                            &ctx[..batch],
                                            ext_cap,
                                            &mut draft_15[n_d..n_d + ext_cap],
                                        );
                                        if ext_k >= 2 {
                                            batch += ext_k;
                                        }
                                    }
                                }
                                df2_verify_batch = batch;
                                let res = self.client.verify_draft_tokens(
                                    &self.model, aj.prev2, aj.prev1, last_tok, &draft_15, batch, eos_id,
                                );
                                if let Ok((_, dt_ver, _, _)) = &res
                                    && (2..=8).contains(&batch)
                                {
                                    let us = (*dt_ver as f32) * 1e-3;
                                    if us > 100.0 {
                                        let slot = batch - 1;
                                        self.df2_cost_us[slot] =
                                            0.85 * self.df2_cost_us[slot] + 0.15 * us;
                                    }
                                }
                                res.map(|(toks, dt_ver, np2, np1)| (toks, dt_draft.saturating_add(dt_ver), np2, np1))
                            }
                        }
                        Err(e) => Err(e),
                    }
                };
                match step_res {
                    Ok((toks, dt_ns, np2, np1)) => {
                        let n_toks = toks.len();
                        if use_host {
                            self.metrics.host_draft_rounds_total.fetch_add(1, Ordering::Relaxed);
                            self.metrics.host_draft_accepted_total.fetch_add(n_toks as u64, Ordering::Relaxed);
                        } else if nc_used_depth > 0 {
                            let acc = n_toks as u32;
                            aj.nc_spec_ema = 0.65 * aj.nc_spec_ema + 0.35 * (acc as f32);
                            match nc_used_depth {
                                3 => {
                                    if acc >= 3 {
                                        aj.nc_spec_depth = 4;
                                        aj.nc_spec_full_streak = 0;
                                    } else {
                                        aj.nc_spec_full_streak = 0;
                                    }
                                }
                                4 => {
                                    if acc >= 4 {
                                        aj.nc_spec_full_streak = aj.nc_spec_full_streak.saturating_add(1);
                                        if aj.nc_spec_full_streak >= 2 {
                                            aj.nc_spec_depth = 6;
                                            aj.nc_spec_full_streak = 0;
                                        }
                                    } else {
                                        aj.nc_spec_full_streak = 0;
                                        if acc <= 1 && aj.nc_spec_ema < 1.65 {
                                            aj.nc_spec_depth = 3;
                                        }
                                    }
                                }
                                6 => {
                                    if acc >= 6 {
                                        aj.nc_spec_full_streak = aj.nc_spec_full_streak.saturating_add(1);
                                        if aj.nc_spec_full_streak >= 2 {
                                            aj.nc_spec_depth = 8;
                                            aj.nc_spec_full_streak = 0;
                                        }
                                    } else {
                                        aj.nc_spec_full_streak = 0;
                                        if acc <= 3 {
                                            aj.nc_spec_depth = 4;
                                        }
                                    }
                                }
                                _ => {
                                    aj.nc_spec_full_streak = 0;
                                    if acc <= 4 {
                                        aj.nc_spec_depth = 4;
                                    } else if acc <= 6 {
                                        aj.nc_spec_depth = 6;
                                    }
                                }
                            }
                        } else {
                            aj.df_ema_acc = 0.6 * aj.df_ema_acc + 0.4 * (n_toks as f32);
                            if df2_verify_batch >= 2 {
                                aj.observe_solo_curvek(df2_verify_batch, n_toks);
                            }
                        }
                        aj.apply_spec_tokens(last_tok, &toks, np2, np1, dt_ns, self.host_draft_enabled)
                    }
                    Err(e) => {
                        let _ = aj.job.tx.send(JobEvent::Error(e));
                        Some(FinishOutcome::new("error", false))
                    }
                }
            } else {
                match self.client.decode_one(&self.model, aj.prev2, aj.prev1, last_tok, eos_id) {
                    Ok((next_tok, dt_ns, np2, np1)) => {
                        aj.apply_single_token(last_tok, next_tok, np2, np1, dt_ns, self.host_draft_enabled)
                    }
                    Err(e) => {
                        let _ = aj.job.tx.send(JobEvent::Error(e));
                        Some(FinishOutcome::new("error", false))
                    }
                }
            }
        };

        if outcome.is_some() {
            self.finish_and_retain(&[outcome]);
        } else {
            self.maybe_refresh_gl_pmi(0);
        }
    }

    fn maybe_refresh_gl_pmi(&mut self, active_idx: usize) {
        if self.model.engine_kind() != inference::ipc::EngineKind::Glimmer
            || self.spec_draft_len == 0
        {
            return;
        }
        let Some(aj) = self.active.get_mut(active_idx) else {
            return;
        };
        if aj.slot_id >= 4 {
            return;
        }
        if let Some(next) = should_refresh_pmi(aj.comp_tokens, aj.pmi_next_refresh) {
            aj.pmi_next_refresh = next;
            let sid = aj.slot_id;
            self.client
                .upload_gl_pmi_table(sid, &aj.committed_tokens, &aj.job.tool_templates);
        }
    }

    fn pick_b0_prefill_slot(&self) -> Option<(usize, bool)> {
        let mut candidates: Vec<(usize, usize)> = Vec::with_capacity(self.active.len());
        for (idx, aj) in self.active.iter().enumerate() {
            if let SlotPhase::Prefill { next_idx, .. } = aj.phase {
                let rem = aj.job.prompt_tokens.len().saturating_sub(next_idx);
                candidates.push((idx, rem));
            }
        }
        select_b0_prefill_candidate(&candidates, self.b0_fast_preempts, self.b0_fast_chain)
    }

    fn step_b0_prefill(&mut self, pidx: usize) {
        let has_active_decoders = self.active.iter().any(|a| matches!(a.phase, SlotPhase::Decode { .. }));
        let is_glimmer = self.model.engine_kind() == inference::ipc::EngineKind::Glimmer;
        let pf_cap = self.client.pf_cap();
        self.sync_queued_vram_pins();
        let mut remove_it = false;
        let mut finished_fast_tail = false;
        let mut measured_gpu_ns: Option<u64> = None;

        {
            let aj = &mut self.active[pidx];
            let (next_idx, cached_tokens, restore_ns, next_cp) = match &aj.phase {
                SlotPhase::Prefill {
                    next_idx,
                    cached_tokens,
                    restore_ns,
                    checkpoints,
                    cp_idx,
                    ..
                } => (*next_idx, *cached_tokens, *restore_ns, checkpoints.get(*cp_idx).copied()),
                SlotPhase::Decode { .. } => unreachable!(),
            };
            let plen = aj.job.prompt_tokens.len();
            let target_end = next_cp.unwrap_or(plen);
            let want_hidraft = self.use_dflash2
                && self.client.hidraft_enabled()
                && plen >= inference::qwen4::format::DF2_WINDOW as usize;
            let tc_chunk = self.b0_cost_model.pick_chunk_cap(
                pf_cap,
                next_idx,
                has_active_decoders,
                B0_TARGET_NS,
            );
            let tc_chunk = if want_hidraft {
                tc_chunk.min(inference::qwen4::format::DF2_WINDOW as usize)
            } else {
                tc_chunk
            };
            match plan_b0_prefill_step(is_glimmer, next_idx, plen, next_cp, pf_cap, tc_chunk) {
                B0PrefillStepPlan::PfLarge { end } => {
                    let skip_df = !want_hidraft
                        && target_end.saturating_sub(end)
                            > inference::qwen4::format::DF2_WINDOW as usize;
                    match self.client.step_slot_pf_large(
                        &self.model,
                        aj.slot_id,
                        &aj.job.prompt_tokens[next_idx..end],
                        aj.job.eos_id,
                        aj.prev2,
                        aj.prev1,
                        skip_df,
                    ) {
                        Ok((dt_ns, np2, np1)) => {
                            measured_gpu_ns = Some(dt_ns);
                            self.b0_cost_model.observe(end - next_idx, next_idx, dt_ns);
                            aj.prev2 = np2;
                            aj.prev1 = np1;
                            aj.committed_tokens
                                .extend_from_slice(&aj.job.prompt_tokens[next_idx..end]);
                            let SlotPhase::Prefill {
                                next_idx: p_next_idx,
                                prefill_gpu_ns,
                                cp_idx,
                                ..
                            } = &mut aj.phase
                            else {
                                unreachable!()
                            };
                            *prefill_gpu_ns = prefill_gpu_ns.saturating_add(dt_ns);
                            *p_next_idx = end;
                            if next_cp == Some(end) {
                                let is_sys = aj.job.split_points.first().copied() == Some(end);
                                let _ = self.client.save_prefix_checkpoint_from_slot(
                                    aj.slot_id,
                                    &aj.committed_tokens,
                                    aj.job.loop_depth,
                                    aj.prev2,
                                    aj.prev1,
                                    is_sys,
                                    false,
                                );
                                *cp_idx += 1;
                            }
                        }
                        Err(e) => {
                            let _ = aj.job.tx.send(JobEvent::Error(e));
                            remove_it = true;
                        }
                    }
                }
                B0PrefillStepPlan::SlotPrefill { end, is_last } => {
                    match self.client.step_slot_prefill(
                        &self.model,
                        aj.slot_id,
                        &aj.job.prompt_tokens[next_idx..end],
                        aj.job.eos_id,
                        aj.prev2,
                        aj.prev1,
                        is_last,
                    ) {
                        Ok((sampled, dt_ns, np2, np1)) => {
                            measured_gpu_ns = Some(dt_ns);
                            let step_toks = end.saturating_sub(next_idx);
                            if step_toks >= 64 {
                                self.b0_cost_model.observe(step_toks, next_idx, dt_ns);
                            }
                            aj.prev2 = np2;
                            aj.prev1 = np1;
                            aj.committed_tokens
                                .extend_from_slice(&aj.job.prompt_tokens[next_idx..end]);
                            let total_gpu_ns = match &mut aj.phase {
                                SlotPhase::Prefill { prefill_gpu_ns, .. } => {
                                    *prefill_gpu_ns = prefill_gpu_ns.saturating_add(dt_ns);
                                    *prefill_gpu_ns
                                }
                                SlotPhase::Decode { .. } => unreachable!(),
                            };
                            if is_last {
                                finished_fast_tail = step_toks <= B0_FAST_TAIL_REM_TOK;
                                if emit_prefill_first_token(
                                    &aj.job,
                                    aj.slot_max_seq,
                                    sampled,
                                    total_gpu_ns,
                                    cached_tokens,
                                    restore_ns,
                                ) {
                                    aj.comp_tokens = 1;
                                    aj.phase = SlotPhase::Decode { last_tok: sampled };
                                } else {
                                    remove_it = true;
                                }
                            } else {
                                let SlotPhase::Prefill {
                                    next_idx: p_next_idx,
                                    cp_idx,
                                    ..
                                } = &mut aj.phase
                                else {
                                    unreachable!()
                                };
                                *p_next_idx = end;
                                if next_cp == Some(end) {
                                    let is_sys = aj.job.split_points.first().copied() == Some(end);
                                    let _ = self.client.save_prefix_checkpoint_from_slot(
                                        aj.slot_id,
                                        &aj.committed_tokens,
                                        aj.job.loop_depth,
                                        aj.prev2,
                                        aj.prev1,
                                        is_sys,
                                        false,
                                    );
                                    *cp_idx += 1;
                                }
                            }
                        }
                        Err(e) => {
                            let _ = aj.job.tx.send(JobEvent::Error(e));
                            remove_it = true;
                        }
                    }
                }
            }
        }
        if remove_it {
            let slot = self.active.remove(pidx).slot_id as usize;
            self.free_slots[slot] = true;
        }
        let n_decoders = self
            .active
            .iter()
            .filter(|a| matches!(a.phase, SlotPhase::Decode { .. }))
            .count();
        let n_prefillers = self.active.len().saturating_sub(n_decoders);
        if has_active_decoders {
            let dt_ns = measured_gpu_ns.unwrap_or(0);
            let another_fast_tail = self.active.iter().any(|a| match &a.phase {
                SlotPhase::Prefill { next_idx, .. } => {
                    a.job.prompt_tokens.len().saturating_sub(*next_idx) <= B0_FAST_TAIL_REM_TOK
                }
                SlotPhase::Decode { .. } => false,
            });
            if finished_fast_tail
                && dt_ns <= B0_FAST_TAIL_NS
                && self.b0_fast_chain < B0_MAX_FAST_CHAIN
                && another_fast_tail
            {
                self.b0_fast_chain += 1;
                self.b0_decode_cooldown = 0;
            } else {
                self.b0_fast_chain = if finished_fast_tail {
                    self.b0_fast_chain.saturating_add(1).min(B0_MAX_FAST_CHAIN)
                } else {
                    0
                };
                self.b0_decode_cooldown = b0_cooldown_for_load(dt_ns, n_decoders, n_prefillers);
            }
        } else {
            self.b0_fast_chain = 0;
            self.b0_decode_cooldown = 0;
        }
    }

    fn step_multi_batch(&mut self) {
        let has_t1 = self.active.iter().any(|a| matches!(a.phase, SlotPhase::Decode { .. }) && a.job.loop_depth == 1);
        let has_t3 = self.active.iter().any(|a| matches!(a.phase, SlotPhase::Decode { .. }) && a.job.loop_depth != 1);
        let step_use_t1 = if has_t1 && has_t3 {
            self.rr_prefer_t1 = !self.rr_prefer_t1;
            self.rr_prefer_t1
        } else {
            has_t1
        };

        let mut selected: Vec<usize> = Vec::with_capacity(MAX_BATCH_SLOTS);
        for (idx, aj) in self.active.iter().enumerate() {
            if !matches!(aj.phase, SlotPhase::Decode { .. }) || (aj.job.loop_depth == 1) != step_use_t1 {
                continue;
            }
            if selected.len() >= MAX_BATCH_SLOTS {
                break;
            }
            selected.push(idx);
        }
        if selected.is_empty() {
            return;
        }

        let max_k_hw: usize = if selected.len() <= 4 { 8 } else { 4 };
        let mut max_k_allowed = max_k_hw;
        let can_mb_df2 = self.use_dflash2
            && self.model.engine_kind() == inference::ipc::EngineKind::Qwen4
            && selected.iter().all(|&idx| {
                let aj = &self.active[idx];
                let rem = aj.job.max_tokens.saturating_sub(aj.comp_tokens) as usize;
                let cur_len = aj.job.prompt_tokens.len() + (aj.comp_tokens as usize);
                let head = aj.slot_max_seq.saturating_sub(cur_len + 1);
                max_k_allowed = max_k_allowed.min(rem).min(head);
                aj.job.vision.is_none() && rem >= 2 && head >= 2
            });
        let picked_k_blk = if can_mb_df2 && max_k_allowed >= 2 {
            self.curvek_mb.pick_k_blk(selected.len(), max_k_allowed)
        } else {
            1
        };

        if can_mb_df2 && picked_k_blk >= 2 {
            let mut df_lanes: Vec<(u32, u32, u32, u32, u32)> = Vec::with_capacity(selected.len());
            for &idx in &selected {
                let aj = &self.active[idx];
                let SlotPhase::Decode { last_tok } = aj.phase else { unreachable!() };
                df_lanes.push((aj.slot_id, aj.prev2, aj.prev1, last_tok, aj.job.eos_id));
            }
            match self.client.decode_mb_dflash2(&self.model, &df_lanes, picked_k_blk, step_use_t1) {
                Ok((lane_results, dt_ns)) => {
                    let mut acc_lens = [0usize; MAX_BATCH_SLOTS];
                    for (bi, (toks, _, _)) in lane_results.iter().enumerate() {
                        acc_lens[bi] = toks.len();
                    }
                    self.curvek_mb.observe_round(
                        selected.len(),
                        picked_k_blk,
                        &acc_lens[..lane_results.len()],
                        (dt_ns as f32) * 1e-3,
                    );
                    let per_lane_ns = dt_ns / (selected.len() as u64).max(1);
                    let mut outcomes = vec![None; self.active.len()];
                    for (bi, &idx) in selected.iter().enumerate() {
                        let (ref toks, np2, np1) = lane_results[bi];
                        let anchor_tok = df_lanes[bi].3;
                        outcomes[idx] = self.active[idx].apply_spec_tokens(
                            anchor_tok, toks, np2, np1, per_lane_ns, self.host_draft_enabled,
                        );
                    }
                    self.finish_and_retain(&outcomes);
                }
                Err(e) => self.fail_lanes(&selected, e),
            }
            return;
        }

        let mut lanes: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(selected.len());
        for &idx in &selected {
            let aj = &self.active[idx];
            let SlotPhase::Decode { last_tok } = aj.phase else { unreachable!() };
            lanes.push((aj.slot_id, aj.prev2, aj.prev1, last_tok));
        }

        // Meta Muse-Glimmer multi-slot DFlash-2 (`block_size=16`, `1 <= L <= 4`, slots 0..3):
        // Batches 52L target verification across `B = L*16 <= 64` tokens in ONE `Nvfp4GemmPf` pass
        // (and keeps a lone surviving slot `1..3` at full single-submit DFlash-2 speed!).
        let can_mb_gl_df16 = self.model.engine_kind() == inference::ipc::EngineKind::Glimmer
            && self.spec_draft_len > 0
            && (1..=4).contains(&selected.len())
            && selected.iter().all(|&idx| {
                let aj = &self.active[idx];
                let rem = aj.job.max_tokens.saturating_sub(aj.comp_tokens) as usize;
                let cur_len = aj.job.prompt_tokens.len() + (aj.comp_tokens as usize);
                let head = aj.slot_max_seq.saturating_sub(cur_len + 1);
                aj.slot_id < 4 && rem >= 1 && head >= 16
            });
        if can_mb_gl_df16 {
            // When a lone Glimmer stream is decoding while another slot prefills, keep full
            // Host Suffix/Numeric/Grammar Grafting via `step_gl_df16_slot` instead of empty suffix.
            if selected.len() == 1 {
                let idx = selected[0];
                let (sid, last_tok, rem, head) = {
                    let aj = &mut self.active[idx];
                    let SlotPhase::Decode { last_tok } = aj.phase else { unreachable!() };
                    let rem = aj.job.max_tokens.saturating_sub(aj.comp_tokens) as usize;
                    let head = aj.slot_max_seq.saturating_sub(aj.committed_tokens.len() + 1);
                    (aj.slot_id, last_tok, rem, head)
                };
                if rem >= 2 && head >= 16 {
                    let mut host_buf = [0u32; 24];
                    let max_host_k = rem.min(16).min(head).saturating_sub(1).min(15);
                    let (host_k, _) = if self.host_draft_enabled && max_host_k >= 2 {
                        self.active[idx].drafter.propose_after(&[last_tok], max_host_k, &mut host_buf)
                    } else {
                        (0, DraftSource::None)
                    };
                    let suffix_slice = if host_k >= 4 {
                        &host_buf[..host_k.min(15)]
                    } else {
                        &[]
                    };
                    if let Ok((toks, dt_ns)) =
                        self.client.step_gl_df16_slot(sid, last_tok, suffix_slice)
                    {
                        let mut outcomes = vec![None; self.active.len()];
                        let (mut np2, mut np1) = (self.active[idx].prev2, self.active[idx].prev1);
                        let mut cur = last_tok;
                        for &t in &toks {
                            np2 = np1;
                            np1 = cur;
                            cur = t;
                        }
                        outcomes[idx] = self.active[idx].apply_spec_tokens(
                            last_tok, &toks, np2, np1, dt_ns, self.host_draft_enabled,
                        );
                        let finished = outcomes[idx].is_some();
                        self.finish_and_retain(&outcomes);
                        if !finished {
                            self.maybe_refresh_gl_pmi(idx);
                        }
                        return;
                    }
                }
            }
            let mut mb_suf_bufs = [[0u32; 24]; 4];
            let mut mb_suf_lens = [0usize; 4];
            let mut mb_suf_high = [false; 4];
            if self.host_draft_enabled {
                for (bi, &idx) in selected.iter().enumerate().take(4) {
                    let anchor_tok = lanes[bi].3;
                    let aj = &mut self.active[idx];
                    let rem = aj.job.max_tokens.saturating_sub(aj.comp_tokens) as usize;
                    let head = aj.slot_max_seq.saturating_sub(aj.committed_tokens.len() + 1);
                    let max_host_k = rem.min(16).min(head).saturating_sub(1).min(15);
                    if max_host_k >= 4 {
                        let (k, src) = aj.drafter.propose_after(
                            &[anchor_tok],
                            max_host_k,
                            &mut mb_suf_bufs[bi],
                        );
                        if k >= 4 {
                            mb_suf_lens[bi] = k.min(15);
                            mb_suf_high[bi] =
                                matches!(src, DraftSource::Numeric | DraftSource::Grammar);
                        }
                    }
                }
            }
            let suffix_lanes: [(&[u32], bool); 4] = [
                (&mb_suf_bufs[0][..mb_suf_lens[0]], mb_suf_high[0]),
                (&mb_suf_bufs[1][..mb_suf_lens[1]], mb_suf_high[1]),
                (&mb_suf_bufs[2][..mb_suf_lens[2]], mb_suf_high[2]),
                (&mb_suf_bufs[3][..mb_suf_lens[3]], mb_suf_high[3]),
            ];
            if let Ok((lane_results, dt_ns)) = self
                .client
                .step_gl_mb_df16(&lanes, &suffix_lanes[..selected.len()])
            {
                let per_lane_ns = dt_ns / (selected.len() as u64).max(1);
                let mut outcomes = vec![None; self.active.len()];
                for (bi, &idx) in selected.iter().enumerate() {
                    let (ref toks, np2, np1) = lane_results[bi];
                    let anchor_tok = lanes[bi].3;
                    outcomes[idx] = self.active[idx].apply_spec_tokens(
                        anchor_tok, toks, np2, np1, per_lane_ns, self.host_draft_enabled,
                    );
                }
                self.finish_and_retain(&outcomes);
                for ai in 0..self.active.len() {
                    if matches!(self.active[ai].phase, SlotPhase::Decode { .. }) {
                        self.maybe_refresh_gl_pmi(ai);
                    }
                }
                return;
            }
        }

        // NemoChonk multi-slot depth-4 MTP speculative decoding (`L == 2`, slots 0..1:
        // live silicon Pareto sweet spot — +30% per-stream at B=2, while B=3..8 use mb3..mb8!).
        let can_mb_nc_spec = self.model.engine_kind() == inference::ipc::EngineKind::NemoChonk
            && selected.len() == 2
            && selected.iter().all(|&idx| {
                let aj = &self.active[idx];
                let rem = aj.job.max_tokens.saturating_sub(aj.comp_tokens) as usize;
                let cur_len = aj.job.prompt_tokens.len() + (aj.comp_tokens as usize);
                let head = aj.slot_max_seq.saturating_sub(cur_len + 1);
                aj.slot_id < 2 && rem >= 4 && head >= 4
            });
        if can_mb_nc_spec {
            if let Ok((lane_results, dt_ns)) = self.client.step_nc_mb_spec4(&lanes) {
                let per_lane_ns = dt_ns / (selected.len() as u64).max(1);
                let mut outcomes = vec![None; self.active.len()];
                for (bi, &idx) in selected.iter().enumerate() {
                    let (ref toks, np2, np1) = lane_results[bi];
                    let anchor_tok = lanes[bi].3;
                    outcomes[idx] = self.active[idx].apply_spec_tokens(
                        anchor_tok, toks, np2, np1, per_lane_ns, self.host_draft_enabled,
                    );
                }
                self.finish_and_retain(&outcomes);
                return;
            }
        }

        match self.client.step_multi_batch(&self.model, &lanes, step_use_t1) {
            Ok((out_toks, dt_ns)) => {
                self.curvek_mb.observe_step_us(lanes.len(), 1, (dt_ns as f32) * 1e-3);
                let per_lane_ns = dt_ns / (lanes.len() as u64).max(1);
                let mut outcomes = vec![None; self.active.len()];
                for (bi, &idx) in selected.iter().enumerate() {
                    let cur_tok = lanes[bi].3;
                    let aj = &mut self.active[idx];
                    let (np2, np1) = if self.has_ple {
                        advance_ple(aj.prev1, cur_tok, aj.job.eos_id)
                    } else {
                        (aj.prev1, cur_tok)
                    };
                    outcomes[idx] = aj.apply_single_token(
                        cur_tok, out_toks[bi], np2, np1, per_lane_ns, self.host_draft_enabled,
                    );
                }
                self.finish_and_retain(&outcomes);
            }
            Err(e) => self.fail_lanes(&selected, e),
        }
    }

    fn finish_and_retain(&mut self, outcomes: &[Option<FinishOutcome>]) {
        self.sync_queued_vram_pins();
        let mut i = 0usize;
        self.active.retain(|aj| {
            let outcome = outcomes[i];
            i += 1;
            if let Some(fin) = outcome {
                if fin.clean_save
                    && aj.job.vision.is_none()
                    && aj.committed_tokens.len() > aj.job.prompt_tokens.len()
                    && aj.committed_tokens.len() >= 64
                {
                    let _ = self.client.save_prefix_checkpoint_from_slot(
                        aj.slot_id,
                        &aj.committed_tokens,
                        aj.job.loop_depth,
                        aj.prev2,
                        aj.prev1,
                        false,
                        true,
                    );
                }
                if fin.reason != "error" && fin.reason != "abort" {
                    let _ = aj.job.tx.send(JobEvent::Done { finish_reason: fin.reason });
                }
                let _ = self.client.reset_active_slot(aj.slot_id, SamplingParams::default(), 1, 0);
                self.free_slots[aj.slot_id as usize] = true;
                false
            } else {
                true
            }
        });
        self.sync_host_cache_metrics();
    }

    fn sync_host_cache_metrics(&self) {
        let (entries, bytes, parks, reloads) = self.client.host_cache_stats();
        self.metrics.host_prefix_entries.store(entries, Ordering::Relaxed);
        self.metrics.host_prefix_bytes.store(bytes, Ordering::Relaxed);
        self.metrics.host_prefix_parks_total.store(parks, Ordering::Relaxed);
        self.metrics.host_prefix_reloads_total.store(reloads, Ordering::Relaxed);
    }

    fn fail_lanes(&mut self, selected: &[usize], err: String) {
        for &idx in selected {
            let _ = self.active[idx].job.tx.send(JobEvent::Error(err.clone()));
            self.free_slots[self.active[idx].slot_id as usize] = true;
        }
        let mut i = 0usize;
        self.active.retain(|_| {
            let rm = selected.contains(&i);
            i += 1;
            !rm
        });
    }
}

/// Spawn the single GPU scheduler thread that owns `ShmClient`.
pub fn spawn_gpu_scheduler(
    model: Arc<MappedModel>,
    client: ShmClient,
    digit0: Option<u32>,
    host_draft_enabled: bool,
    metrics: Arc<ProxyMetrics>,
) -> mpsc::Sender<SchedulerMsg> {
    let (job_tx, job_rx) = mpsc::channel::<SchedulerMsg>();
    metrics.scheduler_alive.store(true, Ordering::Release);
    let alive_metrics = Arc::clone(&metrics);
    let scheduler = Scheduler::new(model, client, digit0, host_draft_enabled, metrics);
    std::thread::spawn(move || {
        struct AliveGuard(Arc<ProxyMetrics>);
        impl Drop for AliveGuard {
            fn drop(&mut self) {
                self.0.scheduler_alive.store(false, Ordering::Release);
            }
        }
        let _guard = AliveGuard(alive_metrics);
        scheduler.run(job_rx);
    });
    job_tx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sloweave_monotone_cost_model_adapts_chunk_without_oscillation() {
        let mut m = B0PrefillCostModel::new();
        assert_eq!(m.pick_chunk_cap(512, 65_536, false, B0_TARGET_NS), 512);
        assert_eq!(m.pick_chunk_cap(512, 0, true, B0_TARGET_NS), 384);
        assert_eq!(m.pick_chunk_cap(512, 16_384, true, B0_TARGET_NS), 384);
        // Deep context prior predicts B=384 > budget -> smoothly picks B=256 before overrunning.
        assert_eq!(m.pick_chunk_cap(512, 65_536, true, B0_TARGET_NS), 256);

        // If GPU slows down (e.g. heavy power cap / smaller card), EMA steps down cleanly and stays down.
        for _ in 0..8 {
            m.observe(384, 8_192, 520_000_000);
        }
        assert_eq!(m.pick_chunk_cap(512, 8_192, true, B0_TARGET_NS), 256);

        // Extreme deep-context slowdown steps down to B=128 (never B=96).
        for _ in 0..8 {
            m.observe(256, 65_536, 560_000_000);
        }
        assert_eq!(m.pick_chunk_cap(512, 65_536, true, B0_TARGET_NS), 128);
    }

    #[test]
    fn oras_admission_prioritizes_vram_resident_prefix_and_caps_starvation() {
        let cands = [
            WaitingAdmissionCandidate {
                queue_idx: 0,
                rem_tokens: 32_000,
                matched_len: 0,
                in_vram: false,
                is_pinned_system: false,
            },
            WaitingAdmissionCandidate {
                queue_idx: 1,
                rem_tokens: 4_000,
                matched_len: 20_000,
                in_vram: false,
                is_pinned_system: false,
            },
            WaitingAdmissionCandidate {
                queue_idx: 2,
                rem_tokens: 5_000,
                matched_len: 28_000,
                in_vram: true,
                is_pinned_system: false,
            },
            WaitingAdmissionCandidate {
                queue_idx: 3,
                rem_tokens: 2_500,
                matched_len: 16_000,
                in_vram: true,
                is_pinned_system: false,
            },
        ];
        // VRAM-resident with smallest remaining tail beats DDR5 hit and cold FIFO head.
        assert_eq!(select_waiting_admission_index(&cands, 0), Some((3, true)));
        // Hard starvation cap forces FIFO head once ORAS_MAX_BYPASS is reached.
        assert_eq!(select_waiting_admission_index(&cands, ORAS_MAX_BYPASS), Some((0, false)));

        // Without VRAM hits, a fast DDR5/short hit bypasses a long cold miss.
        let ddr5_only = [cands[0], cands[1]];
        assert_eq!(select_waiting_admission_index(&ddr5_only, 0), Some((1, true)));

        // When FIFO head is already VRAM-resident and shortest, no bypass is counted.
        let fifo_hot = [cands[3], cands[2], cands[0]];
        assert_eq!(select_waiting_admission_index(&fifo_hot, 0), Some((3, false)));

        // A cold 20K prompt matching only a Tier-2 pinned 2K system prompt in VRAM must NOT
        // hijack ORAS ahead of a 1K-tail DDR5 warm hit!
        let pinned_sys_vs_ddr5 = [
            WaitingAdmissionCandidate {
                queue_idx: 0,
                rem_tokens: 18_000,
                matched_len: 2_000,
                in_vram: true,
                is_pinned_system: true,
            },
            WaitingAdmissionCandidate {
                queue_idx: 1,
                rem_tokens: 1_000,
                matched_len: 24_000,
                in_vram: false,
                is_pinned_system: false,
            },
            WaitingAdmissionCandidate {
                queue_idx: 2,
                rem_tokens: 16_000,
                matched_len: 2_000,
                in_vram: true,
                is_pinned_system: true,
            },
        ];
        assert_eq!(select_waiting_admission_index(&pinned_sys_vs_ddr5, 0), Some((1, true)));
    }

    #[test]
    fn cooldown_preserves_1_to_1_under_budget_and_scales_by_prefill_load() {
        assert_eq!(b0_cooldown_for_load(50_000_000, 2, 1), 1);
        assert_eq!(b0_cooldown_for_load(209_000_000, 2, 1), 1);
        assert_eq!(b0_cooldown_for_load(220_000_000, 2, 1), 2);
        assert_eq!(b0_cooldown_for_load(330_000_000, 2, 1), 3);
        assert_eq!(b0_cooldown_for_load(500_000_000, 3, 1), 3);
        // Solo L=1 decoder keeps full cooldown even with >=2 prefillers so it finishes at ~40 tok/s
        // instead of stalling into congestion-collapsed multi-batch queues (#35).
        assert_eq!(b0_cooldown_for_load(330_000_000, 1, 2), 3);
        assert_eq!(b0_cooldown_for_load(500_000_000, 1, 3), 3);
        assert_eq!(b0_cooldown_for_load(330_000_000, 1, 1), 3);
    }

    #[test]
    fn hit_first_preempts_long_miss_and_allows_bounded_fast_tail_join() {
        let slots = [(0, 40_000), (1, 2_815), (2, 180)];
        assert_eq!(select_b0_prefill_candidate(&slots, 0, 0), Some((2, true)));
        assert_eq!(
            select_b0_prefill_candidate(&slots, B0_MAX_FAST_PREEMPTS, 0),
            Some((0, false))
        );
        // Ultra-short fast tail (<= 64 tok) joins decode even at preempt cap, bounded by chain cap.
        let with_tail = [(0, 40_000), (1, 2_815), (2, 32)];
        assert_eq!(
            select_b0_prefill_candidate(&with_tail, B0_MAX_FAST_PREEMPTS, 0),
            Some((2, true))
        );
        assert_eq!(
            select_b0_prefill_candidate(&with_tail, B0_MAX_FAST_PREEMPTS, B0_MAX_FAST_CHAIN),
            Some((0, false))
        );
        let short_prompt = [(0, 40_000), (1, 2_815)];
        assert_eq!(select_b0_prefill_candidate(&short_prompt, 0, 0), Some((1, true)));
        let long_only = [(0, 40_000), (1, 12_000)];
        assert_eq!(select_b0_prefill_candidate(&long_only, 0, 0), Some((0, false)));
    }

    #[test]
    fn glimmer_b0_prefill_step_fuses_tail_and_preserves_checkpoints_and_non_glimmer() {
        // Glimmer final tail 80 tok and 180 tok fuse prefill + sample in one SlotPrefill pass.
        assert_eq!(
            plan_b0_prefill_step(true, 4_000, 4_080, None, 512, 384),
            B0PrefillStepPlan::SlotPrefill { end: 4_080, is_last: true }
        );
        assert_eq!(
            plan_b0_prefill_step(true, 4_000, 4_180, None, 512, 384),
            B0PrefillStepPlan::SlotPrefill { end: 4_180, is_last: true }
        );
        // When SLOWeave caps tc_chunk=128, a 180-tok tail respects the cap via PfLarge(128).
        assert_eq!(
            plan_b0_prefill_step(true, 65_000, 65_180, None, 512, 128),
            B0PrefillStepPlan::PfLarge { end: 65_128 }
        );
        // Pending checkpoint at +80 tok uses single 128-cap SlotPrefill without skipping checkpoint.
        assert_eq!(
            plan_b0_prefill_step(true, 4_000, 5_000, Some(4_080), 512, 384),
            B0PrefillStepPlan::SlotPrefill { end: 4_080, is_last: false }
        );
        // Non-Glimmer keeps legacy 64-tok fallback and never fuses 180-tok tails into SlotPrefill.
        assert_eq!(
            plan_b0_prefill_step(false, 4_000, 4_080, None, 512, 384),
            B0PrefillStepPlan::SlotPrefill { end: 4_064, is_last: false }
        );
        assert_eq!(
            plan_b0_prefill_step(false, 4_000, 4_180, None, 512, 384),
            B0PrefillStepPlan::PfLarge { end: 4_179 }
        );
    }

    #[test]
    fn pmi_refresh_triggers_at_128_for_short_and_every_512_thereafter() {
        assert_eq!(should_refresh_pmi(64, PMI_SHORT_REFRESH_TOK), None);
        let next = should_refresh_pmi(128, PMI_SHORT_REFRESH_TOK).expect("refresh at 128");
        assert_eq!(next, 640);
        assert_eq!(should_refresh_pmi(639, next), None);
        assert_eq!(should_refresh_pmi(640, next), Some(1152));
    }

    #[test]
    fn adaptive_df2_k_tracks_confidence_survival_curve() {
        // High-confidence code/math: verify full 7 drafts.
        assert_eq!(pick_adaptive_df2_k(&[0.95; 7], 7), 7);
        // Very low confidence on first draft: fall back to single-token decode (k = 0).
        assert_eq!(pick_adaptive_df2_k(&[0.10, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90], 7), 0);
        // Declining prose confidence: stop mid-block instead of paying full ver8 cost.
        let mid = pick_adaptive_df2_k(&[0.85, 0.72, 0.55, 0.25, 0.15, 0.10, 0.05], 7);
        assert!((2..=4).contains(&mid), "expected intermediate k in 2..=4, got {mid}");
        // Respect max_k cap (e.g., near max_tokens).
        assert_eq!(pick_adaptive_df2_k(&[0.95; 7], 3), 3);
    }

    #[test]
    fn curvek_adapts_mb_k_blk_to_right_censored_acceptance_curve() {
        let mut ck = CurveKTracker::new();
        // Low-acceptance prose batch at B=4: rejects at pos 1..2 -> must trim k_blk well below 8.
        for _ in 0..20 {
            ck.observe_round(4, 8, &[2, 2, 1, 2], 18_000.0);
            ck.observe_step_us(4, 3, 10_000.0);
        }
        let k_low = ck.pick_k_blk(4, 8);
        assert!(k_low <= 4, "expected trimmed k_blk <= 4 for low-accept prose, got {k_low}");

        // High-acceptance code batch at B=4: accepts 7..8 -> must expand back to >= 6.
        for _ in 0..40 {
            ck.observe_round(4, 8, &[8, 8, 7, 8], 16_000.0);
            ck.observe_step_us(4, 8, 16_000.0);
        }
        let k_high = ck.pick_k_blk(4, 8);
        assert!(k_high >= 6, "expected wide k_blk >= 6 for high-accept code, got {k_high}");
    }
}
