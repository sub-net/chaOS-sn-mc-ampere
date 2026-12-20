//! Host-side suffix, consensus, and numeric-progression speculative drafter.
//!
//! Clean Rust port of Strata's `SuffixDrafter` (C1):
//! - 8-way open-addressed trigram hash table storing most-recent positions first
//! - Plain longest-suffix match (`cons_single == 0`) or consensus-filtered match (`cons_single > 0`)
//! - Multi-column numeric progression drafter (periods `p = 1..=8`, degree `0..=3` backward-difference
//!   polynomials, handling partial trailing numbers and partial trailing separators)

const WAYS: usize = 8;
const EMPTY_POS: u32 = u32::MAX;
const NUMERIC_WINDOW: usize = 512;
const MAX_PERIOD: usize = 8;
const MAX_SEP_LEN: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSource {
    None,
    Suffix,
    Numeric,
    Grammar,
}

#[inline]
fn mix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    h
}

#[inline]
fn trigram_hash(a: u32, b: u32, c: u32) -> u64 {
    let h = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (c as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    mix64(h)
}

#[inline]
fn cont_tok(tokens: &[u32], p: usize, j: usize, draft: &[u32]) -> u32 {
    let idx = p + 1 + j;
    if idx < tokens.len() {
        tokens[idx]
    } else {
        draft[idx - tokens.len()]
    }
}

#[derive(Debug, Clone, Copy)]
struct DigitRun {
    start: usize,
    end: usize,
    val: Option<i64>,
    leading_zero: bool,
}

#[derive(Debug, Clone, Copy)]
struct PolyFit {
    deg: usize,
    diag: [i64; 4],
    zero_pad: usize,
}

impl PolyFit {
    fn fit(samples: &[DigitRun]) -> Option<Self> {
        for deg in 0..=3 {
            let need = if deg == 0 { 3 } else { deg + 2 };
            if samples.len() < need {
                continue;
            }
            let slice = &samples[samples.len() - need..];
            let mut vals = [0i64; 5];
            let mut valid = true;
            for (i, r) in slice.iter().enumerate() {
                if let Some(v) = r.val {
                    vals[i] = v;
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid {
                continue;
            }

            let mut diff = [[0i64; 5]; 4];
            diff[0][..need].copy_from_slice(&vals[..need]);
            let mut ok = true;
            for order in 1..=deg {
                let len = need - order;
                for j in 0..len {
                    match diff[order - 1][j + 1].checked_sub(diff[order - 1][j]) {
                        Some(d) => diff[order][j] = d,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }

            let last_len = need - deg;
            let target = diff[deg][0];
            if diff[deg][1..last_len].iter().all(|&d| d == target) {
                let mut diag = [0i64; 4];
                for order in 0..=deg {
                    diag[order] = diff[order][need - order - 1];
                }
                let first_len = slice[0].end - slice[0].start;
                let zero_pad = if first_len > 1
                    && slice.iter().all(|r| r.end - r.start == first_len)
                    && slice.iter().any(|r| r.leading_zero)
                {
                    first_len
                } else {
                    0
                };
                return Some(Self {
                    deg,
                    diag,
                    zero_pad,
                });
            }
        }
        None
    }

    fn next_val(&mut self) -> Option<i64> {
        for order in (0..self.deg).rev() {
            self.diag[order] = self.diag[order].checked_add(self.diag[order + 1])?;
        }
        let v = self.diag[0];
        if v < 0 {
            None
        } else {
            Some(v)
        }
    }
}

fn format_digits(mut val: i64, zero_pad: usize, d0: u32, buf: &mut [u32; 24]) -> usize {
    if val < 0 {
        return 0;
    }
    let mut rev = [0u32; 24];
    let mut len = 0usize;
    if val == 0 {
        rev[0] = d0;
        len = 1;
    } else {
        while val > 0 && len < 24 {
            rev[len] = d0 + ((val % 10) as u32);
            val /= 10;
            len += 1;
        }
    }
    let pad = zero_pad.min(24).saturating_sub(len);
    let total = pad + len;
    for slot in buf.iter_mut().take(pad) {
        *slot = d0;
    }
    for i in 0..len {
        buf[pad + i] = rev[len - 1 - i];
    }
    total
}

pub struct SuffixDrafter {
    min_match: usize,
    max_match: usize,
    cons_single: usize,
    digit0: Option<u32>,
    grammar_templates: Vec<Vec<u32>>,
    tokens: Vec<u32>,
    buckets: Vec<[u32; WAYS]>,
    mask: usize,
    occupied: usize,
}

impl SuffixDrafter {
    pub fn new(
        min_match: usize,
        max_match: usize,
        capacity_tokens: usize,
        digit0: Option<u32>,
    ) -> Self {
        let min_match = min_match.max(3);
        let max_match = max_match.max(min_match);
        let cap = capacity_tokens
            .saturating_mul(2)
            .max(64)
            .next_power_of_two();
        Self {
            min_match,
            max_match,
            cons_single: 0,
            digit0,
            grammar_templates: Vec::new(),
            tokens: Vec::with_capacity(capacity_tokens.min(65_536)),
            buckets: vec![[EMPTY_POS; WAYS]; cap],
            mask: cap - 1,
            occupied: 0,
        }
    }

    pub fn set_consensus(&mut self, single_min: usize) {
        self.cons_single = single_min;
    }

    /// Install deterministic grammar/tool-call token templates (`GaaD`, arxiv:2611.28349).
    /// When the tail matches one or more templates, proposes only the unambiguous common
    /// continuation (out-degree 1) so proposals are verified losslessly by the target model.
    pub fn set_grammar_templates(&mut self, templates: Vec<Vec<u32>>) {
        self.grammar_templates = templates;
    }

    #[cfg(test)]
    pub fn reset(&mut self) {
        self.tokens.clear();
        self.occupied = 0;
        self.buckets.fill([EMPTY_POS; WAYS]);
    }

    pub fn append(&mut self, tokens: &[u32]) {
        self.tokens.reserve(tokens.len());
        for &tok in tokens {
            let pos = self.tokens.len();
            self.tokens.push(tok);
            if pos >= 2 {
                self.insert_trigram(pos);
            }
        }
    }

    fn grow(&mut self, upto_pos: usize) {
        let new_cap = self.buckets.len().saturating_mul(2);
        self.buckets = vec![[EMPTY_POS; WAYS]; new_cap];
        self.mask = new_cap - 1;
        self.occupied = 0;
        for p in 2..upto_pos {
            self.insert_trigram_no_grow(p);
        }
    }

    fn insert_trigram(&mut self, pos: usize) {
        if (self.occupied + 1) * 2 >= self.buckets.len() {
            self.grow(pos);
        }
        self.insert_trigram_no_grow(pos);
    }

    fn insert_trigram_no_grow(&mut self, pos: usize) {
        let a = self.tokens[pos - 2];
        let b = self.tokens[pos - 1];
        let c = self.tokens[pos];
        let mut idx = (trigram_hash(a, b, c) as usize) & self.mask;
        loop {
            let p0 = self.buckets[idx][0];
            if p0 == EMPTY_POS {
                self.buckets[idx][0] = pos as u32;
                self.occupied += 1;
                return;
            }
            let p0u = p0 as usize;
            if self.tokens[p0u - 2] == a && self.tokens[p0u - 1] == b && self.tokens[p0u] == c {
                self.buckets[idx].copy_within(0..WAYS - 1, 1);
                self.buckets[idx][0] = pos as u32;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn lookup_trigram(&self, a: u32, b: u32, c: u32) -> Option<&[u32; WAYS]> {
        let mut idx = (trigram_hash(a, b, c) as usize) & self.mask;
        loop {
            let p0 = self.buckets[idx][0];
            if p0 == EMPTY_POS {
                return None;
            }
            let p0u = p0 as usize;
            if self.tokens[p0u - 2] == a && self.tokens[p0u - 1] == b && self.tokens[p0u] == c {
                return Some(&self.buckets[idx]);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn match_len(&self, p: usize, end: usize) -> usize {
        let max_m = self.max_match.min(p + 1);
        let mut m = 3usize;
        while m < max_m && self.tokens[p - m] == self.tokens[end - m] {
            m += 1;
        }
        m
    }

    fn propose_plain(&self, max_k: usize, out: &mut [u32]) -> usize {
        let n = self.tokens.len();
        if max_k == 0 || n < self.min_match {
            return 0;
        }
        let end = n - 1;
        let Some(bucket) = self.lookup_trigram(
            self.tokens[end - 2],
            self.tokens[end - 1],
            self.tokens[end],
        ) else {
            return 0;
        };

        let mut best_p = usize::MAX;
        let mut best_len = 0usize;
        for &pos in bucket {
            if pos == EMPTY_POS {
                break;
            }
            let p = pos as usize;
            if p + 1 >= n {
                continue;
            }
            let m = self.match_len(p, end);
            if m >= self.min_match && m > best_len {
                best_len = m;
                best_p = p;
            }
        }
        if best_p == usize::MAX {
            return 0;
        }
        for j in 0..max_k {
            out[j] = cont_tok(&self.tokens, best_p, j, out);
        }
        max_k
    }

    fn propose_consensus(&self, max_k: usize, out: &mut [u32]) -> usize {
        let n = self.tokens.len();
        if max_k == 0 || n < self.min_match {
            return 0;
        }
        let end = n - 1;
        let Some(bucket) = self.lookup_trigram(
            self.tokens[end - 2],
            self.tokens[end - 1],
            self.tokens[end],
        ) else {
            return 0;
        };

        let mut occ_p = [0usize; WAYS];
        let mut occ_len = [0usize; WAYS];
        let mut m = 0usize;
        for &pos in bucket {
            if pos == EMPTY_POS {
                break;
            }
            let p = pos as usize;
            if p + 1 >= n {
                continue;
            }
            let ml = self.match_len(p, end);
            if ml >= self.min_match {
                occ_p[m] = p;
                occ_len[m] = ml;
                m += 1;
            }
        }

        if m == 0 {
            return 0;
        }
        if m == 1 {
            if occ_len[0] < self.cons_single {
                return 0;
            }
            let p = occ_p[0];
            for j in 0..max_k {
                out[j] = cont_tok(&self.tokens, p, j, out);
            }
            return max_k;
        }

        for j in 0..max_k {
            let tok = cont_tok(&self.tokens, occ_p[0], j, out);
            for &p in &occ_p[1..m] {
                if cont_tok(&self.tokens, p, j, out) != tok {
                    return j;
                }
            }
            out[j] = tok;
        }
        max_k
    }

    fn numeric_progression_draft(&self, max_k: usize, out: &mut [u32]) -> usize {
        let Some(d0) = self.digit0 else {
            return 0;
        };
        if max_k == 0 || self.tokens.len() < 3 {
            return 0;
        }
        let is_digit = |t: u32| t >= d0 && t < d0 + 10;

        let n = self.tokens.len();
        let mut win_start = n.saturating_sub(NUMERIC_WINDOW);
        if win_start > 0 && is_digit(self.tokens[win_start - 1]) {
            while win_start < n && is_digit(self.tokens[win_start]) {
                win_start += 1;
            }
        }
        let win = &self.tokens[win_start..n];

        let mut runs: Vec<DigitRun> = Vec::with_capacity(64);
        let mut i = 0usize;
        while i < win.len() {
            if is_digit(win[i]) {
                let start = i;
                let mut val: Option<i64> = Some(0);
                while i < win.len() && is_digit(win[i]) {
                    let dig = (win[i] - d0) as i64;
                    val = val.and_then(|acc| {
                        if i - start >= 18 {
                            None
                        } else {
                            acc.checked_mul(10)?.checked_add(dig)
                        }
                    });
                    i += 1;
                }
                runs.push(DigitRun {
                    start,
                    end: i,
                    val,
                    leading_zero: (i - start) > 1 && win[start] == d0,
                });
            } else {
                i += 1;
            }
        }

        let r_cnt = runs.len();
        if r_cnt < 3 {
            return 0;
        }
        let ns = r_cnt - 1;
        let tail = &win[runs[r_cnt - 1].end..win.len()];

        for p in 1..=MAX_PERIOD {
            if ns < 2 * p {
                break;
            }
            if tail.is_empty() {
                let k = self.try_numeric_period(win, &runs, p, true, d0, max_k, out);
                if k > 0 {
                    return k;
                }
                let k = self.try_numeric_period(win, &runs, p, false, d0, max_k, out);
                if k > 0 {
                    return k;
                }
            } else {
                let k = self.try_numeric_period(win, &runs, p, false, d0, max_k, out);
                if k > 0 {
                    return k;
                }
            }
        }
        0
    }

    #[allow(clippy::too_many_arguments)]
    fn try_numeric_period(
        &self,
        win: &[u32],
        runs: &[DigitRun],
        p: usize,
        partial_num: bool,
        d0: u32,
        max_k: usize,
        out: &mut [u32],
    ) -> usize {
        let r_cnt = runs.len();
        let ns = r_cnt - 1;
        let sep_at = |idx: usize| &win[runs[idx].end..runs[idx + 1].start];

        let mut tmpl_sep: [&[u32]; MAX_PERIOD] = [&[]; MAX_PERIOD];
        for idx in (ns - p)..ns {
            let s = sep_at(idx);
            if s.is_empty() || s.len() > MAX_SEP_LEN {
                return 0;
            }
            tmpl_sep[idx % p] = s;
        }

        let mut first_sep = ns;
        while first_sep > 0 && sep_at(first_sep - 1) == tmpl_sep[(first_sep - 1) % p] {
            first_sep -= 1;
        }
        if ns - first_sep < 2 * p {
            return 0;
        }

        let m = if partial_num { r_cnt - 1 } else { r_cnt };
        if m <= first_sep {
            return 0;
        }
        let tail = &win[runs[r_cnt - 1].end..win.len()];
        if !partial_num && !tail.is_empty() {
            let expected_sep = tmpl_sep[(m - 1) % p];
            if !expected_sep.starts_with(tail) {
                return 0;
            }
        }

        // Fit degree 0..=3 backward-difference polynomials per column `0..p`.
        let mut col_fits: [Option<PolyFit>; MAX_PERIOD] = [None; MAX_PERIOD];
        let mut col_samples: Vec<DigitRun> = Vec::with_capacity(32);
        for (c, fit_slot) in col_fits.iter_mut().enumerate().take(p) {
            col_samples.clear();
            for (idx, &run) in runs.iter().enumerate().take(m).skip(first_sep) {
                if idx % p == c {
                    col_samples.push(run);
                }
            }
            *fit_slot = PolyFit::fit(&col_samples);
        }

        let mut emitted = 0usize;
        let mut digit_buf = [0u32; 24];

        let mut cur_idx = m;
        if partial_num {
            // Last run `runs[m]` must be a strict prefix of the predicted value for column `m % p`.
            let col = cur_idx % p;
            let Some(ref mut poly) = col_fits[col] else {
                return 0;
            };
            let Some(pred_val) = poly.next_val() else {
                return 0;
            };
            let dlen = format_digits(pred_val, poly.zero_pad, d0, &mut digit_buf);
            let partial_slice = &win[runs[m].start..runs[m].end];
            if dlen <= partial_slice.len() || !digit_buf[..dlen].starts_with(partial_slice) {
                return 0;
            }
            for &dt in &digit_buf[partial_slice.len()..dlen] {
                if emitted >= max_k {
                    return emitted;
                }
                out[emitted] = dt;
                emitted += 1;
            }
            // Emit separator after the completed partial run `cur_idx`, then advance to `cur_idx + 1`.
            let sep = tmpl_sep[cur_idx % p];
            cur_idx += 1;
            if col_fits[cur_idx % p].is_none() {
                return emitted;
            }
            for &st in sep {
                if emitted >= max_k {
                    return emitted;
                }
                out[emitted] = st;
                emitted += 1;
            }
        } else if tail.is_empty() {
            // Trailing number must be verified by its column fit before emitting the separator after it.
            if col_fits[(m - 1) % p].is_none() || col_fits[cur_idx % p].is_none() {
                return 0;
            }
            for &st in tmpl_sep[(m - 1) % p] {
                if emitted >= max_k {
                    return emitted;
                }
                out[emitted] = st;
                emitted += 1;
            }
        } else {
            // Complete or partial trailing separator leading into column `cur_idx % p`.
            if col_fits[cur_idx % p].is_none() {
                return 0;
            }
            let expected_sep = tmpl_sep[(m - 1) % p];
            for &st in &expected_sep[tail.len()..] {
                if emitted >= max_k {
                    return emitted;
                }
                out[emitted] = st;
                emitted += 1;
            }
        }

        // Project alternating numbers and separators until `emitted == max_k`.
        while emitted < max_k {
            let col = cur_idx % p;
            let Some(ref mut poly) = col_fits[col] else {
                break;
            };
            let Some(pred_val) = poly.next_val() else {
                break;
            };
            let dlen = format_digits(pred_val, poly.zero_pad, d0, &mut digit_buf);
            if dlen == 0 {
                break;
            }
            for &dt in &digit_buf[..dlen] {
                if emitted >= max_k {
                    return emitted;
                }
                out[emitted] = dt;
                emitted += 1;
            }
            let sep = tmpl_sep[cur_idx % p];
            cur_idx += 1;
            if emitted >= max_k {
                break;
            }
            if col_fits[cur_idx % p].is_none() {
                break;
            }
            for &st in sep {
                if emitted >= max_k {
                    return emitted;
                }
                out[emitted] = st;
                emitted += 1;
            }
        }

        emitted
    }

    pub fn propose(&self, max_k: usize, out: &mut [u32]) -> (usize, DraftSource) {
        let cap = max_k.min(out.len());
        if cap == 0 {
            return (0, DraftSource::None);
        }

        let nl = if self.cons_single > 0 {
            self.propose_consensus(cap, out)
        } else {
            self.propose_plain(cap, out)
        };

        if self.digit0.is_some() {
            if cap <= 64 {
                let mut num_buf = [0u32; 64];
                let nn = self.numeric_progression_draft(cap, &mut num_buf[..cap]);
                if nn > 0 && nn >= nl {
                    out[..nn].copy_from_slice(&num_buf[..nn]);
                    return (nn, DraftSource::Numeric);
                }
            } else {
                let mut num_buf = vec![0u32; cap];
                let nn = self.numeric_progression_draft(cap, &mut num_buf);
                if nn > 0 && nn >= nl {
                    out[..nn].copy_from_slice(&num_buf[..nn]);
                    return (nn, DraftSource::Numeric);
                }
            }
        }

        if !self.grammar_templates.is_empty() {
            let mut gram_buf = [0u32; 32];
            let gcap = cap.min(gram_buf.len());
            let ng = self.propose_grammar(gcap, &mut gram_buf[..gcap]);
            if ng >= 2 && ng >= nl {
                out[..ng].copy_from_slice(&gram_buf[..ng]);
                return (ng, DraftSource::Grammar);
            }
        }

        if nl > 0 {
            (nl, DraftSource::Suffix)
        } else {
            (0, DraftSource::None)
        }
    }

    /// Out-degree-1 grammar template continuation (`GaaD`, arxiv:2611.28349): finds the longest
    /// matching tail suffix across installed templates and emits only the tokens on which ALL
    /// matching templates agree.
    pub fn propose_grammar(&self, max_k: usize, out: &mut [u32]) -> usize {
        if max_k == 0 || self.grammar_templates.is_empty() || self.tokens.is_empty() {
            return 0;
        }
        let n = self.tokens.len();
        let mut best_match = 0usize;
        let mut matches: [(usize, usize); 32] = [(0, 0); 32];
        let mut n_matches = 0usize;

        for (ti, tpl) in self.grammar_templates.iter().enumerate() {
            if tpl.len() < 2 {
                continue;
            }
            let max_m = (tpl.len() - 1).min(n).min(24);
            for m in (1..=max_m).rev() {
                if m < best_match {
                    break;
                }
                if m == 1 && tpl[0] < 248_000 {
                    continue;
                }
                if self.tokens[n - m..] == tpl[..m] {
                    if m > best_match {
                        best_match = m;
                        n_matches = 0;
                    }
                    if n_matches < matches.len() {
                        matches[n_matches] = (ti, m);
                        n_matches += 1;
                    }
                    break;
                }
            }
        }
        if n_matches == 0 {
            return 0;
        }
        let (first_ti, first_pos) = matches[0];
        let first_tpl = &self.grammar_templates[first_ti];
        let mut k = 0usize;
        while k < max_k && first_pos + k < first_tpl.len() {
            let tok = first_tpl[first_pos + k];
            let all_agree = matches[1..n_matches].iter().all(|&(ti, pos)| {
                self.grammar_templates[ti].get(pos + k).copied() == Some(tok)
            });
            if !all_agree {
                break;
            }
            out[k] = tok;
            k += 1;
        }
        k
    }

    /// Out-degree-1 grammar continuation after appending temporary tokens `extra` (used for
    /// GaaD merge extending a neural DFlash2 draft row before target verify).
    pub fn propose_grammar_after(&mut self, extra: &[u32], max_k: usize, out: &mut [u32]) -> usize {
        if self.grammar_templates.is_empty() || max_k == 0 {
            return 0;
        }
        if extra.is_empty() {
            return self.propose_grammar(max_k, out);
        }
        let orig_len = self.tokens.len();
        self.tokens.extend_from_slice(extra);
        let k = self.propose_grammar(max_k, out);
        self.tokens.truncate(orig_len);
        k
    }

    pub fn propose_after(
        &mut self,
        extra: &[u32],
        max_k: usize,
        out: &mut [u32],
    ) -> (usize, DraftSource) {
        if extra.is_empty() {
            return self.propose(max_k, out);
        }
        let orig_len = self.tokens.len();
        self.tokens.extend_from_slice(extra);
        let res = self.propose(max_k, out);
        self.tokens.truncate(orig_len);
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const D0: u32 = 100;

    fn encode_ascii(s: &str) -> Vec<u32> {
        s.bytes()
            .map(|b| {
                if b.is_ascii_digit() {
                    D0 + (b - b'0') as u32
                } else {
                    1000 + b as u32
                }
            })
            .collect()
    }

    fn decode_ascii(toks: &[u32]) -> String {
        toks.iter()
            .map(|&t| {
                if (D0..D0 + 10).contains(&t) {
                    (b'0' + (t - D0) as u8) as char
                } else if (1000..1256).contains(&t) {
                    (t - 1000) as u8 as char
                } else {
                    '?'
                }
            })
            .collect()
    }

    #[test]
    fn plain_suffix_longest_and_recency_tiebreak() {
        let mut d = SuffixDrafter::new(3, 32, 256, None);
        // Two 3-token matches of [1, 2, 3]: older -> [10, 11], newer -> [20, 21]
        d.append(&[1, 2, 3, 10, 11, 99, 1, 2, 3, 20, 21, 88, 1, 2, 3]);
        let mut out = [0u32; 4];
        let (k, src) = d.propose(2, &mut out);
        assert_eq!(src, DraftSource::Suffix);
        assert_eq!(k, 2);
        assert_eq!(&out[..2], &[20, 21]);

        // Longer match (4 tokens) beats newer 3-token match
        d.reset();
        d.append(&[7, 1, 2, 3, 50, 51, 99, 8, 1, 2, 3, 60, 61, 88, 7, 1, 2]);
        let (k2, src2) = d.propose_after(&[3], 2, &mut out);
        assert_eq!(src2, DraftSource::Suffix);
        assert_eq!(k2, 2);
        assert_eq!(&out[..2], &[50, 51]);
    }

    #[test]
    fn plain_suffix_periodic_continuation() {
        let mut d = SuffixDrafter::new(3, 32, 256, None);
        d.append(&[10, 20, 30, 10, 20, 30]);
        let mut out = [0u32; 6];
        let (k, src) = d.propose(6, &mut out);
        assert_eq!(src, DraftSource::Suffix);
        assert_eq!(k, 6);
        assert_eq!(&out[..6], &[10, 20, 30, 10, 20, 30]);
    }

    #[test]
    fn consensus_stops_at_divergence_and_accepts_long_single() {
        let mut d = SuffixDrafter::new(3, 32, 256, None);
        d.set_consensus(8);

        // Two matches of [1, 2, 3]: agree on [10, 20], diverge on 30 vs 40
        d.append(&[1, 2, 3, 10, 20, 30, 99, 1, 2, 3, 10, 20, 40, 88, 1, 2, 3]);
        let mut out = [0u32; 6];
        let (k, src) = d.propose(6, &mut out);
        assert_eq!(src, DraftSource::Suffix);
        assert_eq!(k, 2);
        assert_eq!(&out[..2], &[10, 20]);

        // Single short match (< 8) rejected under consensus
        d.reset();
        d.append(&[1, 2, 3, 4, 5, 50, 51, 99, 1, 2, 3, 4, 5]);
        let (k_short, src_short) = d.propose(4, &mut out);
        assert_eq!(k_short, 0);
        assert_eq!(src_short, DraftSource::None);

        // Single long match (>= 8) accepted under consensus
        d.reset();
        d.append(&[1, 2, 3, 4, 5, 6, 7, 8, 70, 71, 72, 99, 1, 2, 3, 4, 5, 6, 7]);
        let (k_long, src_long) = d.propose_after(&[8], 3, &mut out);
        assert_eq!(src_long, DraftSource::Suffix);
        assert_eq!(k_long, 3);
        assert_eq!(&out[..3], &[70, 71, 72]);
    }

    #[test]
    fn numeric_progression_degree_0_1_2_3() {
        let mut d = SuffixDrafter::new(3, 32, 512, Some(D0));
        d.set_consensus(8);
        let mut out = [0u32; 16];

        // Degree 0 (constant)
        d.append(&encode_ascii("7, 7, 7"));
        let (k, src) = d.propose(6, &mut out);
        assert_eq!(src, DraftSource::Numeric);
        assert_eq!(decode_ascii(&out[..k]), ", 7, 7");

        // Degree 1 (linear)
        d.reset();
        d.append(&encode_ascii("1, 2, 3, 4"));
        let (k, src) = d.propose(9, &mut out);
        assert_eq!(src, DraftSource::Numeric);
        assert_eq!(decode_ascii(&out[..k]), ", 5, 6, 7");

        // Degree 2 (squares)
        d.reset();
        d.append(&encode_ascii("1, 4, 9, 16"));
        let (k, src) = d.propose(8, &mut out);
        assert_eq!(src, DraftSource::Numeric);
        assert_eq!(decode_ascii(&out[..k]), ", 25, 36");

        // Degree 3 (cubes)
        d.reset();
        d.append(&encode_ascii("1, 8, 27, 64, 125"));
        let (k, src) = d.propose(10, &mut out);
        assert_eq!(src, DraftSource::Numeric);
        assert_eq!(decode_ascii(&out[..k]), ", 216, 343");
    }

    #[test]
    fn numeric_progression_multicolumn_csv_and_json() {
        let mut d = SuffixDrafter::new(3, 32, 1024, Some(D0));
        d.set_consensus(8);
        let mut out = [0u32; 32];

        // Multi-column JSON rows (period p = 2)
        let json_rows = r#"{"id": 1, "val": 10}, {"id": 2, "val": 20}, {"id": 3, "val": 30}"#;
        d.append(&encode_ascii(json_rows));
        let (k, src) = d.propose(22, &mut out);
        assert_eq!(src, DraftSource::Numeric);
        assert_eq!(decode_ascii(&out[..k]), r#", {"id": 4, "val": 40}"#);

        // Multi-column CSV with preamble numbers before the table
        d.reset();
        let csv = "Total 99 rows:\n1,10,100\n2,20,400\n3,30,900\n4,40,1600";
        d.append(&encode_ascii(csv));
        let (k, src) = d.propose(10, &mut out);
        assert_eq!(src, DraftSource::Numeric);
        assert_eq!(decode_ascii(&out[..k]), "\n5,50,2500");
    }

    #[test]
    fn numeric_progression_partial_number_and_partial_separator() {
        let mut d = SuffixDrafter::new(3, 32, 1024, Some(D0));
        d.set_consensus(8);
        let mut out = [0u32; 24];

        // Partial trailing number ("10" of "103")
        d.append(&encode_ascii("100, 101, 102, 1"));
        let (k, src) = d.propose_after(&encode_ascii("0"), 7, &mut out);
        assert_eq!(src, DraftSource::Numeric);
        assert_eq!(decode_ascii(&out[..k]), "3, 104,");

        // Partial trailing number in multi-column JSON ("4" of "40")
        d.reset();
        d.append(&encode_ascii(
            r#"{"id": 1, "val": 10}, {"id": 2, "val": 20}, {"id": 3, "val": 30}, {"id": 4, "val": 4"#,
        ));
        let (k, src) = d.propose(12, &mut out);
        assert_eq!(src, DraftSource::Numeric);
        assert_eq!(decode_ascii(&out[..k]), r#"0}, {"id": 5"#);

        // Partial trailing separator (only ", " of ", \"val\": ")
        d.reset();
        d.append(&encode_ascii(
            r#"{"id": 1, "val": 10}, {"id": 2, "val": 20}, {"id": 3, "val": 30}, {"id": 4, "#,
        ));
        let (k, src) = d.propose(12, &mut out);
        assert_eq!(src, DraftSource::Numeric);
        assert_eq!(decode_ascii(&out[..k]), r#""val": 40}, "#);

        // Complete trailing separator
        d.reset();
        d.append(&encode_ascii("10, 20, 30, "));
        let (k, src) = d.propose(8, &mut out);
        assert_eq!(src, DraftSource::Numeric);
        assert_eq!(decode_ascii(&out[..k]), "40, 50, ");
    }

    #[test]
    fn numeric_progression_zero_padded_and_non_polynomial_reject() {
        let mut d = SuffixDrafter::new(3, 32, 512, Some(D0));
        d.set_consensus(8);
        let mut out = [0u32; 16];

        // Zero-padded partial "0" of "04"
        d.append(&encode_ascii("01, 02, 03, 0"));
        let (k, src) = d.propose(9, &mut out);
        assert_eq!(src, DraftSource::Numeric);
        assert_eq!(decode_ascii(&out[..k]), "4, 05, 06");

        // Exponential sequence (not degree <= 3) must not falsely draft
        d.reset();
        d.append(&encode_ascii("1, 2, 4, 8, 16"));
        let (k, src) = d.propose(6, &mut out);
        assert_eq!(k, 0);
        assert_eq!(src, DraftSource::None);
    }

    #[test]
    fn grammar_templates_emit_only_out_degree_one_forced_tokens() {
        let mut d = SuffixDrafter::new(3, 64, 512, Some(D0));
        const TC: u32 = 248_058;
        let t1 = vec![TC, 10, 20, 30, 40, 50, 60];
        let t2 = vec![TC, 10, 20, 31, 41, 51, 61];
        d.set_grammar_templates(vec![t1, t2]);

        d.append(&[TC]);
        let mut out = [0u32; 16];
        let (k, src) = d.propose(8, &mut out);
        assert_eq!(src, DraftSource::Grammar);
        assert_eq!(&out[..k], &[10, 20]);

        let k2 = d.propose_grammar_after(&[10, 20, 30], 8, &mut out);
        assert_eq!(&out[..k2], &[40, 50, 60]);
    }
}
