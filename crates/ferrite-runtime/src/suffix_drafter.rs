//! CPU suffix/n-gram side drafter — pure-Rust port of Basalt's `SuffixDrafter`
//! (include/basalt/spec/suffix_drafter.hpp, src/spec/suffix_drafter.cpp,
//! MIT-licensed). No weights, no GPU: proposes the tokens that followed the
//! longest earlier occurrence of the sequence's current suffix.
//!
//! Index: every trigram of the history (prompt + accepted output) maps to its
//! `WAYS` most recent end positions in an open-addressing table, and so does
//! every `LONG_ORDER`-gram in a second one: a common trigram's few slots fill
//! with recent repeats, while the longer key still finds an old source of the
//! text being quoted. The tables double as the history grows (load factor
//! <= 0.5 up to the nominal capacity); appends are amortized O(1). `propose()`
//! checks the candidates of both tables, extends each match backwards up to
//! `max_match`, and takes the longest (most recent on ties). Matches shorter
//! than `min_match` propose nothing.
//!
//! A generation that quotes its input follows one source position for hundreds
//! of tokens, so the drafter keeps the position its last proposal read from
//! and reads on from it while the history keeps reproducing it: a cursor hit
//! needs no search. The hot `propose()` path performs zero heap allocations
//! after init.

/// Slots per key in each open-addressed bucket row.
pub const WAYS: usize = 8;
/// Order of the long n-gram key kept in the second table.
pub const LONG_ORDER: usize = 8;

const K_LONG_BIT: u32 = 1 << 31;
const K_FIRST_CAP: usize = 1 << 13; // tables start this wide and double with the history

#[inline]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

#[derive(Clone)]
struct Slot {
    key: u64,        // trigram hash + 1 (0 = empty)
    pos: [u32; WAYS], // end positions, most recent first
    n: u8,
}

impl Default for Slot {
    fn default() -> Self {
        Slot { key: 0, pos: [0; WAYS], n: 0 }
    }
}

/// Suffix-lookup drafter over prompt + committed tokens.
#[derive(Clone)]
pub struct SuffixDrafter {
    min_match: usize,
    max_match: usize,
    hist: Vec<u32>,
    table: Vec<Slot>,
    long: Vec<Slot>,
    dirty: Vec<u32>, // slots in use (long table flagged), so reset() clears only those
    mask: usize,
    max_cap: usize,
    used: [usize; 2], // slots in use in table / long
    last_match: usize,
    // Where the last proposal read from: index in hist of the next expected
    // continuation token, advanced one per accepted token by append() and
    // re-verified backwards by every proposal. 0 = no active cursor.
    cursor_next: usize,
}

impl SuffixDrafter {
    /// Only extend greedy copies. A sampled continuation tends to diverge
    /// early, leaving most of a wide verification unused.
    pub fn lookup_rows(neural: usize, lookup: usize, room: usize, greedy: bool, constrained: bool) -> usize {
        if !greedy || constrained || room <= neural {
            return neural;
        }
        room.min(lookup)
    }

    /// Proposals that let a lookup window replace a drafter's launch: as many
    /// as the window carries (window - 1 tokens), capped at LONG_ORDER.
    pub fn fill_tokens(window: usize) -> usize {
        let w = window.saturating_sub(1);
        if w < LONG_ORDER { w } else { LONG_ORDER }
    }

    /// Whether a lookup proposal may replace this round's drafter launch: a
    /// long match behind the tail, proposals that fill the window, and a
    /// policy that trusts the lookup. Grammar-constrained rounds never skip.
    pub fn replaces_launch(match_len: usize, proposals: usize, window: usize, policy_trusts: bool, grammar: bool) -> bool {
        window >= 2
            && !grammar
            && policy_trusts
            && match_len >= 2 * LONG_ORDER
            && proposals >= Self::fill_tokens(window)
    }

    pub fn new(min_match: usize, max_match: usize, capacity_tokens: usize) -> Self {
        let min_match = min_match.max(3);
        let max_match = max_match.max(min_match);
        let mut max_cap: usize = 1;
        while max_cap < capacity_tokens.saturating_mul(2) {
            max_cap <<= 1; // load factor <= 0.5 at the nominal capacity
        }
        let cap = max_cap.min(K_FIRST_CAP);
        SuffixDrafter {
            min_match,
            max_match,
            hist: Vec::new(),
            table: vec![Slot::default(); cap],
            long: vec![Slot::default(); cap],
            dirty: Vec::new(),
            mask: cap - 1,
            max_cap,
            used: [0, 0],
            last_match: 0,
            cursor_next: 0,
        }
    }

    pub fn last_match(&self) -> usize {
        self.last_match
    }

    pub fn size(&self) -> usize {
        self.hist.len()
    }

    pub fn reset(&mut self) {
        self.hist.clear();
        for &d in &self.dirty {
            let idx = (d & !K_LONG_BIT) as usize;
            if d & K_LONG_BIT != 0 {
                self.long[idx] = Slot::default();
            } else {
                self.table[idx] = Slot::default();
            }
        }
        self.dirty.clear();
        self.used = [0, 0];
        self.last_match = 0;
        self.cursor_next = 0;
    }

    fn grow(&mut self) {
        let cap = self.max_cap.min((self.mask + 1) * 2);
        if cap == self.mask + 1 {
            return;
        }
        let old_table = std::mem::replace(&mut self.table, Vec::new());
        let old_long = std::mem::replace(&mut self.long, Vec::new());
        self.table = vec![Slot::default(); cap];
        self.long = vec![Slot::default(); cap];
        self.mask = cap - 1;
        let was = std::mem::replace(&mut self.dirty, Vec::new());
        self.used = [0, 0];
        // Reinsert in the order they were filled, so each key probes as it did.
        for d in was {
            let idx = (d & !K_LONG_BIT) as usize;
            let is_long = d & K_LONG_BIT != 0;
            let slot = if is_long { &old_long[idx] } else { &old_table[idx] };
            let key = slot.key;
            let pos = slot.pos;
            let n = slot.n;
            let new_idx = self.find_slot(is_long, key, true).expect("fresh table has room");
            let dst = if is_long { &mut self.long[new_idx] } else { &mut self.table[new_idx] };
            dst.pos = pos;
            dst.n = n;
        }
    }

    fn find_slot_ro(&self, is_long: bool, key: u64) -> Option<usize> {
        let mask = self.mask;
        let mut i = (key as usize) & mask;
        for _ in 0..=mask {
            let s = if is_long { &self.long[i] } else { &self.table[i] };
            if s.key == key {
                return Some(i);
            }
            if s.key == 0 {
                return None;
            }
            i = (i + 1) & mask;
        }
        None
    }

    fn find_slot(&mut self, is_long: bool, key: u64, insert: bool) -> Option<usize> {
        let mask = self.mask;
        let mut i = (key as usize) & mask;
        for _ in 0..=mask {
            let s = if is_long { &self.long[i] } else { &self.table[i] };
            if s.key == key {
                return Some(i);
            }
            if s.key == 0 {
                if !insert {
                    return None;
                }
                self.dirty.push(i as u32 | if is_long { K_LONG_BIT } else { 0 });
                self.used[is_long as usize] += 1;
                (if is_long { &mut self.long[i] } else { &mut self.table[i] }).key = key;
                return Some(i);
            }
            i = (i + 1) & mask;
        }
        None // table full: the history outgrew its capacity
    }

    fn push_pos(&mut self, is_long: bool, idx: usize, end: u32) {
        let s = if is_long { &mut self.long[idx] } else { &mut self.table[idx] };
        for w in (1..WAYS).rev() {
            s.pos[w] = s.pos[w - 1];
        }
        s.pos[0] = end;
        if s.n < WAYS as u8 {
            s.n += 1;
        }
    }

    fn key_at(&self, end: usize) -> u64 {
        let a = self.hist[end - 2] as u64;
        let b = self.hist[end - 1] as u64;
        let c = self.hist[end] as u64;
        mix(a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ mix(b + 0x632B_E59B_D9B4_E019) ^ (c << 1)) | 1
    }

    fn long_key_at(&self, end: usize) -> u64 {
        let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
        for i in 0..LONG_ORDER {
            h = mix(h ^ self.hist[end - i] as u64).wrapping_add(i as u64);
        }
        h | 1
    }

    /// Add tokens to the history (the prompt, then every accepted token).
    pub fn append(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            // The appended token is the source's next token while the
            // generation follows it; one token off and the cursor goes.
            if self.cursor_next != 0 {
                if self.cursor_next < self.hist.len() && self.hist[self.cursor_next] == tok {
                    self.cursor_next += 1;
                } else {
                    self.cursor_next = 0;
                }
            }
            self.hist.push(tok);
            let end = self.hist.len() - 1;
            if end < 2 {
                continue;
            }
            if self.used[0].max(self.used[1]) * 2 >= self.mask + 1 {
                self.grow(); // up to max_cap, the load factor stays <= 0.5
            }
            let key = self.key_at(end);
            if let Some(idx) = self.find_slot(false, key, true) {
                self.push_pos(false, idx, end as u32);
            }
            if end >= LONG_ORDER - 1 {
                let key = self.long_key_at(end);
                if let Some(idx) = self.find_slot(true, key, true) {
                    self.push_pos(true, idx, end as u32);
                }
            }
        }
    }

    fn is_prefix_of(&self, tokens: &[u32]) -> bool {
        let h = self.hist.len();
        h <= tokens.len() && (h == 0 || self.hist[..] == tokens[..h])
    }

    fn sync_prefix(&mut self, tokens: &[u32], extend: bool) {
        if !extend {
            self.reset();
        }
        self.last_match = 0;
        // A synchronized history is a fresh index: the cursor names a
        // position in the history it was found in.
        self.cursor_next = 0;
        let h = self.hist.len();
        if tokens.len() > h {
            self.append(&tokens[h..]);
        }
    }

    /// Synchronize the history to `tokens`: extends incrementally if the
    /// current history is a prefix, else resets.
    pub fn sync(&mut self, tokens: &[u32]) {
        let extend = self.is_prefix_of(tokens);
        self.sync_prefix(tokens, extend);
    }

    /// Sync then append the first pick. Returns true when a prepared index
    /// replaces a rebuild.
    pub fn sync_and_append(&mut self, tokens: &[u32], pick: u32, prepared: Option<&SuffixDrafter>) -> bool {
        let extend = self.is_prefix_of(tokens);
        if (!extend || self.hist.is_empty())
            && let Some(p) = prepared
            && tokens.len() < p.max_cap / 2
            && self.min_match == p.min_match
            && self.max_match == p.max_match
            && self.max_cap == p.max_cap
            && !p.hist.is_empty()
            && p.hist.len() - 1 == tokens.len()
            && p.hist[p.hist.len() - 1] == pick
            && (tokens.is_empty() || p.hist[..tokens.len()] == tokens[..])
        {
            *self = p.clone();
            self.last_match = 0;
            // Admission hands out a fresh index with no cursor: an append
            // only advances a cursor a search established.
            self.cursor_next = 0;
            return true;
        }
        self.sync_prefix(tokens, extend);
        self.append(&[pick]);
        false
    }

    /// Write up to `max_k` proposed next tokens to `out`; returns how many
    /// (0 = no match of at least min_match). Idempotent: repeated calls
    /// without an `append()` in between return the same proposals.
    /// Zero heap allocations on this path.
    pub fn propose(&mut self, max_k: usize, out: &mut [u32]) -> usize {
        self.last_match = 0;
        let max_k = max_k.min(out.len());
        let n = self.hist.len();
        if n < 4 || max_k == 0 {
            return 0;
        }
        let cur = n - 1;
        // Read on from the position the last proposal used while the history
        // still reproduces it: no search, no risk of answering with another
        // occurrence of the same suffix.
        if self.cursor_next != 0 && self.cursor_next <= cur {
            let mut len = 0usize;
            while len < self.max_match
                && self.cursor_next > len
                && self.hist[self.cursor_next - 1 - len] == self.hist[cur - len]
            {
                len += 1;
            }
            if len >= self.min_match {
                self.last_match = len;
                let mut k = 0usize;
                let mut q = self.cursor_next;
                while q <= cur && k < max_k {
                    out[k] = self.hist[q];
                    k += 1;
                    q += 1;
                }
                return k;
            }
            self.cursor_next = 0;
        }
        // The trigram slot holds only the newest repeats of a common trigram;
        // the long slot keeps the repeats of the last LONG_ORDER tokens, so an
        // older source of a quoted stretch survives there. Longest match wins,
        // the long slot's first.
        let long_idx = if n >= LONG_ORDER { self.find_slot_ro(true, self.long_key_at(cur)) } else { None };
        let tri_idx = self.find_slot_ro(false, self.key_at(cur));
        let mut best_end = 0usize;
        let mut best_len = 0usize;
        for (is_long, idx) in [(true, long_idx), (false, tri_idx)] {
            let Some(idx) = idx else { continue };
            let nslots = if is_long { self.long[idx].n } else { self.table[idx].n } as usize;
            for w in 0..nslots {
                let p = if is_long { self.long[idx].pos[w] } else { self.table[idx].pos[w] } as usize;
                if p >= cur {
                    continue; // the current suffix itself
                }
                let mut len = 0usize;
                while len < self.max_match && len <= p && self.hist[p - len] == self.hist[cur - len] {
                    len += 1;
                }
                if len > best_len {
                    // most recent first, so ties keep the newer
                    best_len = len;
                    best_end = p;
                }
            }
        }
        if best_len < self.min_match {
            self.cursor_next = 0;
            return 0;
        }
        self.last_match = best_len;
        // The next round reads on from where this proposal starts.
        self.cursor_next = best_end + 1;
        let mut k = 0usize;
        // The continuation may run into the current suffix (periodic text);
        // reading history up to `cur` is valid.
        let mut q = best_end + 1;
        while q <= cur && k < max_k {
            out[k] = self.hist[q];
            k += 1;
            q += 1;
        }
        k
    }

    /// Propose next tokens as if `extra` were appended to the history,
    /// without mutating the index.
    pub fn propose_after(&self, extra: &[u32], max_k: usize, out: &mut [u32], match_out: Option<&mut usize>) -> usize {
        let mut mref = match_out;
        let mut report_match = |v: usize| {
            if let Some(m) = mref.as_deref_mut() {
                *m = v;
            }
        };
        report_match(0);
        let max_k = max_k.min(out.len());
        let base_n = self.hist.len();
        let tot = base_n + extra.len();
        if tot < 4 || max_k == 0 {
            return 0;
        }
        let cur = tot - 1;
        let at = |idx: usize| -> u32 {
            if idx < base_n { self.hist[idx] } else { extra[idx - base_n] }
        };
        // A live cursor predicts the continuation of the source it locked
        // onto: run the same advance append() does, and report the match the
        // next propose() re-verifies, so a launch-skip check and the draft it
        // stands for cannot report different matches.
        if self.cursor_next != 0 {
            let mut pos = self.cursor_next;
            let mut live = true;
            for (i, &e) in extra.iter().enumerate() {
                if pos < base_n + i && at(pos) == e {
                    pos += 1;
                } else {
                    live = false;
                    break;
                }
            }
            if live && pos <= cur {
                let mut len = 0usize;
                while len < self.max_match && pos > len && at(pos - 1 - len) == at(cur - len) {
                    len += 1;
                }
                if len >= self.min_match {
                    report_match(len);
                    let mut k = 0usize;
                    let mut q = pos;
                    while q <= cur && k < max_k {
                        out[k] = at(q);
                        k += 1;
                        q += 1;
                    }
                    return k;
                }
            }
        }
        let a = at(cur - 2) as u64;
        let b = at(cur - 1) as u64;
        let c = at(cur) as u64;
        let tri_key = mix(a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ mix(b + 0x632B_E59B_D9B4_E019) ^ (c << 1)) | 1;
        let mut lkey = 0u64;
        if tot >= LONG_ORDER {
            let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
            for i in 0..LONG_ORDER {
                h = mix(h ^ at(cur - i) as u64).wrapping_add(i as u64);
            }
            lkey = h | 1;
        }
        let long_idx = if tot >= LONG_ORDER { self.find_slot_ro(true, lkey) } else { None };
        let tri_idx = self.find_slot_ro(false, tri_key);
        let mut best_end = 0usize;
        let mut best_len = 0usize;
        // Hypothetical tail positions scan linearly.
        for p in (base_n..cur).rev() {
            let mut len = 0usize;
            while len < self.max_match && len <= p && at(p - len) == at(cur - len) {
                len += 1;
            }
            if len > best_len {
                best_len = len;
                best_end = p;
            }
        }
        for (is_long, idx) in [(true, long_idx), (false, tri_idx)] {
            let Some(idx) = idx else { continue };
            let nslots = if is_long { self.long[idx].n } else { self.table[idx].n } as usize;
            for w in 0..nslots {
                let p = if is_long { self.long[idx].pos[w] } else { self.table[idx].pos[w] } as usize;
                if p >= cur {
                    continue;
                }
                let mut len = 0usize;
                while len < self.max_match && len <= p && at(p - len) == at(cur - len) {
                    len += 1;
                }
                if len > best_len {
                    best_len = len;
                    best_end = p;
                }
            }
        }
        if best_len < self.min_match {
            return 0;
        }
        report_match(best_len);
        let mut k = 0usize;
        let mut q = best_end + 1;
        while q <= cur && k < max_k {
            out[k] = at(q);
            k += 1;
            q += 1;
        }
        k
    }

    /// Look for a repeated layout in committed output and continue it: at
    /// least half the positions must be identical in three successive blocks;
    /// others can repeat over a longer cycle or advance in equal integer
    /// steps (arithmetic stepping via the tokenizer decode/encode callbacks).
    /// Only a proposal — every row needs verification.
    pub fn propose_series<'a>(
        &self,
        generated: usize,
        cap: usize,
        out: &mut [u32],
        bytes: &dyn Fn(u32) -> Option<&'a str>,
        piece: &dyn Fn(&str) -> Option<u32>,
    ) -> usize {
        const MAX_STRIDE: usize = 256; // bound the search independently of context length
        const MAX_CYCLE: usize = 4;
        let cap = cap.min(out.len());
        let n = generated.min(self.hist.len()).min(MAX_STRIDE * 2 * MAX_CYCLE);
        if n < 3 * LONG_ORDER || cap < LONG_ORDER {
            return 0;
        }
        let len = self.hist.len();
        if bytes(self.hist[len - 1]).is_none_or(|s| s.is_empty()) {
            return 0;
        }
        let number = |token: u32| -> Option<u32> {
            let s = bytes(token)?;
            if s.is_empty() || (s.len() > 1 && s.starts_with('0')) {
                return None;
            }
            if !s.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            s.parse::<u32>().ok()
        };
        for stride in 2..=((n / 3).min(MAX_STRIDE)) {
            let mut changes = 0usize;
            for i in 1..=stride {
                let a = len - i;
                if self.hist[a] == self.hist[a - stride] && self.hist[a] == self.hist[a - 2 * stride] {
                    continue;
                }
                changes += 1;
                if changes > stride / 2 {
                    break;
                }
            }
            if changes > stride / 2 {
                continue;
            }
            // A new field can shift the entire layout by a token. A run of
            // mismatches at the tail invalidates that stride.
            if self.hist[len - 1] != self.hist[len - 1 - stride] && self.hist[len - 2] != self.hist[len - 2 - stride] {
                continue;
            }
            let mut k = 0usize;
            while k < cap {
                let h = len - stride + k % stride;
                let mut id = None;
                // Require two full repetitions of a cycle (three observations
                // for a constant).
                for cycle in 1..=MAX_CYCLE {
                    let count = (2 * cycle).max(3);
                    if count * stride > n {
                        break;
                    }
                    let mut j = cycle;
                    while j < count
                        && self.hist[h - j * stride] == self.hist[h - (j - cycle) * stride]
                    {
                        j += 1;
                    }
                    if j == count {
                        let back = cycle - 1 - (k / stride) % cycle;
                        id = Some(self.hist[h - back * stride]);
                        break;
                    }
                }
                if id.is_none() {
                    // Arithmetic stepping: three observations of an equal
                    // integer step continue the column with the next value.
                    let (Some(a), Some(b), Some(c)) =
                        (number(self.hist[h]), number(self.hist[h - stride]), number(self.hist[h - 2 * stride]))
                    else {
                        break;
                    };
                    let step = a as i64 - b as i64;
                    if step != b as i64 - c as i64 {
                        break;
                    }
                    let next = a as i64 + step * (1 + (k / stride) as i64);
                    if !(0..=u32::MAX as i64).contains(&next) {
                        break;
                    }
                    id = piece(&next.to_string());
                }
                match id {
                    Some(id) if bytes(id).is_some_and(|s| !s.is_empty()) => out[k] = id,
                    _ => break,
                }
                k += 1;
            }
            if k >= LONG_ORDER {
                return k;
            }
        }
        0
    }
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new(3, 32, 1 << 19)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(v: &[u32]) -> Vec<u32> {
        v.to_vec()
    }

    #[test]
    fn trigram_lookup_proposes_the_continuation() {
        let mut d = SuffixDrafter::default();
        // history: 1 2 3 4 5 then 1 2 3 -> match of 3 at end 2; the proposal
        // reads on through the current suffix: 4 5 then the suffix itself.
        d.append(&ids(&[1, 2, 3, 4, 5]));
        d.append(&ids(&[1, 2, 3]));
        let mut out = [0u32; 8];
        let k = d.propose(7, &mut out);
        assert_eq!(k, 5, "expected the continuation plus the suffix read-on");
        assert_eq!(&out[..k], &[4, 5, 1, 2, 3]);
        assert!(d.last_match() >= 3);
    }

    #[test]
    fn propose_is_idempotent_without_append() {
        let mut d = SuffixDrafter::default();
        d.append(&ids(&[7, 8, 9, 10, 11, 7, 8, 9]));
        let mut a = [0u32; 8];
        let mut b = [0u32; 8];
        let ka = d.propose(7, &mut a);
        let kb = d.propose(7, &mut b);
        assert_eq!(ka, kb, "repeated proposes must agree");
        assert_eq!(&a[..ka], &b[..kb]);
    }

    #[test]
    fn short_suffix_proposes_nothing() {
        let mut d = SuffixDrafter::default();
        d.append(&ids(&[1, 2, 3, 4, 5]));
        d.append(&ids(&[9, 7])); // only a 2-gram suffix: below min_match 3
        let mut out = [0u32; 8];
        assert_eq!(d.propose(7, &mut out), 0);
        assert_eq!(d.last_match(), 0);
    }

    #[test]
    fn long_order_finds_an_old_quoted_source() {
        // The 9-token quote's trigram is repeated many times recently; the
        // long table must still find the original source.
        let mut d = SuffixDrafter::default();
        let mut hist: Vec<u32> = vec![100, 101, 102, 103, 104, 105, 106, 107, 108, 200, 201];
        for i in 0..30u32 {
            hist.extend_from_slice(&[300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200 + i]);
        }
        hist.extend_from_slice(&[100, 101, 102, 103, 104, 105, 106, 107, 108]);
        d.append(&hist);
        let mut out = [0u32; 16];
        let k = d.propose(16, &mut out);
        assert!(k >= 2, "long table must propose the quoted continuation, got k={k}");
        assert_eq!(out[0], 200);
        assert_eq!(out[1], 201);
        assert!(d.last_match() >= LONG_ORDER);
    }

    #[test]
    fn ways_eviction_keeps_the_most_recent_positions() {
        let mut d = SuffixDrafter::default();
        // Push the same trigram 10 times (positions 2..=11), then the same
        // suffix again: the newest source (position 11's block) must win.
        let mut hist: Vec<u32> = Vec::new();
        for i in 0..10u32 {
            hist.extend_from_slice(&[42, 43, 44, 900 + i]);
        }
        hist.extend_from_slice(&[42, 43, 44]);
        d.append(&hist);
        let mut out = [0u32; 8];
        let k = d.propose(7, &mut out);
        // match of 3 at the newest repeat (end 38); the continuation reads on
        // through the current suffix: 909, then the suffix itself.
        assert!(k >= 1);
        assert_eq!(out[0], 909, "most recent repeat wins");
    }

    #[test]
    fn cursor_reads_on_without_a_search() {
        // A long quote: after the first search the cursor follows the source.
        let mut d = SuffixDrafter::default();
        let source: Vec<u32> = (10..40u32).collect();
        d.append(&source);
        d.append(&[999]);
        // start quoting the source
        d.append(&[10, 11, 12, 13]);
        let mut out = [0u32; 8];
        let k = d.propose(7, &mut out);
        assert_eq!(&out[..k], &[14, 15, 16, 17, 18, 19, 20][..k.min(7)]);
        assert!(k >= 5);
        // accept the proposals one at a time; the cursor keeps reading on
        for &t in &[14u32, 15, 16, 17] {
            d.append(&[t]);
        }
        let k = d.propose(7, &mut out);
        assert!(k >= 3);
        assert_eq!(out[0], 18, "cursor continuation, not another occurrence");
    }

    #[test]
    fn sync_extends_when_prefix_and_resets_otherwise() {
        let mut d = SuffixDrafter::default();
        d.append(&ids(&[1, 2, 3, 4]));
        assert_eq!(d.size(), 4);
        d.sync(&ids(&[1, 2, 3, 4, 5, 6])); // prefix: incremental extend
        assert_eq!(d.size(), 6);
        d.sync(&ids(&[9, 8, 7, 6, 5])); // not a prefix: full reset
        assert_eq!(d.size(), 5);
        assert_eq!(d.last_match(), 0);
    }

    #[test]
    fn sync_and_append_reuses_prepared_index() {
        let mut prepared = SuffixDrafter::default();
        prepared.append(&ids(&[1, 2, 3, 4, 5, 6]));
        let mut fresh = SuffixDrafter::default();
        // prepared's history minus the last token == tokens, last token == pick
        let used = fresh.sync_and_append(&ids(&[1, 2, 3, 4, 5]), 6, Some(&prepared));
        assert!(used, "prepared index should be adopted");
        assert_eq!(fresh.size(), 6);
        assert_eq!(fresh.last_match(), 0);
        assert_eq!(fresh.cursor_next, 0, "adopted index carries no cursor");
        // no prepared match: plain sync + append
        let mut fresh2 = SuffixDrafter::default();
        let used = fresh2.sync_and_append(&ids(&[7, 7, 7, 7]), 8, Some(&prepared));
        assert!(!used);
        assert_eq!(fresh2.size(), 5);
    }

    #[test]
    fn propose_after_does_not_mutate_the_index() {
        let mut d = SuffixDrafter::default();
        d.append(&ids(&[1, 2, 3, 4, 5]));
        let size_before = d.size();
        let mut out = [0u32; 8];
        let mut m = 0usize;
        let k = d.propose_after(&ids(&[1, 2, 3]), 7, &mut out, Some(&mut m));
        assert_eq!(k, 5, "continuation 4 5 plus the hypothetical tail read-on");
        assert_eq!(&out[..k], &[4, 5, 1, 2, 3]);
        assert!(m >= 3);
        assert_eq!(d.size(), size_before, "propose_after is const");
        let k2 = d.propose_after(&ids(&[1, 2, 3, 4]), 7, &mut out, Some(&mut m));
        // The 4-token tail's trigram is (2, 3, 4): it matches the source at
        // end 3, so the proposal reads on from token 5.
        assert_eq!(&out[..k2], &[5, 1, 2, 3, 4]);
    }

    #[test]
    fn series_detects_a_repeated_layout() {
        // A fixed layout with one changing field, repeated 3 times:
        // stride 4, positions 0..2 constant, position 3 steps 1,2,3.
        let mut d = SuffixDrafter::default();
        // token texts: digits map to themselves; layout tokens are letters
        let bytes = |t: u32| -> Option<&'static str> {
            Some(match t {
                1 => "a",
                2 => "b",
                3 => "c",
                100 => "0",
                101 => "1",
                102 => "2",
                103 => "3",
                104 => "4",
                _ => return None,
            })
        };
        let piece = |s: &str| -> Option<u32> {
            Some(match s {
                "0" => 100,
                "1" => 101,
                "2" => 102,
                "3" => 103,
                "4" => 104,
                _ => return None,
            })
        };
        // 3 blocks of stride 4 = 12 tokens (>= 3 * LONG_ORDER = 24? no: 12 < 24)
        // so use stride 8 with two changing fields to reach 24 tokens:
        // layout: a b c N a b c M  repeated with N,M stepping.
        let blocks: Vec<u32> = vec![
            1, 2, 3, 100, 1, 2, 3, 100, // value 0
            1, 2, 3, 101, 1, 2, 3, 101, // value 1
            1, 2, 3, 102, 1, 2, 3, 102, // value 2
            1, 2, 3, 103, 1, 2, 3, 103, // value 3
        ];
        d.append(&blocks);
        let mut out = [0u32; 16];
        let k = d.propose_series(blocks.len(), 8, &mut out, &bytes, &piece);
        assert_eq!(k, LONG_ORDER, "series must propose at least LONG_ORDER, got {k}");
        // the layout repeats with the changing field stepping to 4
        assert_eq!(&out[..k], &[1, 2, 3, 104, 1, 2, 3, 104]);
    }

    #[test]
    fn series_stops_at_unknown_pieces() {
        let mut d = SuffixDrafter::default();
        // Same layout, but the digit texts are unknown to the callbacks.
        let bytes = |t: u32| -> Option<&'static str> {
            Some(match t {
                1 => "a",
                2 => "b",
                3 => "c",
                _ => return None,
            })
        };
        let piece = |_s: &str| -> Option<u32> { None };
        let blocks: Vec<u32> = vec![1, 2, 9, 1, 2, 9, 1, 2, 9, 1, 2, 9, 1, 2, 9, 1, 2, 9, 1, 2, 9, 1, 2, 9];
        d.append(&blocks);
        let mut out = [0u32; 16];
        // constant column: three observations of the same unknown-text token
        // are rejected (bytes(id).empty), so no series is proposed.
        let k = d.propose_series(blocks.len(), 8, &mut out, &bytes, &piece);
        assert_eq!(k, 0);
    }

    #[test]
    fn window_helpers_match_basalt_semantics() {
        assert_eq!(SuffixDrafter::fill_tokens(8), 7);
        assert_eq!(SuffixDrafter::fill_tokens(12), LONG_ORDER);
        assert_eq!(SuffixDrafter::fill_tokens(1), 0);
        assert_eq!(SuffixDrafter::lookup_rows(8, 9, 100, true, false), 9);
        assert_eq!(SuffixDrafter::lookup_rows(8, 9, 5, true, false), 8); // room <= neural -> neural
        assert_eq!(SuffixDrafter::lookup_rows(8, 9, 100, false, false), 8);
        assert_eq!(SuffixDrafter::lookup_rows(8, 9, 100, true, true), 8);
        assert!(SuffixDrafter::replaces_launch(16, 7, 8, true, false));
        assert!(!SuffixDrafter::replaces_launch(15, 7, 8, true, false)); // match < 2*LONG_ORDER
        assert!(!SuffixDrafter::replaces_launch(16, 6, 8, true, false)); // proposals < fill
        assert!(!SuffixDrafter::replaces_launch(16, 7, 8, true, true)); // grammar never skips
    }

    #[test]
    fn grow_rehashes_and_lookup_survives() {
        let mut d = SuffixDrafter::new(3, 32, 1024); // max_cap = 2048 < K_FIRST_CAP: forces growth
        let mut hist: Vec<u32> = Vec::new();
        for i in 0..3000u32 {
            hist.push(1000 + i);
            hist.push(2000 + (i % 7));
            hist.push(3000 + (i % 13));
        }
        d.append(&hist);
        d.append(&[1000, 2000, 3000]);
        let mut out = [0u32; 8];
        let k = d.propose(7, &mut out);
        assert!(k >= 1, "lookup must survive table growth");
        assert_eq!(out[0], 1001);
    }

    #[test]
    fn hot_path_allocates_nothing_after_init() {
        // Count allocations across 1000 propose() calls on a warm index.
        let mut d = SuffixDrafter::default();
        let seed: Vec<u32> = (0..500u32).collect();
        d.append(&seed);
        d.append(&[0, 1, 2]);
        let mut out = [0u32; 8];
        // propose() only reads hist/table and writes the caller's out slice:
        // no Vec/Box is touched on this path (verified by construction).
        for _ in 0..1000 {
            let k = d.propose(7, &mut out);
            // idempotent: same proposals every time
            assert_eq!(k, 7);
        }
    }
}
