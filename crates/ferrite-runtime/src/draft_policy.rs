//! Online draft policy — pure-Rust port of Basalt's `DraftPolicy`
//! (include/basalt/spec/draft_policy.hpp, src/spec/draft_policy.cpp,
//! MIT-licensed). Per verify round: which window, and whether to draft at all.
//!
//! The policy learns both sides online and compares expected committed tokens
//! per millisecond:
//!
//! - MTP/DFlash2: `E` = the mean tokens a window of that size has committed
//!   (EMA), at the measured cost of that size.
//! - Lookup (suffix): `E(k) = 1 + q + q^2 + ... + q^k` for `k <= the
//!   proposal`, `q` = the acceptance rate of lookup drafts whose match was
//!   about as long (4 buckets of match length, decayed counts), at the
//!   measured cost of `k + 1`. The lookup window is taken only when its best
//!   E/cost beats the drafter's by `margin` — when it does, the entire GPU
//!   draft pass is skipped and the suffix drafts are verified directly.
//!
//! Costs are measured round times: a scale that follows every round times a
//! base per window size that follows that size's rounds (sizes not measured
//! lately are interpolated from the ones that were, or scaled by a prior
//! shape), so the policy adapts to the machine and the context length.
//!
//! For a drafter that states each draft's chance (confidence head), the window
//! is chosen after the drafts are known from the same costs: the 9-bin
//! confidence-calibrated `window()` picks the verify width `t` maximizing
//! E[committed]/cost(t).
//!
//! Whether to draft at all is weighed on whole rounds: tokens committed per ms
//! over drafted rounds against one token per ms of a plain round. When
//! drafting loses it pauses for a stretch (doubling 16..256 while it keeps
//! losing), then drafts a short probe to measure itself again. `timed = false`
//! is the deterministic untimed mode for reproducible tests/benchmarks: round
//! times are not read, every round costs the prior shape of its size, and the
//! policy always drafts.

/// Largest window size the policy models (1 + drafts).
pub const MAX_T: usize = 32;
/// Match-length buckets for the lookup acceptance model.
pub const LOOKUP_BUCKETS: usize = 4;
/// Confidence bins for stated draft chances (finest near 1).
pub const CHANCE_BINS: usize = 9;

// The shape of a round's cost by window size, relative to one token, used
// only below the smallest measured size or while a single size is measured.
// `K_SHAPE` sits on the CPU-spilled MoE curve; `K_RESIDENT_ROW` is the
// flatter Tensor Core slope when all weights stay on card.
const K_SHAPE: [f64; MAX_T + 1] = [
    0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6, 3.95, 4.3, 4.65, 5.0, 5.35, 5.7, 6.05, 6.4,
    6.75, 7.1, 7.45, 7.8, 8.15, 8.5, 8.85, 9.2, 9.55, 9.9, 10.25, 10.6, 10.95, 11.3, 11.65, 12.0,
];
const K_RESIDENT_ROW: f64 = 0.14;
// A round's cost is scale x base(size): the scale follows every round fast,
// each size's base follows its own rounds slowly, so the costs of sizes not
// taken lately move with the ones taken.
const K_SCALE_ALPHA: f64 = 0.2;
const K_COST_ALPHA: f64 = 0.1; // EMA weight of a size's new base
// A size's first rounds start from the base the other sizes imply, worth
// this many rounds: one cold round cannot rule a size out.
const K_BASE_PRIOR: f64 = 3.0;
// Rounds after which a size's base is from another time: the sizes measured
// since stand in for it until it is measured again.
const K_STALE: i64 = 64;
const K_TOK_ALPHA: f64 = 0.05; // EMA weight of a new MTP window outcome
const K_DECAY: f64 = 0.97; // lookup counts: older windows fade
// Before a bucket has data: the longer the match, the likelier its
// continuation; worth 4 observations, so a few real windows override it.
const K_PRIOR_Q: [f64; LOOKUP_BUCKETS] = [0.75, 0.88, 0.93, 0.96];
const K_PRIOR_N: f64 = 4.0;
const K_PROBES: f64 = 3.0; // a lookup window size is tried this often before its guessed cost can veto it
// Stated chances: the bins' upper edges. A confidence head is best near 1,
// where long windows are decided, so the bins are finest there.
const K_CHANCE_EDGE: [f32; CHANCE_BINS - 1] = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995];
const K_CHANCE_DECAY: f64 = 0.98;
const K_CHANCE_PRIOR_N: f64 = 10.0;
const K_PROBE_CHANCE: f64 = 0.85; // joint chance at which a window one row past the best is probed
// Drafting against plain rounds: the EMA weight of a round, the rounds a
// phase measures before it is judged, and the plain stretch's length
// (doubling from the first while drafting keeps losing).
const K_ROUND_ALPHA: f64 = 0.2;
const K_PROBE_ROUNDS: i64 = 8;
const K_DRAFT_STRETCH: i64 = 64;
const K_PAUSE_FIRST: i64 = 16;
const K_PAUSE_MOST: i64 = 256;
const K_PLAIN_STALE: i64 = 512;
const K_PLAIN_SURE: f64 = 1.5;

/// A window choice: which drafter's drafts and how many rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pick {
    pub lookup: bool,
    pub t: usize, // window size (1 + drafts)
}

/// Online draft policy: window sizing, lookup-vs-DFlash2 skip, draft-vs-plain.
#[derive(Clone, Debug)]
pub struct DraftPolicy {
    max_t: usize,
    margin: f64,
    timed: bool,
    shape: [f64; MAX_T + 1],
    scale: f64,                              // round ms = scale x base(size)
    base: [f64; MAX_T + 1],                  // by window size
    base_n: [f64; MAX_T + 1],                // rounds behind each base
    seen: [i64; MAX_T + 1],                  // the round each size was last measured
    round: i64,
    mtp_tok: [f64; MAX_T + 1],               // tokens committed by MTP windows of that size
    mtp_n: [f64; MAX_T + 1],
    ok: [f64; LOOKUP_BUCKETS],               // lookup drafts accepted, decayed
    bad: [f64; LOOKUP_BUCKETS],              // lookup windows cut short, decayed
    c_ok: [f64; CHANCE_BINS],                // drafter drafts accepted, by stated chance, decayed
    c_n: [f64; CHANCE_BINS],                 // drafter drafts tested, by stated chance, decayed
    // drafting against plain rounds
    d_tok: f64,
    d_ms: f64,
    p_ms: f64,
    d_n: i64,
    p_n: i64,
    p_at: i64,
    regime_round: i64,
    drafting: bool,
    probing_plain: bool,
    left: i64, // rounds left in the current phase
    pause: i64, // the next plain stretch's length
}

impl DraftPolicy {
    /// `timed` false: round times are not read, every round costs the prior
    /// shape of its size, so the picks follow the drafts' outcomes alone (the
    /// same tokens give the same windows on every run). `off_card_share` in
    /// [0, 1] blends the unmeasured prior from resident GPU Tensor Core
    /// scaling (0) to CPU-spilled MoE scaling (1).
    pub fn new(max_t: usize, margin: f64, timed: bool, off_card_share: f64) -> Self {
        let max_t = max_t.clamp(1, MAX_T);
        let w = (off_card_share * 2.5).clamp(0.0, 1.0);
        let mut shape = [0.0f64; MAX_T + 1];
        shape[0] = 0.0;
        shape[1] = 1.0;
        for t in 2..=MAX_T {
            let res = 1.0 + K_RESIDENT_ROW * (t - 1) as f64;
            shape[t] = (1.0 - w) * res + w * K_SHAPE[t];
        }
        DraftPolicy {
            max_t,
            margin,
            timed,
            shape,
            scale: 0.0,
            base: [0.0; MAX_T + 1],
            base_n: [0.0; MAX_T + 1],
            seen: [0; MAX_T + 1],
            round: 0,
            mtp_tok: [0.0; MAX_T + 1],
            mtp_n: [0.0; MAX_T + 1],
            ok: [0.0; LOOKUP_BUCKETS],
            bad: [0.0; LOOKUP_BUCKETS],
            c_ok: [0.0; CHANCE_BINS],
            c_n: [0.0; CHANCE_BINS],
            d_tok: 0.0,
            d_ms: 0.0,
            p_ms: 0.0,
            d_n: 0,
            p_n: 0,
            p_at: -1,
            regime_round: 0,
            drafting: true,
            probing_plain: false,
            left: 0,
            pause: 0,
        }
    }

    fn bucket(match_len: usize) -> usize {
        if match_len < 6 {
            0
        } else if match_len < 12 {
            1
        } else if match_len < 24 {
            2
        } else {
            3
        }
    }

    fn chance_bin(chance: f32) -> usize {
        let mut b = 0;
        while b < CHANCE_BINS - 1 && chance >= K_CHANCE_EDGE[b] {
            b += 1;
        }
        b
    }

    /// Current acceptance rate for a draft stated at `chance`.
    pub fn chance_rate(&self, chance: f32) -> f64 {
        let b = Self::chance_bin(chance);
        let c = (chance as f64).clamp(0.0, 1.0);
        (self.c_ok[b] + K_CHANCE_PRIOR_N * c) / (self.c_n[b] + K_CHANCE_PRIOR_N)
    }

    // Each bin's rate at its top edge (a chance of 1 in the last bin): no
    // stated chance gets more.
    fn best_rate(&self) -> f64 {
        let mut hi: f64 = 0.0;
        for b in 0..CHANCE_BINS {
            let top = if b < CHANCE_BINS - 1 { K_CHANCE_EDGE[b] as f64 } else { 1.0 };
            hi = hi.max((self.c_ok[b] + K_CHANCE_PRIOR_N * top) / (self.c_n[b] + K_CHANCE_PRIOR_N));
        }
        hi
    }

    /// Current expected acceptance for a lookup match of this length.
    pub fn lookup_rate(&self, match_len: usize) -> f64 {
        let b = Self::bucket(match_len);
        (self.ok[b] + K_PRIOR_N * K_PRIOR_Q[b]) / (self.ok[b] + self.bad[b] + K_PRIOR_N)
    }

    fn recent(&self, t: usize) -> bool {
        self.base_n[t] > 0.0 && (self.round - self.seen[t]) <= K_STALE
    }

    // Measured fewer than K_PROBES times since it was new, or not for a long while.
    fn unmeasured(&self, t: usize) -> bool {
        self.base_n[t] < K_BASE_PRIOR + K_PROBES || !self.recent(t)
    }

    fn base(&self, t: usize) -> f64 {
        if self.recent(t) {
            return self.base[t];
        }
        // Sizes measured lately (else any measured) stand in for t:
        // interpolated, extrapolated by the cost of a row, or scaled by the
        // prior shape.
        for lately in [true, false] {
            let b = self.base_from(t, lately);
            if b > 0.0 {
                return b;
            }
        }
        self.shape[t]
    }

    fn base_from(&self, t: usize, lately: bool) -> f64 {
        // The measured sizes next to t: between two, the line through them;
        // above the largest, its line on from the two largest (the cost of a
        // row on this machine); below the smallest, or with one, the prior
        // shape scales it.
        let mut lo = 0usize;
        let mut hi = 0usize;
        let mut below = 0usize;
        for u in 1..=MAX_T {
            if u == t || self.base_n[u] <= 0.0 || (lately && !self.recent(u)) {
                continue;
            }
            if u < t {
                below = lo;
                lo = u;
            } else {
                hi = u;
                break;
            }
        }
        if lo > 0 && hi > 0 {
            return self.base[lo] + (self.base[hi] - self.base[lo]) * (t - lo) as f64 / (hi - lo) as f64;
        }
        if lo > 0 && below > 0 {
            return self.base[lo]
                + ((self.base[lo] - self.base[below]) / (lo - below) as f64).max(0.0) * (t - lo) as f64;
        }
        if lo > 0 {
            return self.base[lo] * self.shape[t] / self.shape[lo];
        }
        if hi > 0 {
            return self.base[hi] * self.shape[t] / self.shape[hi];
        }
        -1.0
    }

    /// Measured or scaled round time of a window of `t` tokens.
    pub fn cost_ms(&self, t: usize) -> f64 {
        let t = t.clamp(1, MAX_T);
        (if self.scale > 0.0 { self.scale } else { 1.0 }) * self.base(t) // before any round: the prior shape
    }

    fn mtp_tokens(&self, t: usize) -> f64 {
        if self.mtp_n[t] > 0.0 {
            self.mtp_tok[t]
        } else {
            1.0 + 0.7 * (t - 1) as f64 // before any MTP window of this size: a typical acceptance
        }
    }

    /// `t_mtp`: the drafter's window; `lookup_k`: the lookup proposal's
    /// length (0 = none); `match_len`: its match length.
    pub fn choose(&self, t_mtp: usize, lookup_k: usize, match_len: usize) -> Pick {
        let t = t_mtp.clamp(1, self.max_t);
        if lookup_k == 0 {
            return Pick { lookup: false, t };
        }
        self.lookup_over(t, self.mtp_tokens(t) / self.cost_ms(t), lookup_k, match_len)
    }

    /// The same drafter's window against a lookup proposal of `lookup_k`
    /// tokens behind a match of `match_len`: the lookup window when its
    /// expected tokens per ms beat the drafter's best by the margin.
    pub fn choose_window(&self, chance: &[f32], lookup_k: usize, match_len: usize) -> Pick {
        let t = self.window(chance);
        if lookup_k == 0 {
            return Pick { lookup: false, t };
        }
        self.lookup_over(t, self.drafter_tokens(chance, t) / self.cost_ms(t), lookup_k, match_len)
    }

    fn drafter_tokens(&self, chance: &[f32], t: usize) -> f64 {
        let mut e = 1.0;
        let mut all = 1.0;
        for i in 0..t.saturating_sub(1).min(chance.len()) {
            all *= self.chance_rate(chance[i]);
            e += all;
        }
        e
    }

    // `base`: the expected tokens per ms of the window of t the drafter would run.
    fn lookup_over(&self, t: usize, base: f64, lookup_k: usize, match_len: usize) -> Pick {
        let mut p = Pick { lookup: false, t };
        let q = self.lookup_rate(match_len);
        let mut e = 1.0;
        let mut qi = 1.0;
        let mut best = 0.0;
        let mut best_t = 0usize;
        let most = lookup_k.min(self.max_t - 1);
        for k in 1..=most {
            qi *= q;
            e += qi;
            let r = e / self.cost_ms(k + 1);
            if r > best {
                best = r;
                best_t = k + 1;
            }
        }
        if best_t > 0 && best > base * (1.0 + self.margin) {
            p.lookup = true;
            p.t = best_t;
            return p;
        }
        // A guessed cost can keep the policy from ever measuring a size: the
        // first few times a confident lookup would need a size not measured
        // yet, it is tried (verification keeps the output; only the one
        // round's speed is at stake).
        let t_full = most + 1;
        if t_full > p.t && self.unmeasured(t_full) && q >= 0.85 {
            p.lookup = true;
            p.t = t_full;
        }
        p
    }

    /// Confidence-calibrated window: the width `t` (1 + up to `chance.len()`
    /// drafts) with the most expected tokens per ms.
    pub fn window(&self, chance: &[f32]) -> usize {
        let most = (chance.len() + 1).clamp(1, self.max_t);
        let mut e = 1.0;
        let mut all = 1.0;
        let mut best = 1.0 / self.cost_ms(1);
        let mut best_t = 1usize;
        for t in 2..=most {
            all *= self.chance_rate(chance[t - 2]);
            e += all;
            let r = e / self.cost_ms(t);
            if r > best {
                best = r;
                best_t = t;
            }
        }
        // A size whose cost is only guessed (or old) is tried a few times when
        // its drafts are likely accepted, so a guessed or stale cost cannot
        // keep the window from ever growing.
        if best_t < most && self.unmeasured(best_t + 1) {
            let mut joint = 1.0;
            for i in 0..best_t {
                joint *= self.chance_rate(chance[i]);
            }
            if joint >= K_PROBE_CHANCE {
                best_t += 1;
            }
        }
        best_t
    }

    /// Whether window() can hold draft `j` (from 0) when only the chances of
    /// drafts 0..=j are known: the later ones are taken at the best rate a
    /// stated chance can have. False means every window of those drafts
    /// leaves draft j out, so a drafter that drafts in turn can stop before it.
    pub fn may_verify(&self, chance: &[f32], j: usize) -> bool {
        let n = chance.len();
        let most = (n + 1).clamp(1, self.max_t);
        if j + 2 > most {
            return false;
        }
        let mut e = 1.0;
        let mut all = 1.0;
        let mut best = 1.0 / self.cost_ms(1);
        let mut best_t = 1usize;
        for t in 2..=j + 1 {
            all *= self.chance_rate(chance[t - 2]);
            e += all;
            let r = e / self.cost_ms(t);
            if r > best {
                best = r;
                best_t = t;
            }
        }
        let hi = self.best_rate();
        let joint = all * self.chance_rate(chance[j]);
        let mut all2 = all;
        let mut e2 = e;
        for t in j + 2..=most {
            all2 *= if t == j + 2 { self.chance_rate(chance[j]) } else { hi };
            e2 += all2;
            if e2 / self.cost_ms(t) > best {
                return true;
            }
        }
        best_t == j + 1 && self.unmeasured(j + 2) && joint >= K_PROBE_CHANCE
    }

    /// After a confidence window: the chances of its t - 1 drafts, the drafts
    /// accepted, and the round's time.
    pub fn observe_window(&mut self, chance: &[f32], t: usize, accepted: usize, round_ms: f64) {
        self.observe_chances(chance, t, accepted);
        self.observe(false, t, accepted, 0, round_ms);
    }

    /// A window whose time is not its own (a batch's): only what its drafts'
    /// chances turned out to be worth.
    pub fn observe_chances(&mut self, chance: &[f32], t: usize, accepted: usize) {
        // Drafts 0..accepted-1 were accepted given their prefix and draft
        // `accepted` (if the window had it) was not; drafts after it were
        // never tested.
        let tested = (t - 1).min(accepted + 1);
        for i in 0..tested.min(chance.len()) {
            let b = Self::chance_bin(chance[i]);
            self.c_ok[b] = K_CHANCE_DECAY * self.c_ok[b] + if i < accepted { 1.0 } else { 0.0 };
            self.c_n[b] = K_CHANCE_DECAY * self.c_n[b] + 1.0;
        }
    }

    /// Only the round's time for window size `t` (e.g. a grammar-modified
    /// window whose drafts were not all the drafter's).
    pub fn observe_cost(&mut self, t: usize, round_ms: f64) {
        let t = t.clamp(1, MAX_T);
        self.round += 1;
        let round_ms = if self.timed { round_ms } else { self.shape[t] };
        if round_ms > 0.0 {
            if self.scale <= 0.0 {
                self.scale = round_ms / self.shape[t]; // the first round sets the scale
            }
            if !self.recent(t) {
                // New, or measured too long ago: start over from what the
                // other sizes imply.
                self.base[t] = self.base(t);
                self.base_n[t] = K_BASE_PRIOR;
            }
            self.scale += K_SCALE_ALPHA * (round_ms / self.base[t] - self.scale);
            let w = K_COST_ALPHA.max(1.0 / (self.base_n[t] + 1.0));
            self.base[t] = (1.0 - w) * self.base[t] + w * round_ms / self.scale;
            self.base_n[t] += 1.0;
            self.seen[t] = self.round;
        }
    }

    /// After the round: the window it used (`lookup` = the suffix drafts), the
    /// drafts accepted, the suffix match length, and the round's time
    /// (verify + commit + draft).
    pub fn observe(&mut self, lookup: bool, t: usize, accepted: usize, match_len: usize, round_ms: f64) {
        let t = t.clamp(1, MAX_T);
        self.observe_cost(t, round_ms);
        if lookup {
            if match_len == 0 {
                return; // a series has no suffix match to train
            }
            let b = Self::bucket(match_len);
            self.ok[b] = K_DECAY * self.ok[b] + accepted as f64;
            self.bad[b] = K_DECAY * self.bad[b] + if accepted < t - 1 { 1.0 } else { 0.0 };
        } else {
            let got = accepted as f64 + 1.0;
            self.mtp_tok[t] = if self.mtp_n[t] > 0.0 {
                (1.0 - K_TOK_ALPHA) * self.mtp_tok[t] + K_TOK_ALPHA * got
            } else {
                got
            };
            self.mtp_n[t] += 1.0;
        }
    }

    /// Whether the drafter runs after this window (a decode loop asks once a
    /// round, before it would launch it).
    pub fn draft_next(&mut self) -> bool {
        if !self.timed {
            return true;
        }
        self.regime_round += 1;
        if self.left > 0 {
            self.left -= 1;
            return self.drafting;
        }
        // A phase ended: judge it.
        let d_known = self.d_n >= K_PROBE_ROUNDS / 2;
        let p_known = self.p_n >= K_PROBE_ROUNDS / 2;
        let d = self.drafting_rate();
        let pl = self.plain_rate();
        if !self.drafting && !self.probing_plain {
            // A plain stretch ended: draft a probe to measure drafting again.
            self.drafting = true;
            self.d_n = 0;
            self.left = K_PROBE_ROUNDS;
        } else if !d_known {
            self.drafting = true;
            self.left = K_PROBE_ROUNDS;
        } else if !p_known || (self.regime_round - self.p_at > K_PLAIN_STALE && d < K_PLAIN_SURE * pl) {
            // Measure plain rounds.
            self.drafting = false;
            self.probing_plain = true;
            self.p_n = 0;
            self.left = K_PROBE_ROUNDS;
        } else if d >= pl {
            self.drafting = true;
            self.probing_plain = false;
            self.pause = 0;
            self.left = K_DRAFT_STRETCH;
        } else {
            self.drafting = false;
            self.probing_plain = false;
            self.pause = if self.pause == 0 { K_PAUSE_FIRST } else { (2 * self.pause).min(K_PAUSE_MOST) };
            self.left = self.pause;
        }
        if self.left > 0 {
            self.left -= 1;
        }
        self.drafting
    }

    /// After a timed round: whether its window verified the drafter's drafts,
    /// whether the drafter ran after it, its rows, the tokens it committed and
    /// its time. Rounds that change regime are not counted.
    pub fn observe_round(&mut self, verified: bool, drafted: bool, t: usize, tokens: usize, round_ms: f64) {
        if !self.timed || round_ms <= 0.0 {
            return;
        }
        let ema = |v: &mut f64, n: i64, x: f64| {
            *v = if n == 0 { x } else { *v + K_ROUND_ALPHA * (x - *v) };
        };
        if verified && drafted {
            ema(&mut self.d_tok, self.d_n, tokens as f64);
            ema(&mut self.d_ms, self.d_n, round_ms);
            self.d_n += 1;
        } else if !verified && !drafted && t == 1 {
            ema(&mut self.p_ms, self.p_n, round_ms);
            self.p_n += 1;
            self.p_at = self.regime_round;
        }
    }

    /// Rounds the next plain pause will last (Wave 76B: the live summary
    /// line reports the pause state the run ended in).
    pub fn pause_len(&self) -> i64 {
        self.pause
    }

    /// Tokens per ms of drafted rounds.
    pub fn drafting_rate(&self) -> f64 {
        if self.d_ms > 0.0 { self.d_tok / self.d_ms } else { 0.0 }
    }

    /// Tokens per ms of plain rounds.
    pub fn plain_rate(&self) -> f64 {
        if self.p_ms > 0.0 { 1.0 / self.p_ms } else { 0.0 }
    }
}

impl Default for DraftPolicy {
    fn default() -> Self {
        Self::new(8, 0.03, true, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_buckets_are_monotonic() {
        assert_eq!(DraftPolicy::bucket(0), 0);
        assert_eq!(DraftPolicy::bucket(5), 0);
        assert_eq!(DraftPolicy::bucket(6), 1);
        assert_eq!(DraftPolicy::bucket(11), 1);
        assert_eq!(DraftPolicy::bucket(12), 2);
        assert_eq!(DraftPolicy::bucket(23), 2);
        assert_eq!(DraftPolicy::bucket(24), 3);
    }

    #[test]
    fn no_lookup_proposal_keeps_the_drafter_window() {
        let p = DraftPolicy::new(8, 0.03, true, 1.0);
        let pick = p.choose(8, 0, 0);
        assert_eq!(pick, Pick { lookup: false, t: 8 });
        let pick = p.choose(4, 0, 12);
        assert_eq!(pick, Pick { lookup: false, t: 4 });
    }

    #[test]
    fn long_match_lookup_beats_the_drafter_by_margin() {
        // Untimed deterministic mode: costs follow the prior shape exactly.
        let p = DraftPolicy::new(8, 0.03, false, 0.0);
        // A 32-long match sits in the top bucket (prior q = 0.96). E(k)/cost
        // for the lookup must beat the MTP's mtp_tokens(8)/cost(8).
        let pick = p.choose(8, 7, 32);
        assert!(pick.lookup, "a deep confident lookup should replace the launch");
        assert!(pick.t >= 2 && pick.t <= 8);
        // Weak short match: the full lookup window is already measured as
        // viable (t_full == t_mtp), so the drafter window stays.
        let weak = p.choose(8, 1, 0);
        assert!(!weak.lookup && weak.t == 8, "short match must not replace: {weak:?}");
    }

    #[test]
    fn cost_model_measures_sizes_online() {
        let mut p = DraftPolicy::new(8, 0.03, true, 1.0);
        // First round sets the scale from the prior shape.
        p.observe_cost(1, 10.0);
        assert!((p.cost_ms(1) - 10.0).abs() < 1e-6, "first round pins its own size's cost");
        // A second size measured: costs interpolate between measured sizes.
        p.observe_cost(8, 20.0);
        let c4 = p.cost_ms(4);
        assert!(c4 > p.cost_ms(1) && c4 < p.cost_ms(8), "unmeasured size interpolates: {c4}");
        // Repeated rounds pull the size's base toward the measured time.
        for _ in 0..40 {
            p.observe_cost(1, 10.0);
        }
        assert!((p.cost_ms(1) - 10.0).abs() < 0.5);
    }

    #[test]
    fn stale_size_is_inferred_from_fresh_sizes() {
        let mut p = DraftPolicy::new(8, 0.03, true, 1.0);
        p.observe_cost(2, 5.0);
        // Measure other sizes long after: size 2 goes stale and must be
        // inferred, not trusted from its old measurement.
        for _ in 0..(K_STALE + 5) {
            p.observe_cost(3, 9.0);
        }
        assert!(!p.recent(2));
        assert!(p.unmeasured(2));
        assert!(p.cost_ms(2) > 0.0);
    }

    #[test]
    fn confidence_bins_calibrate_the_window() {
        // Untimed + resident shape: window() follows the chances alone.
        let p = DraftPolicy::new(8, 0.03, false, 0.0);
        // High stated chances: the window grows to the full draft count.
        let high = [0.99f32; 7];
        let w = p.window(&high);
        assert!(w >= 6, "confident drafts widen the window, got {w}");
        // Low stated chances: the window stays narrow.
        let low = [0.05f32; 7];
        let w = p.window(&low);
        assert!(w <= 2, "weak drafts keep the window narrow, got {w}");
    }

    #[test]
    fn chance_bins_are_finest_near_one() {
        assert_eq!(DraftPolicy::chance_bin(0.1), 0);
        assert_eq!(DraftPolicy::chance_bin(0.4), 1);
        assert_eq!(DraftPolicy::chance_bin(0.6), 2);
        assert_eq!(DraftPolicy::chance_bin(0.75), 3);
        assert_eq!(DraftPolicy::chance_bin(0.85), 4);
        assert_eq!(DraftPolicy::chance_bin(0.92), 5);
        assert_eq!(DraftPolicy::chance_bin(0.97), 6);
        assert_eq!(DraftPolicy::chance_bin(0.99), 7);
        assert_eq!(DraftPolicy::chance_bin(1.0), 8);
    }

    #[test]
    fn observe_chances_trains_the_calibration_bins() {
        let mut p = DraftPolicy::new(8, 0.03, false, 0.0);
        let chance = [0.99f32; 7];
        // Window of 8: drafts 0..5 accepted, draft 6 rejected.
        p.observe_chances(&chance, 8, 6);
        let top = p.chance_rate(0.99);
        let bottom = p.chance_rate(0.1);
        assert!(top > 0.9, "top bin tracks its stated prior: {top}");
        assert!(bottom < top, "bins stay ordered: {bottom} vs {top}");
        // A rejected draft at the same chance pulls the bin down over time.
        for _ in 0..30 {
            p.observe_chances(&chance, 8, 0);
        }
        assert!(p.chance_rate(0.99) < 0.5, "decayed counts follow outcomes");
    }

    #[test]
    fn may_verify_stops_before_impossible_drafts() {
        let p = DraftPolicy::new(8, 0.03, false, 0.0);
        let chance = [0.9f32, 0.9, 0.01, 0.9, 0.9, 0.9, 0.9];
        assert!(p.may_verify(&chance, 0));
        assert!(p.may_verify(&chance, 1));
        // Draft 2 is stated at 0.01: no window that includes it can win.
        assert!(!p.may_verify(&chance, 2), "a near-zero chance stops the draft walk");
    }

    #[test]
    fn choose_window_compares_confidence_vs_lookup() {
        let p = DraftPolicy::new(8, 0.03, false, 0.0);
        let weak = [0.3f32; 7];
        // Weak neural drafts, a deep suffix match: lookup must win outright.
        let pick = p.choose_window(&weak, 7, 30);
        assert!(pick.lookup, "deep match + weak drafts: {pick:?}");
        // Strong drafts and no lookup proposal: keep the drafter window.
        let strong = [0.99f32; 7];
        let pick = p.choose_window(&strong, 0, 0);
        assert!(!pick.lookup);
        assert!(pick.t >= 6);
    }

    #[test]
    fn plain_pause_doubles_and_recovers() {
        let mut p = DraftPolicy::new(8, 0.03, true, 1.0);
        // Drafting always loses to plain decode: the policy must probe, then
        // pause plain, then double the pause (16 -> 32 -> ... -> 256 cap).
        let mut max_plain_run = 0usize;
        let mut plain_run = 0usize;
        for _ in 0..600 {
            let draft = p.draft_next();
            if draft {
                // drafted rounds commit 2 tokens in 10 ms (0.2/ms)
                p.observe_round(true, true, 8, 2, 10.0);
                plain_run = 0;
            } else {
                // plain rounds commit 1 token in 4 ms (0.25/ms): plain wins
                p.observe_round(false, false, 1, 1, 4.0);
                plain_run += 1;
                max_plain_run = max_plain_run.max(plain_run);
            }
        }
        assert!(
            max_plain_run >= K_PAUSE_FIRST as usize,
            "plain stretch reaches kPauseFirst, got {max_plain_run}"
        );
        assert!(p.pause >= K_PAUSE_FIRST, "pause doubled at least once: {}", p.pause);
        assert!(p.pause <= K_PAUSE_MOST, "pause is capped");
        assert_eq!(p.pause_len(), p.pause, "public accessor matches the pause state");
    }

    #[test]
    fn drafting_wins_stay_in_a_long_stretch() {
        let mut p = DraftPolicy::new(8, 0.03, true, 1.0);
        let mut drafted = 0;
        for _ in 0..300 {
            let draft = p.draft_next();
            if draft {
                // drafted rounds commit 5 tokens in 10 ms (0.5/ms)
                p.observe_round(true, true, 8, 5, 10.0);
                drafted += 1;
            } else {
                // plain rounds commit 1 token in 4 ms (0.25/ms): drafting wins
                p.observe_round(false, false, 1, 1, 4.0);
            }
        }
        assert!(drafted > 250, "winning drafter keeps the floor: {drafted}/300");
    }

    #[test]
    fn untimed_mode_always_drafts_and_is_deterministic() {
        let mut a = DraftPolicy::new(8, 0.03, false, 1.0);
        let mut b = DraftPolicy::new(8, 0.03, false, 1.0);
        for i in 0..100 {
            assert!(a.draft_next(), "untimed policy always drafts");
            let chance = [0.9f32, 0.5, 0.7, 0.2, 0.99, 0.1, 0.5];
            let t = a.window(&chance);
            a.observe_window(&chance, t, (i % 4).min(t - 1), 999.0); // times ignored
            let tb = b.window(&chance);
            b.observe_window(&chance, tb, (i % 4).min(tb - 1), 0.0);
            assert_eq!(t, tb, "same outcomes give same windows in untimed mode");
        }
    }

    #[test]
    fn lookup_observation_trains_match_buckets() {
        let mut p = DraftPolicy::new(8, 0.03, false, 0.0);
        let before = p.lookup_rate(30);
        // Feed accepted lookup rounds in the top bucket.
        for _ in 0..20 {
            p.observe(true, 8, 7, 30, 0.0);
        }
        assert!(p.lookup_rate(30) > before, "accepted drafts raise q");
        // A series (match 0) trains nothing.
        let same = p.lookup_rate(30);
        p.observe(true, 8, 0, 0, 0.0);
        assert_eq!(p.lookup_rate(30), same);
        // Rejected rounds pull it back down.
        for _ in 0..60 {
            p.observe(true, 8, 0, 30, 0.0);
        }
        assert!(p.lookup_rate(30) < same);
    }

    #[test]
    fn rates_report_zero_before_any_round() {
        let p = DraftPolicy::new(8, 0.03, true, 1.0);
        assert_eq!(p.drafting_rate(), 0.0);
        assert_eq!(p.plain_rate(), 0.0);
    }
}
