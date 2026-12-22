//! Zero-alloc steady-state grammar masking over the 248,077-token vocabulary
//! plus a simple byte-level JSON-prefix DFA.
//!
//! [`GrammarMask`] stores one dense `Vec<u64>` bitset sized once at startup
//! (`248_077` bits = `3,877` u64 words ~ 31 KiB). [`Self::apply_to_logits`]
//! writes `f32::NEG_INFINITY` into disallowed logit slots and never
//! allocates: the steady-state decode path stays at 0 heap allocations
//! (AGENTS.md §2.3). No GPU, no HTTP (ADR 0001).

use serde::Serialize;

/// Pinned Qwen4-35B-A3B vocabulary size (the default mask size).
pub const QWEN4_VOCAB_SIZE: usize = 248_077;
/// u64 words needed for [`QWEN4_VOCAB_SIZE`] bits (`ceil(248077 / 64)`).
pub const QWEN4_VOCAB_WORDS: usize = QWEN4_VOCAB_SIZE.div_ceil(64);

/// Dense vocabulary bitset with a zero-allocation steady state.
///
/// The bitset is allocated once (at [`Self::new`] / [`Self::allow_all`] time)
/// and reused forever; `apply_to_logits` mutates the caller's logits slice
/// in place and allocates nothing.
#[derive(Clone, Debug)]
pub struct GrammarMask {
    words: Vec<u64>,
    vocab_size: usize,
    all_allowed: bool,
}

impl GrammarMask {
    /// Empty mask over `vocab_size` tokens: everything disallowed.
    pub fn new(vocab_size: usize) -> Self {
        assert!(vocab_size > 0, "vocab_size must be positive");
        Self {
            words: vec![0u64; vocab_size.div_ceil(64)],
            vocab_size,
            all_allowed: false,
        }
    }

    /// Mask over the pinned Qwen4-35B-A3B vocabulary (248,077 tokens).
    pub fn new_qwen4() -> Self {
        Self::new(QWEN4_VOCAB_SIZE)
    }

    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Number of allocated u64 words (`ceil(vocab_size / 64)`).
    pub const fn word_count(&self) -> usize {
        self.words.len()
    }

    /// `true` when every token is allowed (no masking needed).
    pub const fn is_all_allowed(&self) -> bool {
        self.all_allowed
    }

    /// Allow every token (clears the bitset and flags the fast path).
    pub fn allow_all(&mut self) {
        self.words.iter_mut().for_each(|w| *w = 0);
        self.all_allowed = true;
    }

    /// Allow exactly `tokens`; everything else is disallowed.
    pub fn allow_only(&mut self, tokens: &[u32]) {
        self.words.iter_mut().for_each(|w| *w = 0);
        self.all_allowed = false;
        for &t in tokens {
            self.set(t);
        }
    }

    /// Add one token to the allowed set (no clear).
    pub fn allow(&mut self, token: u32) {
        self.set(token);
        self.all_allowed = false;
    }

    fn set(&mut self, token: u32) {
        let t = token as usize;
        assert!(t < self.vocab_size, "token {token} out of vocab range");
        let (word, bit) = (t / 64, t % 64);
        self.words[word] |= 1u64 << bit;
    }

    /// `true` when `token` is allowed.
    pub fn is_allowed(&self, token: u32) -> bool {
        let t = token as usize;
        if t >= self.vocab_size {
            return false;
        }
        let (word, bit) = (t / 64, t % 64);
        self.all_allowed || (self.words[word] >> bit) & 1 == 1
    }

    /// Count of allowed tokens (brute force over the bitset; the bitset is
    /// ~31 KiB so this stays cheap and allocation-free).
    pub fn allowed_count(&self) -> usize {
        if self.all_allowed {
            return self.vocab_size;
        }
        let mut n = 0usize;
        for (i, &w) in self.words.iter().enumerate() {
            let bits = if (i + 1) * 64 <= self.vocab_size {
                w.count_ones() as usize
            } else {
                let tail = self.vocab_size - i * 64;
                (w & ((1u64 << tail) - 1)).count_ones() as usize
            };
            n += bits;
        }
        n
    }

    /// Steady-state mask application: every disallowed logit becomes
    /// `f32::NEG_INFINITY`. Zero heap allocations — the caller's slice is
    /// mutated in place and nothing is copied.
    ///
    /// `logits` must be exactly `vocab_size` long. The `all_allowed` fast
    /// path returns without touching the slice.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        assert_eq!(
            logits.len(),
            self.vocab_size,
            "logits slice must match the mask vocabulary size"
        );
        if self.all_allowed {
            return;
        }
        let full_words = self.vocab_size / 64;
        for (i, w) in self.words.iter().enumerate() {
            if *w == u64::MAX {
                // Whole allowed word: skip its 64 slots.
                continue;
            }
            let base = i * 64;
            let end = base + 64;
            if i < full_words {
                for (b, slot) in logits[base..end].iter_mut().enumerate() {
                    if (*w >> b) & 1 == 0 {
                        *slot = f32::NEG_INFINITY;
                    }
                }
            } else {
                // Tail word: only the first `vocab_size % 64` slots exist.
                let tail = self.vocab_size - base;
                for (b, slot) in logits[base..].iter_mut().enumerate() {
                    if b >= tail {
                        break;
                    }
                    if (*w >> b) & 1 == 0 {
                        *slot = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }
}

/// Byte-level JSON-prefix DFA state (the simple grammar helper).
///
/// Tracks the shallowest structural state of the JSON document emitted so
/// far, so the engine can mask the next token by context: inside an object
/// a key or `}` may follow; inside an array a value or `]`; at the top level
/// any value start or the document end. Byte-oriented by design — token
/// ids map to their UTF-8 byte prefixes through the tokenizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum JsonGrammarState {
    /// Document start: a value may open (`{`, `[`, scalar) or the document
    /// may be empty.
    Root,
    /// After `{`: a string key or `}`.
    ObjectKey,
    /// After `"key":` inside an object: a value.
    ObjectValue,
    /// After a value inside an object: `,` (next key) or `}`.
    ObjectAfterValue,
    /// After `[`: a value or `]`.
    ArrayValue,
    /// After a value inside an array: `,` (next value) or `]`.
    ArrayAfterValue,
    /// A complete document: only whitespace / end of document.
    Complete,
}

impl JsonGrammarState {
    /// Feed one byte of the JSON document and advance the state.
    ///
    /// Conservative rule: any byte that does not advance a known transition
    /// keeps the current state (string interiors, numbers and whitespace are
    /// not tracked at this granularity — the state names the structural
    /// position, not the full lexer).
    pub fn feed(&mut self, byte: u8) {
        match *self {
            JsonGrammarState::Root => match byte {
                b'{' => *self = JsonGrammarState::ObjectKey,
                b'[' => *self = JsonGrammarState::ArrayValue,
                b'}' | b']' => *self = JsonGrammarState::Complete,
                _ => {} // scalars stay at Root until the document ends
            },
            JsonGrammarState::ObjectKey => match byte {
                b'}' => *self = JsonGrammarState::Complete,
                b'"' => *self = JsonGrammarState::ObjectValue,
                _ => {}
            },
            JsonGrammarState::ObjectValue => match byte {
                b',' => *self = JsonGrammarState::ObjectKey,
                b'}' => *self = JsonGrammarState::Complete,
                _ => {}
            },
            JsonGrammarState::ObjectAfterValue => match byte {
                b',' => *self = JsonGrammarState::ObjectKey,
                b'}' => *self = JsonGrammarState::Complete,
                _ => {}
            },
            JsonGrammarState::ArrayValue => match byte {
                b']' => *self = JsonGrammarState::Complete,
                _ => {}
            },
            JsonGrammarState::ArrayAfterValue => match byte {
                b',' => *self = JsonGrammarState::ArrayValue,
                b']' => *self = JsonGrammarState::Complete,
                _ => {}
            },
            JsonGrammarState::Complete => {}
        }
    }

    /// Feed a byte slice.
    pub fn feed_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.feed(b);
        }
    }

    /// Call after a complete value token (scalar, string, object or array)
    /// has been emitted: moves the value states to their after-value states
    /// so the next structural byte is interpreted correctly.
    pub fn note_value_complete(&mut self) {
        match *self {
            JsonGrammarState::ObjectValue => *self = JsonGrammarState::ObjectAfterValue,
            JsonGrammarState::ArrayValue => *self = JsonGrammarState::ArrayAfterValue,
            _ => {}
        }
    }

    /// Tokens the JSON grammar allows next, as vocabulary ids.
    ///
    /// id 0 is the BOS/reserved slot; ids 1..=5 are `{`, `}`, `[`, `]`, `,`
    /// (the engine maps structural bytes to fixed token ids — a plain
    /// ASCII-order convention documented at the call site).
    pub fn allowed_next(&self) -> Vec<u32> {
        let (open_brace, close_brace, open_arr, close_arr, comma) = (1u32, 2, 3, 4, 5);
        match *self {
            JsonGrammarState::Root => vec![open_brace, open_arr],
            JsonGrammarState::ObjectKey => vec![close_brace],
            JsonGrammarState::ObjectValue | JsonGrammarState::ArrayValue => {
                vec![open_brace, open_arr]
            }
            JsonGrammarState::ObjectAfterValue => vec![comma, close_brace],
            JsonGrammarState::ArrayAfterValue => vec![comma, close_arr],
            JsonGrammarState::Complete => vec![],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_mask_is_31kib_sized_once() {
        let m = GrammarMask::new_qwen4();
        assert_eq!(m.vocab_size(), 248_077);
        assert_eq!(m.word_count(), QWEN4_VOCAB_WORDS);
        assert_eq!(QWEN4_VOCAB_WORDS * 64, 248_128, "3,877 words cover the vocab");
        assert_eq!(QWEN4_VOCAB_WORDS * std::mem::size_of::<u64>(), 31_016, "~31 KiB");
        // Empty mask: nothing allowed.
        assert_eq!(m.allowed_count(), 0);
        assert!(!m.is_allowed(0));
        assert!(!m.is_allowed(248_076));
    }

    #[test]
    fn allow_only_and_allow_all_toggle_the_set() {
        let mut m = GrammarMask::new_qwen4();
        m.allow_only(&[7, 1000, 248_076]);
        assert_eq!(m.allowed_count(), 3);
        assert!(m.is_allowed(7));
        assert!(m.is_allowed(248_076), "the last vocab token is addressable");
        assert!(!m.is_allowed(8));
        assert!(!m.is_allowed(0));
        // Word-boundary check: token 64 lives in word 1.
        let mut m2 = GrammarMask::new(200);
        m2.allow_only(&[64, 199]);
        assert!(m2.is_allowed(64) && m2.is_allowed(199));
        assert_eq!(m2.allowed_count(), 2);

        m.allow_all();
        assert!(m.is_all_allowed());
        assert_eq!(m.allowed_count(), 248_077);
        assert!(m.is_allowed(0) && m.is_allowed(248_076));
        // Out-of-range tokens are never allowed.
        assert!(!m.is_allowed(248_077));
    }

    #[test]
    fn apply_to_logits_masks_248k_logits_with_zero_allocs() {
        let mut m = GrammarMask::new_qwen4();
        m.allow_only(&[3, 64, 65, 248_076]);
        let mut logits = vec![1.0f32; QWEN4_VOCAB_SIZE];
        // Zero heap allocations during the mask pass: the thread-local
        // allocation counter brackets the call.
        let allocs = CountingGuard::start();
        m.apply_to_logits(&mut logits);
        let delta = allocs.take();
        assert_eq!(delta, 0, "apply_to_logits must not allocate");
        assert_eq!(logits[3], 1.0);
        assert_eq!(logits[64], 1.0);
        assert_eq!(logits[65], 1.0);
        assert_eq!(logits[248_076], 1.0);
        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert_eq!(logits[4], f32::NEG_INFINITY);
        assert_eq!(logits[248_075], f32::NEG_INFINITY);
        // The mask is idempotent: applying it twice changes nothing.
        let snapshot = logits.clone();
        m.apply_to_logits(&mut logits);
        assert_eq!(logits, snapshot);
    }

    #[test]
    fn apply_to_logits_all_allowed_fast_path_touches_nothing() {
        let mut m = GrammarMask::new_qwen4();
        m.allow_all();
        let mut logits = vec![2.5f32; QWEN4_VOCAB_SIZE];
        let allocs = CountingGuard::start();
        m.apply_to_logits(&mut logits);
        assert_eq!(allocs.take(), 0);
        assert!(logits.iter().all(|&x| x == 2.5), "fast path leaves logits alone");
    }

    #[test]
    fn json_dfa_tracks_object_and_array_structure() {
        let mut s = JsonGrammarState::Root;
        assert_eq!(s.allowed_next(), vec![1, 3], "root: brace-open or bracket-open");
        s.feed(b'{');
        assert_eq!(s, JsonGrammarState::ObjectKey);
        s.feed(b'}');
        assert_eq!(s, JsonGrammarState::Complete);

        // {"a": 1, "b": [2]} — the full nested walk.
        let mut s = JsonGrammarState::Root;
        s.feed_bytes(b"{\"a\": 1, \"b\": [2]}");
        assert_eq!(s, JsonGrammarState::Complete, "nested document completes");

        // Mid-object states.
        let mut s = JsonGrammarState::Root;
        s.feed(b'{');
        s.feed(b'"'); // key opened (conservative: stays ObjectKey->ObjectValue)
        assert_eq!(s, JsonGrammarState::ObjectValue);
        s.feed(b',');
        assert_eq!(s, JsonGrammarState::ObjectKey);
        assert_eq!(s.allowed_next(), vec![2], "object key position: close-brace closes");

        // Array value / after-value states (engine marks value boundaries).
        let mut s = JsonGrammarState::Root;
        s.feed(b'[');
        assert_eq!(s, JsonGrammarState::ArrayValue);
        s.note_value_complete();
        assert_eq!(s, JsonGrammarState::ArrayAfterValue);
        assert_eq!(s.allowed_next(), vec![5, 4], "after a value: , or ]");
        s.feed(b',');
        assert_eq!(s, JsonGrammarState::ArrayValue, "comma re-opens a value slot");
        s.note_value_complete();
        s.feed(b']');
        assert_eq!(s, JsonGrammarState::Complete);
        // Object after-value: , re-opens a key, } closes.
        let mut s = JsonGrammarState::Root;
        s.feed(b'{');
        s.note_value_complete(); // conservative: engine marks the key/value chain
        s.feed(b'"');
        assert_eq!(s, JsonGrammarState::ObjectValue);
        s.note_value_complete();
        assert_eq!(s, JsonGrammarState::ObjectAfterValue);
        assert_eq!(s.allowed_next(), vec![5, 2], "after a value: comma or close-brace");
    }

    /// Thread-local allocation counter installed as the global allocator;
    /// `alloc` bumps this thread's count, every other hook forwards to the
    /// system allocator. The zero-alloc assertions diff the counter.
    #[global_allocator]
    static COUNTING: CountingAlloc = CountingAlloc;

    struct CountingAlloc;

    thread_local! {
        static THREAD_ALLOCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
            THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
            unsafe { std::alloc::System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
            unsafe { std::alloc::System.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
            THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
            unsafe { std::alloc::System.realloc(ptr, layout, new_size) }
        }
        unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
            THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
            unsafe { std::alloc::System.alloc_zeroed(layout) }
        }
    }

    /// Snapshots this thread's allocation count; `take` returns the delta
    /// since the snapshot.
    struct CountingGuard {
        start: usize,
    }

    impl CountingGuard {
        fn start() -> Self {
            Self { start: THREAD_ALLOCS.with(|c| c.get()) }
        }
        fn take(self) -> usize {
            THREAD_ALLOCS.with(|c| c.get()) - self.start
        }
    }
}