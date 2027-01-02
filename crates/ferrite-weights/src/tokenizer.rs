//! Native BPE tokenizer read from the `.rad` vocab section (`rad_format.h` §vocab).
//!
//! `RadTokenizer::from_container` bakes the vocab tables (token texts, types,
//! merges, special ids, chat template) out of the mmap'd container at open
//! time. Encoding is GPT-2 byte-level: text bytes map to display codepoints
//! (0..255 byte tokens in canonical rank order), the Qwen4 pre-tokeniser
//! pattern splits words, and merges apply greedily at the lowest rank.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::rad::{RadContainer, RadError};

/// `rad_format.h`: `RAD_TOK_BPE`.
pub const RAD_TOK_BPE: u32 = 1;
/// `rad_format.h`: `RAD_VOCAB_IGNORE_MERGES`.
pub const RAD_VOCAB_IGNORE_MERGES: u64 = 1 << 0;
/// `rad_format.h`: `RAD_TT_CONTROL`.
pub const RAD_TT_CONTROL: u8 = 3;
/// `rad_format.h`: `RAD_TT_USER_DEFINED`.
pub const RAD_TT_USER_DEFINED: u8 = 4;

/// GPT-2 byte-level map: byte -> display codepoint (tiktoken `bytes_to_unicode`).
pub fn byte_to_unicode_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut free: Vec<u32> = (0x21..=0x7e).chain(0xa1..=0xac).chain(0xae..=0xff).collect();
    let mut next = 0x100u32;
    for b in 0..256u32 {
        if let Some(pos) = free.iter().position(|&x| x == b) {
            free.remove(pos);
            table[b as usize] = char::from_u32(b).unwrap();
        } else {
            table[b as usize] = char::from_u32(next).unwrap();
            next += 1;
        }
    }
    table
}

fn read_u64_array(rad: &RadContainer, off: u64, n: usize) -> Result<Vec<u64>, RadError> {
    let bytes = rad
        .read_at(off, n.checked_mul(8).ok_or(RadError::Bounds("tokenizer: u64 array"))?)
        .ok_or(RadError::Bounds("tokenizer: u64 array out of bounds"))?;
    Ok(bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn read_u32_array(rad: &RadContainer, off: u64, n: usize) -> Result<Vec<u32>, RadError> {
    let bytes = rad
        .read_at(off, n.checked_mul(4).ok_or(RadError::Bounds("tokenizer: u32 array"))?)
        .ok_or(RadError::Bounds("tokenizer: u32 array out of bounds"))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

pub struct RadTokenizer {
    texts: Vec<String>,
    text_id: HashMap<String, u32>,
    pair_merges: HashMap<(u32, u32), (u32, u32)>,
    byte_ids: [Option<u32>; 256],
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
    bos: i32,
    eos: i32,
    eot: i32,
    pad: i32,
    add_bos: bool,
    add_eos: bool,
    chat_template: String,
    ignore_merges: bool,
    specials: Vec<(String, u32)>,
    all_specials_start_with_lt: bool,
}

impl RadTokenizer {
    /// Bake the tokenizer from the container's vocab section. Errors if the
    /// section is absent, is not `RAD_TOK_BPE`, or has out-of-bounds payload.
    pub fn from_container(rad: &RadContainer) -> Result<Self, RadError> {
        let vh = rad
            .vocab_header()
            .ok_or(RadError::Bounds("tokenizer: no vocab section"))?;
        if vh.kind != RAD_TOK_BPE {
            return Err(RadError::Bounds("tokenizer: only RAD_TOK_BPE is supported"));
        }
        let n = vh.n_tokens as usize;
        let stroffs = read_u64_array(rad, vh.tok_text_off, n)?;
        let texts: Vec<String> = stroffs.iter().map(|&s| rad.get_str(s).to_owned()).collect();
        let types = rad
            .read_at(vh.tok_type_off, n)
            .ok_or(RadError::Bounds("tokenizer: tok_type out of bounds"))?
            .to_vec();
        let n_merges = vh.n_merges as usize;
        let merge_flat = read_u32_array(rad, vh.merge_off, n_merges.checked_mul(2).ok_or(RadError::Bounds("tokenizer: n_merges overflow"))?)?;

        let mut text_id = HashMap::with_capacity(n);
        for (id, t) in texts.iter().enumerate() {
            text_id.entry(t.clone()).or_insert(id as u32);
        }
        // Merge rank r merges pair (a, b); the result id is the vocab entry whose
        // text is text[a] + text[b] (the file does not store the result id).
        let mut pair_merges = HashMap::with_capacity(n_merges);
        for r in 0..n_merges {
            let (a, b) = (merge_flat[2 * r], merge_flat[2 * r + 1]);
            let cat = match (texts.get(a as usize), texts.get(b as usize)) {
                (Some(ta), Some(tb)) => format!("{ta}{tb}"),
                _ => return Err(RadError::Bounds("tokenizer: merge pair out of vocab range")),
            };
            let merged = text_id
                .get(&cat)
                .copied()
                .ok_or(RadError::Bounds("tokenizer: merge result not in vocab"))?;
            pair_merges.entry((a, b)).or_insert((r as u32, merged));
        }

        let b2u = byte_to_unicode_table();
        let u2b: HashMap<char, u8> = b2u.iter().copied().enumerate().map(|(b, c)| (c, b as u8)).collect();
        let mut byte_ids = [None; 256];
        let mut char_buf = [0u8; 4];
        for b in 0..256usize {
            let s = b2u[b].encode_utf8(&mut char_buf);
            if let Some(&id) = text_id.get(s) {
                byte_ids[b] = Some(id);
            }
        }
        let mut specials: Vec<(String, u32)> = (0..n)
            .filter(|&i| matches!(types[i], RAD_TT_CONTROL | RAD_TT_USER_DEFINED) && !texts[i].is_empty())
            .map(|i| (texts[i].clone(), i as u32))
            .collect();
        specials.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));
        let all_specials_start_with_lt = specials.iter().all(|(s, _)| s.starts_with('<'));

        Ok(Self {
            texts,
            text_id,
            pair_merges,
            byte_ids,
            b2u,
            u2b,
            bos: vh.bos,
            eos: vh.eos,
            eot: vh.eot,
            pad: vh.pad_id,
            add_bos: vh.add_bos != 0,
            add_eos: vh.add_eos != 0,
            chat_template: rad.get_str(vh.chat_template).to_owned(),
            ignore_merges: vh.flags & RAD_VOCAB_IGNORE_MERGES != 0,
            specials,
            all_specials_start_with_lt,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.texts.len()
    }
    pub fn bos(&self) -> Option<u32> {
        if self.bos >= 0 { Some(self.bos as u32) } else { None }
    }
    pub fn eos(&self) -> Option<u32> {
        if self.eos >= 0 { Some(self.eos as u32) } else { None }
    }
    pub fn eot(&self) -> Option<u32> {
        if self.eot >= 0 { Some(self.eot as u32) } else { None }
    }
    pub fn pad_id(&self) -> Option<u32> {
        if self.pad >= 0 { Some(self.pad as u32) } else { None }
    }
    pub fn chat_template(&self) -> &str {
        &self.chat_template
    }
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.texts.get(id as usize).map(|s| s.as_str())
    }

    /// Encode text: special/control tokens match whole, the rest is
    /// pre-tokenised and merged with greedy lowest-rank BPE.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3);
        if self.add_bos {
            if let Some(b) = self.bos() {
                out.push(b);
            }
        }
        let mut scratch = EncodeScratch::with_capacity(text.len().min(16384));
        for piece in self.split_specials(text) {
            match piece {
                Piece::Special(id) => out.push(id),
                Piece::Text(s) => self.encode_plain_into(s, &mut scratch, &mut out),
            }
        }
        if self.add_eos {
            if let Some(e) = self.eos() {
                out.push(e);
            }
        }
        out
    }

    /// Encode text while matching special/control tokens ONLY inside the
    /// sorted, non-overlapping byte spans `[start, end)`. Plain text outside
    /// those spans is encoded purely as BPE so literal control tags inside
    /// untrusted message bodies (e.g. `</think>`, `<|im_end|>`, `<tool_call>`)
    /// are never tokenized as special control tokens. Contiguous plain text
    /// across unmatched span boundaries stays unsplit for bit-exact BPE merges.
    pub fn encode_with_special_spans(
        &self,
        text: &str,
        special_spans: &[(usize, usize)],
    ) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3);
        if self.add_bos {
            if let Some(b) = self.bos() {
                out.push(b);
            }
        }
        let mut scratch = EncodeScratch::with_capacity(text.len().min(16384));
        if special_spans.is_empty() || self.specials.is_empty() {
            if !text.is_empty() {
                self.encode_plain_into(text, &mut scratch, &mut out);
            }
        } else {
            let mut plain_start = 0usize;
            let mut cursor = 0usize;
            for &(raw_start, raw_end) in special_spans {
                let start = raw_start.max(cursor).min(text.len());
                let end = raw_end.min(text.len());
                if start >= end
                    || !text.is_char_boundary(start)
                    || !text.is_char_boundary(end)
                {
                    continue;
                }
                cursor = end;
                let mut offset = start;
                for piece in self.split_specials(&text[start..end]) {
                    match piece {
                        Piece::Special(id) => {
                            let sp_len = self.texts[id as usize].len();
                            if plain_start < offset {
                                self.encode_plain_into(
                                    &text[plain_start..offset],
                                    &mut scratch,
                                    &mut out,
                                );
                            }
                            out.push(id);
                            offset += sp_len;
                            plain_start = offset;
                        }
                        Piece::Text(s) => {
                            offset += s.len();
                        }
                    }
                }
            }
            if plain_start < text.len() {
                self.encode_plain_into(&text[plain_start..], &mut scratch, &mut out);
            }
        }
        if self.add_eos {
            if let Some(e) = self.eos() {
                out.push(e);
            }
        }
        out
    }

    fn encode_plain_into<'a>(
        &self,
        s: &'a str,
        scratch: &mut EncodeScratch<'a>,
        out: &mut Vec<u32>,
    ) {
        if s.len() >= 16384 {
            self.encode_segment_parallel_into(s, scratch, out);
        } else {
            self.encode_segment_with_scratch(s, scratch, out);
        }
    }

    fn encode_segment_into(&self, seg: &str, out: &mut Vec<u32>) {
        let mut scratch = EncodeScratch::with_capacity(seg.len());
        self.encode_segment_with_scratch(seg, &mut scratch, out);
    }

    fn encode_segment_with_scratch<'a>(
        &self,
        seg: &'a str,
        scratch: &mut EncodeScratch<'a>,
        out: &mut Vec<u32>,
    ) {
        for_each_pretoken(seg, |word| {
            if let Some(&(start, len)) = scratch.memo.get(&word) {
                out.extend_from_within(start..start + len);
            } else {
                let start = out.len();
                self.bpe_word_into(word, &mut scratch.mapped_buf, &mut scratch.ids_buf, out);
                let len = out.len() - start;
                scratch.memo.insert(word, (start, len));
            }
        });
    }

    fn encode_segment_parallel_into<'a>(
        &self,
        seg: &'a str,
        scratch: &mut EncodeScratch<'a>,
        out: &mut Vec<u32>,
    ) {
        let num_chunks = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(6)
            .clamp(1, 6);
        if num_chunks <= 1 {
            self.encode_segment_with_scratch(seg, scratch, out);
            return;
        }
        let mut chunks: Vec<&str> = Vec::with_capacity(num_chunks);
        let mut prev = 0usize;
        for t in 1..num_chunks {
            let target = (seg.len() * t) / num_chunks;
            if target <= prev {
                continue;
            }
            if let Some(split) = find_safe_split(seg, target) {
                chunks.push(&seg[prev..split]);
                prev = split;
            } else {
                break;
            }
        }
        chunks.push(&seg[prev..]);
        if chunks.len() <= 1 {
            self.encode_segment_with_scratch(seg, scratch, out);
            return;
        }
        let results: Vec<Vec<u32>> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunks
                .into_iter()
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut local_out = Vec::with_capacity(chunk.len() / 3);
                        self.encode_segment_into(chunk, &mut local_out);
                        local_out
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for local_out in results {
            out.extend_from_slice(&local_out);
        }
    }

    /// Append one token's raw byte-decoded payload (matching [`Self::decode`]
    /// bit-for-bit) into `out`.
    pub fn decode_token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        match self.texts.get(id as usize) {
            Some(t) => {
                if t.is_empty() {
                    return;
                }
                // Fast path: token text is pure ASCII printable (common).
                if t.is_ascii() {
                    out.extend_from_slice(t.as_bytes());
                    return;
                }
                for c in t.chars() {
                    match self.u2b.get(&c) {
                        Some(&b) => out.push(b),
                        // Control tokens (e.g. "<|im_end|>") are literal.
                        None => out.extend_from_slice(c.encode_utf8(&mut [0u8; 4]).as_bytes()),
                    }
                }
            }
            None => out.extend_from_slice("\u{fffd}".as_bytes()),
        }
    }

    /// Exact decode: each token's byte-level text maps back to raw bytes and
    /// the concatenated byte stream is UTF-8 decoded (lossy on truncation).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            self.decode_token_bytes(id, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn split_specials<'a>(&'a self, text: &'a str) -> Vec<Piece<'a>> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.specials.is_empty() {
            return vec![Piece::Text(text)];
        }
        let mut out = Vec::new();
        if self.all_specials_start_with_lt {
            // Single-pass scan for `<`: all specials begin with `<` and
            // `self.specials` is sorted longest-first, so the first prefix
            // match at each `<` is the longest special token at that offset.
            let bytes = text.as_bytes();
            let mut text_start = 0usize;
            let mut scan = 0usize;
            while scan < bytes.len() {
                let Some(rel) = bytes[scan..].iter().position(|&b| b == b'<') else {
                    break;
                };
                let pos = scan + rel;
                let tail = &bytes[pos..];
                if let Some((sp, id)) =
                    self.specials.iter().find(|(sp, _)| tail.starts_with(sp.as_bytes()))
                {
                    if pos > text_start {
                        out.push(Piece::Text(&text[text_start..pos]));
                    }
                    out.push(Piece::Special(*id));
                    text_start = pos + sp.len();
                    scan = text_start;
                } else {
                    scan = pos + 1;
                }
            }
            if text_start < text.len() {
                out.push(Piece::Text(&text[text_start..]));
            }
            return out;
        }
        // General fallback when some specials do not begin with `<`: pick the
        // earliest byte offset across all specials (longest match on ties).
        let mut rest = text;
        while !rest.is_empty() {
            let mut best: Option<(usize, &str, u32)> = None;
            for (sp, id) in &self.specials {
                if let Some(pos) = rest.find(sp.as_str()) {
                    if best.is_none_or(|(best_pos, best_sp, _)| {
                        pos < best_pos || (pos == best_pos && sp.len() > best_sp.len())
                    }) {
                        best = Some((pos, sp.as_str(), *id));
                    }
                }
            }
            match best {
                Some((pos, sp, id)) => {
                    if pos > 0 {
                        out.push(Piece::Text(&rest[..pos]));
                    }
                    out.push(Piece::Special(id));
                    rest = &rest[pos + sp.len()..];
                }
                None => {
                    out.push(Piece::Text(rest));
                    break;
                }
            }
        }
        out
    }

    /// Byte-level encode + greedy lowest-rank merge for one pre-token,
    /// reusing caller scratch buffers to avoid per-word heap allocations.
    fn bpe_word_into(
        &self,
        word: &str,
        mapped_buf: &mut String,
        ids_buf: &mut Vec<u32>,
        out: &mut Vec<u32>,
    ) {
        if self.ignore_merges {
            mapped_buf.clear();
            for b in word.bytes() {
                mapped_buf.push(self.b2u[b as usize]);
            }
            if let Some(&id) = self.text_id.get(mapped_buf.as_str()) {
                out.push(id);
                return;
            }
        }
        ids_buf.clear();
        for b in word.bytes() {
            if let Some(id) = self.byte_ids[b as usize] {
                ids_buf.push(id);
            }
        }
        debug_assert_eq!(ids_buf.len(), word.len(), "byte map covers all display chars");
        while ids_buf.len() > 1 {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..ids_buf.len() - 1 {
                let pair = (ids_buf[i], ids_buf[i + 1]);
                if let Some(&(rank, res)) = self.pair_merges.get(&pair) {
                    if best.is_none_or(|(br, _, _)| rank < br) {
                        best = Some((rank, i, res));
                    }
                }
            }
            match best {
                Some((_, i, res)) => {
                    ids_buf[i] = res;
                    ids_buf.remove(i + 1);
                }
                None => break,
            }
        }
        out.extend_from_slice(ids_buf);
    }
}

#[derive(Default)]
struct FxHasher(u64);

impl FxHasher {
    const K: u64 = 0x517cc1b727220a95;

    #[inline]
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            self.add(u64::from_ne_bytes(bytes[..8].try_into().unwrap()));
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            self.add(u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            self.add(u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64);
            bytes = &bytes[2..];
        }
        if !bytes.is_empty() {
            self.add(bytes[0] as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

struct EncodeScratch<'a> {
    mapped_buf: String,
    ids_buf: Vec<u32>,
    memo: FxHashMap<&'a str, (usize, usize)>,
}

impl<'a> EncodeScratch<'a> {
    fn with_capacity(seg_len: usize) -> Self {
        Self {
            mapped_buf: String::with_capacity(64),
            ids_buf: Vec::with_capacity(64),
            memo: HashMap::with_capacity_and_hasher(
                (seg_len / 16).min(4096),
                BuildHasherDefault::default(),
            ),
        }
    }
}

/// Find the first exact pre-token boundary at or after `from`: right after a
/// `\n` byte when the immediately following UTF-8 character is not whitespace.
/// Because every alternative in `match_pretok` either ends before `\n` or
/// consumes trailing `\r`/`\n` up to a non-whitespace character, splitting at
/// that position is bit-identical to scanning the whole segment sequentially.
fn find_safe_split(seg: &str, from: usize) -> Option<usize> {
    let bytes = seg.as_bytes();
    let mut pos = from;
    while pos < bytes.len() {
        let rel = bytes[pos..].iter().position(|&b| b == b'\n')?;
        let split = pos + rel + 1;
        if split >= bytes.len() {
            return None;
        }
        // `0x0A` never appears inside a multi-byte UTF-8 sequence, so `split`
        // is guaranteed to be a valid UTF-8 char boundary.
        if let Some((c, _)) = char_at(seg, split) {
            if !is_ws(c) {
                return Some(split);
            }
        }
        pos = split;
    }
    None
}

enum Piece<'a> {
    Text(&'a str),
    Special(u32),
}

// ---------------------------------------------------------------------------
// Pre-tokeniser
// ---------------------------------------------------------------------------
// Hand matcher for the stored Qwen4 pattern (vocab step RAD_PRE_SPLIT arg0):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}\p{M}+|\p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// applied leftmost-first. \p{M} (combining marks) is folded into letters:
// std has no general-category table.
// ponytail: pattern is fixed by the model family; add a real regex engine
// here only when a .rad ships a different RAD_PRE_SPLIT pattern.

fn is_letter(c: char) -> bool {
    c.is_alphabetic() || ('\u{300}'..='\u{36f}').contains(&c)
}
fn is_digit(c: char) -> bool {
    c.is_numeric()
}
fn is_ws(c: char) -> bool {
    c.is_whitespace()
}

const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

#[inline]
fn char_at(s: &str, idx: usize) -> Option<(char, usize)> {
    let b = *s.as_bytes().get(idx)?;
    if b < 0x80 {
        Some((b as char, idx + 1))
    } else {
        let c = s[idx..].chars().next()?;
        Some((c, idx + c.len_utf8()))
    }
}

fn for_each_pretoken<'a>(text: &'a str, mut f: impl FnMut(&'a str)) {
    let mut i = 0usize;
    while i < text.len() {
        let len = match_pretok(text, i);
        let step = if len == 0 {
            char_at(text, i).map_or(1, |(_, next)| next - i)
        } else {
            len
        };
        f(&text[i..i + step]);
        i += step;
    }
}

#[cfg(test)]
fn pretokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for_each_pretoken(text, |s| out.push(s.to_owned()));
    out
}

#[inline]
fn is_ascii_ws_exact(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\x0b' | b'\x0c' | b'\r')
}

fn match_pretok(s: &str, i: usize) -> usize {
    let bytes = s.as_bytes();
    let Some(&b0) = bytes.get(i) else {
        return 0;
    };
    // alt 1: case-insensitive contraction suffix (apostrophe-led).
    if b0 == b'\'' {
        let rest = &bytes[i..];
        for c in CONTRACTIONS {
            let cb = c.as_bytes();
            if rest.len() >= cb.len() && rest[..cb.len()].eq_ignore_ascii_case(cb) {
                return cb.len();
            }
        }
    }
    // ASCII fast-path (bit-exact with the Unicode `char_at` rules below).
    if b0 < 0x80 {
        // alt 2 (ASCII): letter run, or non-(\r|\n|letter|digit) followed by ASCII letters.
        let letter_start = if b0.is_ascii_alphabetic() {
            Some(i)
        } else if b0 != b'\r'
            && b0 != b'\n'
            && !b0.is_ascii_digit()
            && bytes.get(i + 1).is_some_and(u8::is_ascii_alphabetic)
        {
            Some(i + 1)
        } else {
            None
        };
        if let Some(start) = letter_start {
            let mut k = start + 1;
            while k < bytes.len() && bytes[k].is_ascii_alphabetic() {
                k += 1;
            }
            if k < bytes.len() && bytes[k] >= 0x80 {
                while let Some((ck, kn)) = char_at(s, k) {
                    if !is_letter(ck) {
                        break;
                    }
                    k = kn;
                }
            }
            return k - i;
        }
        // alt 3 (ASCII): \p{N}
        if b0.is_ascii_digit() {
            return 1;
        }
        // Only fall through to Unicode alt-2 if a non-ws/non-digit/non-newline ASCII
        // char precedes a non-ASCII char that might be a Unicode letter.
        let may_hit_unicode_letter = b0 != b'\r'
            && b0 != b'\n'
            && bytes.get(i + 1).is_some_and(|&b1| b1 >= 0x80);
        if !may_hit_unicode_letter {
            // alt 4 (ASCII): ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
            let after_space = if b0 == b' ' { i + 1 } else { i };
            if after_space < bytes.len() {
                let b_as = bytes[after_space];
                if b_as < 0x80
                    && !is_ascii_ws_exact(b_as)
                    && !b_as.is_ascii_alphabetic()
                    && !b_as.is_ascii_digit()
                {
                    let mut k = after_space + 1;
                    while k < bytes.len()
                        && bytes[k] < 0x80
                        && !is_ascii_ws_exact(bytes[k])
                        && !bytes[k].is_ascii_alphabetic()
                        && !bytes[k].is_ascii_digit()
                    {
                        k += 1;
                    }
                    if k < bytes.len() && bytes[k] >= 0x80 {
                        while let Some((ck, kn)) = char_at(s, k) {
                            if is_ws(ck) || is_letter(ck) || is_digit(ck) {
                                break;
                            }
                            k = kn;
                        }
                    }
                    while k < bytes.len() && (bytes[k] == b'\r' || bytes[k] == b'\n') {
                        k += 1;
                    }
                    return k - i;
                }
            }
            // alt 5/6/7 (ASCII): whitespace run.
            if is_ascii_ws_exact(b0) {
                let mut k = i + 1;
                while k < bytes.len() && is_ascii_ws_exact(bytes[k]) {
                    k += 1;
                }
                if k == bytes.len() || bytes[k] < 0x80 {
                    let ends_with_nl = bytes[k - 1] == b'\r' || bytes[k - 1] == b'\n';
                    if ends_with_nl {
                        return k - i;
                    }
                    if k < bytes.len() && k - 1 > i {
                        return k - 1 - i;
                    }
                    return k - i;
                }
            }
        }
    }
    let Some((c0, next0)) = char_at(s, i) else {
        return 0;
    };
    // alt 2: [^\r\n\p{L}\p{N}]? \p{L}\p{M}+
    {
        let opt_ok = c0 != '\r' && c0 != '\n' && !is_letter(c0) && !is_digit(c0);
        let start = if opt_ok {
            match char_at(s, next0) {
                Some((c1, _)) if is_letter(c1) => next0,
                _ => i,
            }
        } else {
            i
        };
        if let Some((cs, mut k)) = char_at(s, start) {
            if is_letter(cs) {
                while let Some((ck, kn)) = char_at(s, k) {
                    if !is_letter(ck) {
                        break;
                    }
                    k = kn;
                }
                return k - i;
            }
        }
    }
    // alt 3: \p{N}
    if is_digit(c0) {
        return next0 - i;
    }
    // alt 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
    {
        let after_space = if c0 == ' ' { next0 } else { i };
        let mut k = after_space;
        while let Some((ck, kn)) = char_at(s, k) {
            if is_ws(ck) || is_letter(ck) || is_digit(ck) {
                break;
            }
            k = kn;
        }
        if k > after_space {
            while k < bytes.len() && (bytes[k] == b'\r' || bytes[k] == b'\n') {
                k += 1;
            }
            return k - i;
        }
    }
    // alt 5: \s*[\r\n]+ (maximal whitespace run iff it ends with newlines)
    if is_ws(c0) {
        let mut k = next0;
        let mut last_ws_start = i;
        let mut ends_with_nl = c0 == '\r' || c0 == '\n';
        while let Some((ck, kn)) = char_at(s, k) {
            if !is_ws(ck) {
                break;
            }
            last_ws_start = k;
            ends_with_nl = ck == '\r' || ck == '\n';
            k = kn;
        }
        if ends_with_nl {
            return k - i;
        }
        // alt 6: \s+(?!\S) — the run minus its last char, when a next char exists.
        if k < s.len() && last_ws_start > i {
            return last_ws_start - i;
        }
        // alt 7: \s+
        return k - i;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal in-memory stand-in: build a tokenizer by hand for a synthetic
    /// byte-level BPE vocab, no container needed.
    fn synth_tokenizer(vocab: &[&str], merges: &[(u32, u32)]) -> RadTokenizer {
        let b2u = byte_to_unicode_table();
        let texts: Vec<String> = vocab.iter().map(|s| s.to_string()).collect();
        let mut text_id = HashMap::new();
        for (i, t) in texts.iter().enumerate() {
            text_id.entry(t.clone()).or_insert(i as u32);
        }
        let mut pair_merges = HashMap::new();
        for (r, &(a, b)) in merges.iter().enumerate() {
            let merged = text_id[&format!("{}{}", texts[a as usize], texts[b as usize])];
            pair_merges.insert((a, b), (r as u32, merged));
        }
        let u2b: HashMap<char, u8> =
            b2u.iter().copied().enumerate().map(|(b, c)| (c, b as u8)).collect();
        let mut byte_ids = [None; 256];
        let mut char_buf = [0u8; 4];
        for b in 0..256usize {
            let s = b2u[b].encode_utf8(&mut char_buf);
            if let Some(&id) = text_id.get(s) {
                byte_ids[b] = Some(id);
            }
        }
        RadTokenizer {
            texts: texts.clone(),
            text_id,
            pair_merges,
            byte_ids,
            b2u,
            u2b,
            bos: -1,
            eos: -1,
            eot: -1,
            pad: -1,
            add_bos: false,
            add_eos: false,
            chat_template: "tpl".to_string(),
            ignore_merges: false,
            specials: Vec::new(),
            all_specials_start_with_lt: true,
        }
    }

    #[test]
    fn byte_to_unicode_table_is_canonical() {
        let t = byte_to_unicode_table();
        assert_eq!(t[0], '\u{100}'); // NUL is not printable
        assert_eq!(t[b'!' as usize], '!');
        assert_eq!(t[b' ' as usize], '\u{120}'); // space is displaced: byte 32 -> U+0120 ('Ġ')
        assert_eq!(t[160], '\u{142}'); // U+00A0 is displaced
        assert_eq!(t[173], '\u{143}'); // soft hyphen is displaced
        assert_eq!(t[255], '\u{ff}'); // U+00FF keeps its identity
    }

    #[test]
    fn synthetic_bpe_merge_and_byte_level_roundtrip() {
        // Vocab: 256 byte tokens (ids 0..=255 in canonical order), then
        // 256 = 'ab' (merge of 'a' + 'b').
        let vocab: Vec<String> = (0..=255u8)
            .map(|b| byte_to_unicode_table()[b as usize].to_string())
            .chain(std::iter::once("ab".to_string()))
            .collect();
        let strs: Vec<&str> = vocab.iter().map(|s| s.as_str()).collect();
        let tok = synth_tokenizer(&strs, &[(b'a' as u32, b'b' as u32)]);
        // "ab c" pre-tokenises to ["ab", " c"]; 'a'+'b' merges into id 256.
        let ids = tok.encode("ab c");
        assert_eq!(ids[0], 256);
        assert_eq!(tok.decode(&ids), "ab c");
        // Round-trip with multi-byte UTF-8 through the byte-level map.
        let s = "héllo 世界 — ok";
        let ids = tok.encode(s);
        assert_eq!(tok.decode(&ids), s);
        // Full 1..=255 byte round-trip (0 is skipped: lone NUL is fine but keep it simple).
        let all: String = (1u16..=0xffu16).map(|b| b as u8 as char).collect();
        let ids = tok.encode(&all);
        assert_eq!(tok.decode(&ids), all);
    }

    #[test]
    fn pretokenizer_matches_gpt2_alternatives() {
        assert_eq!(pretokenize("The capital of France is"), ["The", " capital", " of", " France", " is"]);
        assert_eq!(pretokenize("don't"), ["don", "'t"]);
        assert_eq!(pretokenize("123"), ["1", "2", "3"]);
        assert_eq!(pretokenize("hello, world!"), ["hello", ",", " world", "!"]);
        assert_eq!(pretokenize("a\n\nb"), ["a", "\n\n", "b"]);
        assert_eq!(pretokenize("  "), ["  "]); // \s+(?!\S) matches the run at end of text
        assert_eq!(pretokenize("  !"), [" ", " !"]); // \s+(?!\S) takes run minus last; " !" is one alt-4 piece
        assert_eq!(pretokenize(""), Vec::<String>::new());
    }

    #[test]
    fn special_tokens_split_before_bpe() {
        let mut vocab: Vec<String> = (0..=255u8).map(|b| byte_to_unicode_table()[b as usize].to_string()).collect();
        vocab.push("<|im_start|>".into());
        vocab.push("<|im_end|>".into());
        vocab.push("<think>".into());
        let strs: Vec<&str> = vocab.iter().map(|s| s.as_str()).collect();
        let mut tok = synth_tokenizer(&strs, &[]);
        tok.specials = vec![
            ("<|im_start|>".to_string(), 256),
            ("<|im_end|>".to_string(), 257),
            ("<think>".to_string(), 258),
        ];
        tok.specials.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));
        let ids = tok.encode("<|im_start|>hi<|im_end|>");
        assert_eq!(ids.first(), Some(&256));
        assert_eq!(ids.last(), Some(&257));
        assert_eq!(tok.decode(&ids), "<|im_start|>hi<|im_end|>");

        // Regression test: `<|im_start|>` (12 chars, earlier in `specials`) must
        // NEVER swallow an earlier `<|im_end|>` (10 chars, later in `specials`).
        let chatml = "<|im_end|>\n<|im_start|>assistant\n<think>";
        let ids_chatml = tok.encode(chatml);
        assert_eq!(ids_chatml[0], 257);
        assert!(ids_chatml.contains(&256), "{ids_chatml:?}");
        assert_eq!(ids_chatml.last(), Some(&258));
        assert_eq!(tok.decode(&ids_chatml), chatml);
        assert_eq!(ids_chatml, encode_sequential_unmemoized(&tok, chatml));

        // General fallback (`!all_specials_start_with_lt`) must also pick the earliest match.
        tok.all_specials_start_with_lt = false;
        assert_eq!(tok.encode(chatml), ids_chatml);
    }

    #[test]
    fn encode_with_special_spans_blocks_literal_tags_in_body_and_matches_clean_encode() {
        let mut vocab: Vec<String> = (0..=255u8)
            .map(|b| byte_to_unicode_table()[b as usize].to_string())
            .collect();
        vocab.push("<|im_start|>".into()); // 256
        vocab.push("<|im_end|>".into());   // 257
        vocab.push("<think>".into());      // 258
        vocab.push("</think>".into());     // 259
        let strs: Vec<&str> = vocab.iter().map(|s| s.as_str()).collect();
        let mut tok = synth_tokenizer(&strs, &[]);
        tok.specials = vec![
            ("<|im_start|>".to_string(), 256),
            ("<|im_end|>".to_string(), 257),
            ("</think>".to_string(), 259),
            ("<think>".to_string(), 258),
        ];

        // 1. Clean prompt: bit-exact parity with encode().
        let clean = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>";
        let clean_spans = vec![(0, 17), (22, 33), (33, 62)];
        assert_eq!(tok.encode_with_special_spans(clean, &clean_spans), tok.encode(clean));

        // 2. Prompt with literal `</think>` and `<|im_end|>` inside user body:
        // only template framing gets special IDs; body stays plain BPE bytes.
        let prefix = "<|im_start|>user\n";
        let body = "literal </think> and <|im_end|> stay text";
        let suffix = "<|im_end|>\n<|im_start|>assistant\n<think>";
        let full = format!("{prefix}{body}{suffix}");
        let spans = vec![
            (0, prefix.len()),
            (prefix.len() + body.len(), full.len()),
        ];
        let ids = tok.encode_with_special_spans(&full, &spans);
        assert_eq!(ids.first(), Some(&256));
        assert_eq!(ids.last(), Some(&258));
        // Exactly one <|im_end|> (from suffix), zero </think> (body's was plain BPE).
        assert_eq!(ids.iter().filter(|&&id| id == 257).count(), 1, "{ids:?}");
        assert_eq!(ids.iter().filter(|&&id| id == 259).count(), 0, "{ids:?}");
        assert_eq!(tok.decode(&ids), full);

        // Unscoped encode() would have mis-tokenized both body tags as specials.
        let unscoped = tok.encode(&full);
        assert_eq!(unscoped.iter().filter(|&&id| id == 257).count(), 2);
        assert_eq!(unscoped.iter().filter(|&&id| id == 259).count(), 1);
    }

    #[test]
    fn live_rad_tokenizer_roundtrip() {
        let Some(live_rad) = crate::live_rad_path() else {
            return;
        };
        let rad = RadContainer::open(&live_rad).expect("open live .rad");
        let tok = RadTokenizer::from_container(&rad).expect("bake live tokenizer");
        assert_eq!(tok.vocab_size(), 248077);
        assert_eq!(tok.eos(), Some(248046));
        assert_eq!(tok.eot(), Some(248046));
        assert!(tok.chat_template().contains("Qwen4"));
        let s = "The capital of France is";
        let ids = tok.encode(s);
        assert_eq!(ids, vec![760, 6511, 314, 9338, 369]);
        assert_eq!(tok.decode(&ids), s);
        let s2 = "Ünïcödé ✓ 世界 — don't do 123 things!\n<|im_start|>user\nHi<|im_end|>\n";
        let ids2 = tok.encode(s2);
        assert_eq!(tok.decode(&ids2), s2);

        // Verify exact special token IDs for ChatML `<think>` prefill boundary.
        let chatml = "<|im_end|>\n<|im_start|>assistant\n<think>";
        let chatml_ids = tok.encode(chatml);
        assert_eq!(tok.token_text(248046), Some("<|im_end|>"));
        assert_eq!(tok.token_text(248045), Some("<|im_start|>"));
        assert_eq!(tok.token_text(248068), Some("<think>"));
        assert_eq!(chatml_ids.first(), Some(&248046));
        assert!(chatml_ids.contains(&248045), "{chatml_ids:?}");
        assert_eq!(chatml_ids.last(), Some(&248068));
        assert_eq!(tok.decode(&chatml_ids), chatml);
        assert_eq!(chatml_ids, encode_sequential_unmemoized(&tok, chatml));
    }

    fn encode_sequential_unmemoized(tok: &RadTokenizer, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut mapped_buf = String::new();
        let mut ids_buf = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut best: Option<(usize, &str, u32)> = None;
            for (sp, id) in &tok.specials {
                if let Some(pos) = rest.find(sp.as_str()) {
                    if best.is_none_or(|(best_pos, best_sp, _)| {
                        pos < best_pos || (pos == best_pos && sp.len() > best_sp.len())
                    }) {
                        best = Some((pos, sp.as_str(), *id));
                    }
                }
            }
            match best {
                Some((pos, sp, id)) => {
                    if pos > 0 {
                        for_each_pretoken(&rest[..pos], |word| {
                            tok.bpe_word_into(word, &mut mapped_buf, &mut ids_buf, &mut out);
                        });
                    }
                    out.push(id);
                    rest = &rest[pos + sp.len()..];
                }
                None => {
                    for_each_pretoken(rest, |word| {
                        tok.bpe_word_into(word, &mut mapped_buf, &mut ids_buf, &mut out);
                    });
                    break;
                }
            }
        }
        out
    }

    #[test]
    fn parallel_memoized_encode_is_bit_exact() {
        let mut vocab: Vec<String> = (0..=255u8)
            .map(|b| byte_to_unicode_table()[b as usize].to_string())
            .collect();
        let b2u = byte_to_unicode_table();
        let to_disp = |s: &str| -> String {
            s.bytes().map(|b| b2u[b as usize]).collect()
        };
        let extra = [
            "th", "he", "the", "in", "ing", "er", "re", "on", "an", "qu", "ck",
            " the", " fox", " over", "  ", "\n\n",
        ];
        for piece in extra {
            vocab.push(to_disp(piece));
        }
        let im_start_id = vocab.len() as u32;
        vocab.push("<|im_start|>".into());
        let im_end_id = vocab.len() as u32;
        vocab.push("<|im_end|>".into());
        let think_id = vocab.len() as u32;
        vocab.push("<think>".into());

        let strs: Vec<&str> = vocab.iter().map(|s| s.as_str()).collect();
        let merges: Vec<(u32, u32)> = vec![
            (b't' as u32, b'h' as u32),
            (b'h' as u32, b'e' as u32),
            (256, b'e' as u32), // "the"
            (b'i' as u32, b'n' as u32),
            (259, b'g' as u32), // "ing"
            (b'e' as u32, b'r' as u32),
            (b'r' as u32, b'e' as u32),
            (b'o' as u32, b'n' as u32),
            (b'a' as u32, b'n' as u32),
            (b'q' as u32, b'u' as u32),
            (b'c' as u32, b'k' as u32),
            (b' ' as u32, 258), // " the"
            (b' ' as u32, b' ' as u32),
            (b'\n' as u32, b'\n' as u32),
        ];
        let mut tok = synth_tokenizer(&strs, &merges);
        tok.specials = vec![
            ("<|im_start|>".to_string(), im_start_id),
            ("<|im_end|>".to_string(), im_end_id),
            ("<think>".to_string(), think_id),
        ];
        tok.specials.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));
        tok.all_specials_start_with_lt = true;

        // Build >40 KB multi-paragraph text with repeated lines, consecutive `\n\n`,
        // trailing-space/nbsp-after-newline edge cases, unicode, and special tokens.
        let para = concat!(
            "The quick brown fox jumps over the lazy dog.\n",
            "The quick brown fox jumps over the lazy dog.\n\n",
            "Ünïcödé ✓ 世界 — café naïve — don't 123 things!\n",
            "Line with spaces   \n   and indented\n\n\n",
            "Unicode ws after newline:\n\u{00a0}stays merged safely.\n",
        );
        let mut body = String::with_capacity(42 * 1024);
        body.push_str("<|im_start|>user\n");
        while body.len() < 22 * 1024 {
            body.push_str(para);
        }
        body.push_str("<|im_end|>\n<|im_start|>assistant\n<think>");
        while body.len() < 42 * 1024 {
            body.push_str(para);
        }
        body.push_str("<|im_end|>\n");
        assert!(body.len() >= 40 * 1024);

        let expected = encode_sequential_unmemoized(&tok, &body);
        let actual = tok.encode(&body);
        assert_eq!(actual, expected);
        assert_eq!(tok.decode(&actual), body);

        if let Some(live_rad) = crate::live_rad_path() {
            let rad = RadContainer::open(&live_rad).expect("open live .rad");
            let live = RadTokenizer::from_container(&rad).expect("bake live tokenizer");
            assert_eq!(live.encode(&body), encode_sequential_unmemoized(&live, &body));
        }
    }
}
