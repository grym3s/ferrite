//! Binary wire framing for the ferrite local IPC protocol v1.
//!
//! Every message is a fixed 20-byte little-endian `FrameHeader` followed by
//! `payload_len` payload bytes. No JSON, no serde on the hot path: all
//! integers are native-endian-agnostic LE encodings via `to_le_bytes`.

use std::io::{Read, Write};

use thiserror::Error;

/// Frame magic: bytes `I D 4 R` (LE value `0x5234_4449`).
pub const MAGIC: u32 = 0x5234_4449;
/// Protocol version this crate speaks.
pub const VERSION: u16 = 1;
/// Size of the fixed frame header in bytes.
pub const HEADER_LEN: usize = 20;
/// Payloads larger than this are rejected before allocation (16 MiB).
pub const MAX_PAYLOAD_LEN: u32 = 16 * 1024 * 1024;

/// `Finish` frame status codes.
pub const FINISH_OK: u8 = 0;
pub const FINISH_CANCELLED: u8 = 1;
pub const FINISH_LENGTH: u8 = 2;
pub const FINISH_BAD_REQUEST: u8 = 3;
pub const FINISH_ERROR: u8 = 4;

/// Decoded `FrameKind::Finish` payload (`status` + `sent` token count + optional UTF-8 `detail`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinishInfo {
    pub status: u8,
    pub sent: u32,
    pub detail: String,
}

/// Frame kinds for protocol v1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum FrameKind {
    /// Client liveness probe (empty payload).
    Ping = 1,
    /// Server answer to `Ping` (empty payload, same `seq_id`).
    Pong = 2,
    /// Generation request: `u32 count` + `count` LE `u32` token ids.
    SubmitTokens = 3,
    /// One generated token: single LE `u32` token id.
    TokenDelta = 4,
    /// Stream end: `u8 status` + `u32 token_count` + optional UTF-8 detail.
    Finish = 5,
    /// Stats request (empty payload) and reply (24-byte `EngineStats`).
    Stats = 6,
    /// Cancel the in-flight request named by the frame's `seq_id`.
    Cancel = 7,
    /// Generation request with 36-byte `SamplingParams` + `encode_token_request(tokens)`.
    SubmitWithParams = 8,
    /// Batch of generated tokens: `u32 count` + `count` LE `u32` token ids.
    TokenBatch = 10,
    /// Prefix-cache metadata sent once before the first token:
    /// single LE `u32` `cached_tokens` count.
    PrefillMeta = 11,
    /// Live FP8 Micro-TTT control request & reply (`TttRequest` / `TttReply`).
    TttControl = 12,
}

impl FrameKind {
    fn from_u16(v: u16) -> Result<Self, ProtocolError> {
        match v {
            1 => Ok(FrameKind::Ping),
            2 => Ok(FrameKind::Pong),
            3 => Ok(FrameKind::SubmitTokens),
            4 => Ok(FrameKind::TokenDelta),
            5 => Ok(FrameKind::Finish),
            6 => Ok(FrameKind::Stats),
            7 => Ok(FrameKind::Cancel),
            8 => Ok(FrameKind::SubmitWithParams),
            10 => Ok(FrameKind::TokenBatch),
            11 => Ok(FrameKind::PrefillMeta),
            12 => Ok(FrameKind::TttControl),
            _ => Err(ProtocolError::BadKind(v)),
        }
    }
}

/// Fixed 20-byte frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub magic: u32,
    pub version: u16,
    pub kind: u16,
    pub payload_len: u32,
    pub seq_id: u64,
}

impl FrameHeader {
    pub fn new(kind: FrameKind, payload_len: u32, seq_id: u64) -> Self {
        FrameHeader { magic: MAGIC, version: VERSION, kind: kind as u16, payload_len, seq_id }
    }

    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut b = [0u8; HEADER_LEN];
        b[0..4].copy_from_slice(&self.magic.to_le_bytes());
        b[4..6].copy_from_slice(&self.version.to_le_bytes());
        b[6..8].copy_from_slice(&self.kind.to_le_bytes());
        b[8..12].copy_from_slice(&self.payload_len.to_le_bytes());
        b[12..20].copy_from_slice(&self.seq_id.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8; HEADER_LEN]) -> Result<Self, ProtocolError> {
        let header = FrameHeader {
            magic: u32::from_le_bytes(b[0..4].try_into().unwrap()),
            version: u16::from_le_bytes(b[4..6].try_into().unwrap()),
            kind: u16::from_le_bytes(b[6..8].try_into().unwrap()),
            payload_len: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            seq_id: u64::from_le_bytes(b[12..20].try_into().unwrap()),
        };
        if header.magic != MAGIC {
            return Err(ProtocolError::BadMagic(header.magic));
        }
        if header.version != VERSION {
            return Err(ProtocolError::BadVersion(header.version));
        }
        if header.payload_len > MAX_PAYLOAD_LEN {
            return Err(ProtocolError::PayloadTooLarge(header.payload_len));
        }
        FrameKind::from_u16(header.kind)?;
        Ok(header)
    }

    pub fn kind(&self) -> Result<FrameKind, ProtocolError> {
        FrameKind::from_u16(self.kind)
    }
}

/// Engine counters returned by a `Stats` reply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineStats {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

impl EngineStats {
    pub fn encode(&self) -> [u8; 24] {
        let mut b = [0u8; 24];
        b[0..8].copy_from_slice(&self.requests.to_le_bytes());
        b[8..16].copy_from_slice(&self.prompt_tokens.to_le_bytes());
        b[16..24].copy_from_slice(&self.completion_tokens.to_le_bytes());
        b
    }

    pub fn decode(p: &[u8]) -> Result<Self, ProtocolError> {
        if p.len() != 24 {
            return Err(ProtocolError::BadPayload("stats"));
        }
        Ok(EngineStats {
            requests: u64::from_le_bytes(p[0..8].try_into().unwrap()),
            prompt_tokens: u64::from_le_bytes(p[8..16].try_into().unwrap()),
            completion_tokens: u64::from_le_bytes(p[16..24].try_into().unwrap()),
        })
    }
}

/// Per-request sampling parameters and thinking token budget (44-byte LE wire encoding).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub thinking_token_budget: u32,
    pub max_tokens: u32,
    pub seed: u64,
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
            repetition_penalty: 1.0,
            thinking_token_budget: 0,
            max_tokens: 0,
            seed: 0,
        }
    }
}

impl SamplingParams {
    pub const WIRE_LEN: usize = 44;

    /// Encode into 44 little-endian bytes.
    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut b = [0u8; Self::WIRE_LEN];
        b[0..4].copy_from_slice(&self.temperature.to_le_bytes());
        b[4..8].copy_from_slice(&self.top_p.to_le_bytes());
        b[8..12].copy_from_slice(&self.top_k.to_le_bytes());
        b[12..16].copy_from_slice(&self.min_p.to_le_bytes());
        b[16..20].copy_from_slice(&self.presence_penalty.to_le_bytes());
        b[20..24].copy_from_slice(&self.frequency_penalty.to_le_bytes());
        b[24..28].copy_from_slice(&self.repetition_penalty.to_le_bytes());
        b[28..32].copy_from_slice(&self.thinking_token_budget.to_le_bytes());
        b[32..36].copy_from_slice(&self.max_tokens.to_le_bytes());
        b[36..44].copy_from_slice(&self.seed.to_le_bytes());
        b
    }

    /// Decode from a 44-byte little-endian slice.
    pub fn decode(p: &[u8]) -> ProtoResult<Self> {
        if p.len() != Self::WIRE_LEN {
            return Err(ProtocolError::BadPayload("sampling_params"));
        }
        Ok(Self {
            temperature: f32::from_le_bytes(p[0..4].try_into().unwrap()),
            top_p: f32::from_le_bytes(p[4..8].try_into().unwrap()),
            top_k: u32::from_le_bytes(p[8..12].try_into().unwrap()),
            min_p: f32::from_le_bytes(p[12..16].try_into().unwrap()),
            presence_penalty: f32::from_le_bytes(p[16..20].try_into().unwrap()),
            frequency_penalty: f32::from_le_bytes(p[20..24].try_into().unwrap()),
            repetition_penalty: f32::from_le_bytes(p[24..28].try_into().unwrap()),
            thinking_token_budget: u32::from_le_bytes(p[28..32].try_into().unwrap()),
            max_tokens: u32::from_le_bytes(p[32..36].try_into().unwrap()),
            seed: u64::from_le_bytes(p[36..44].try_into().unwrap()),
        })
    }
}

#[derive(Error, Debug)]
pub enum ProtocolError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("bad frame magic 0x{0:08x}")]
    BadMagic(u32),
    #[error("unsupported protocol version {0}")]
    BadVersion(u16),
    #[error("payload too large: {0} bytes")]
    PayloadTooLarge(u32),
    #[error("unknown frame kind {0}")]
    BadKind(u16),
    #[error("malformed {0} payload")]
    BadPayload(&'static str),
}

pub type ProtoResult<T> = Result<T, ProtocolError>;

/// Write one frame (header + payload) and flush it to the peer.
pub fn write_frame(w: &mut impl Write, kind: FrameKind, seq_id: u64, payload: &[u8]) -> ProtoResult<()> {
    let h = FrameHeader::new(kind, payload.len() as u32, seq_id);
    w.write_all(&h.encode())?;
    w.write_all(payload)?;
    w.flush()?;
    Ok(())
}

/// Read one frame (header + payload) from the stream.
pub fn read_frame(r: &mut impl Read) -> ProtoResult<(FrameHeader, Vec<u8>)> {
    let mut hb = [0u8; HEADER_LEN];
    r.read_exact(&mut hb)?;
    let h = FrameHeader::decode(&hb)?;
    let mut payload = vec![0u8; h.payload_len as usize];
    r.read_exact(&mut payload)?;
    Ok((h, payload))
}

fn encode_u32_vec(tokens: &[u32]) -> Vec<u8> {
    let mut v = Vec::with_capacity(4 + 4 * tokens.len());
    v.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for t in tokens {
        v.extend_from_slice(&t.to_le_bytes());
    }
    v
}

fn decode_u32_vec_into(p: &[u8], tag: &'static str, out: &mut Vec<u32>) -> ProtoResult<()> {
    let hdr = p.get(..4).ok_or(ProtocolError::BadPayload(tag))?;
    let count = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
    let expected = count
        .checked_mul(4)
        .and_then(|n| n.checked_add(4))
        .ok_or(ProtocolError::BadPayload(tag))?;
    if p.len() != expected {
        return Err(ProtocolError::BadPayload(tag));
    }
    out.clear();
    out.reserve(count);
    for i in 0..count {
        out.push(u32::from_le_bytes(p[4 + 4 * i..8 + 4 * i].try_into().unwrap()));
    }
    Ok(())
}

/// Encode a `SubmitTokens` payload: `u32 count` + `count` LE `u32` token ids.
pub fn encode_token_request(tokens: &[u32]) -> Vec<u8> {
    encode_u32_vec(tokens)
}

/// Decode a `SubmitTokens` payload, verifying the declared count.
pub fn decode_token_request(p: &[u8]) -> ProtoResult<Vec<u32>> {
    let mut tokens = Vec::new();
    decode_u32_vec_into(p, "submit", &mut tokens)?;
    Ok(tokens)
}

/// Encode a `TokenBatch` payload: `u32 count` + `count` LE `u32` token ids.
pub fn encode_token_batch(tokens: &[u32]) -> Vec<u8> {
    encode_u32_vec(tokens)
}

/// Decode a `TokenBatch` payload into an existing buffer, verifying the declared count.
pub fn decode_token_batch_into(payload: &[u8], out: &mut Vec<u32>) -> ProtoResult<()> {
    decode_u32_vec_into(payload, "token_batch", out)
}

/// Decode a `TokenBatch` payload, verifying the declared count.
pub fn decode_token_batch(payload: &[u8]) -> Result<Vec<u32>, ProtocolError> {
    let mut tokens = Vec::new();
    decode_token_batch_into(payload, &mut tokens)?;
    Ok(tokens)
}

/// Encode a `SubmitWithParams` payload: 44-byte `SamplingParams` + `encode_token_request(tokens)`.
pub fn encode_submit_with_params(tokens: &[u32], params: SamplingParams) -> Vec<u8> {
    let tok_bytes = encode_token_request(tokens);
    let mut v = Vec::with_capacity(SamplingParams::WIRE_LEN + tok_bytes.len());
    v.extend_from_slice(&params.encode());
    v.extend_from_slice(&tok_bytes);
    v
}

/// Decode a `SubmitWithParams` payload into `(SamplingParams, tokens)`.
pub fn decode_submit_with_params(p: &[u8]) -> ProtoResult<(SamplingParams, Vec<u32>)> {
    if p.len() < SamplingParams::WIRE_LEN + 4 {
        return Err(ProtocolError::BadPayload("submit_with_params"));
    }
    let params = SamplingParams::decode(&p[..SamplingParams::WIRE_LEN])?;
    let tokens = decode_token_request(&p[SamplingParams::WIRE_LEN..])?;
    Ok((params, tokens))
}

/// Encode a `TokenDelta` payload: one LE `u32` token id.
pub fn encode_delta(token: u32) -> [u8; 4] {
    token.to_le_bytes()
}

/// Decode a `TokenDelta` payload.
pub fn decode_delta(p: &[u8]) -> ProtoResult<u32> {
    let b: [u8; 4] = p.try_into().map_err(|_| ProtocolError::BadPayload("delta"))?;
    Ok(u32::from_le_bytes(b))
}

/// Encode a `Finish` payload: `status (1 B) + sent (4 B LE u32) + detail UTF-8 bytes`.
pub fn encode_finish(status: u8, sent: u32, detail: &str) -> Vec<u8> {
    let mut v = Vec::with_capacity(5 + detail.len());
    v.push(status);
    v.extend_from_slice(&sent.to_le_bytes());
    v.extend_from_slice(detail.as_bytes());
    v
}

/// Decode a `Finish` payload (`status + sent + optional UTF-8 detail`),
/// backward-compatible with legacy 5-byte `Finish` payloads.
pub fn decode_finish(p: &[u8]) -> ProtoResult<FinishInfo> {
    if p.len() < 5 {
        return Err(ProtocolError::BadPayload("finish"));
    }
    let status = p[0];
    let sent = u32::from_le_bytes(p[1..5].try_into().unwrap());
    let detail = std::str::from_utf8(&p[5..])
        .map_err(|_| ProtocolError::BadPayload("finish"))?
        .to_string();
    Ok(FinishInfo { status, sent, detail })
}

/// Encode a `PrefillMeta` payload: single LE `u32` cached token count.
pub fn encode_prefill_meta(cached_tokens: u32) -> [u8; 4] {
    cached_tokens.to_le_bytes()
}

/// Decode a `PrefillMeta` payload.
pub fn decode_prefill_meta(p: &[u8]) -> ProtoResult<u32> {
    let b: [u8; 4] = p.try_into().map_err(|_| ProtocolError::BadPayload("prefill_meta"))?;
    Ok(u32::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip_and_layout() {
        let h = FrameHeader::new(FrameKind::SubmitTokens, 12, 0xDEAD_BEEF_CAFE_F00D);
        let b = h.encode();
        assert_eq!(b.len(), HEADER_LEN);
        assert_eq!(&b[0..4], b"ID4R"); // magic bytes, LE
        assert_eq!(u16::from_le_bytes(b[4..6].try_into().unwrap()), 1);
        assert_eq!(FrameHeader::decode(&b).unwrap(), h);
        assert_eq!(h.kind().unwrap(), FrameKind::SubmitTokens);
    }

    #[test]
    fn decode_rejects_bad_fields() {
        let mut b = FrameHeader::new(FrameKind::Ping, 0, 1).encode();
        b[0] = b'X';
        assert!(matches!(FrameHeader::decode(&b), Err(ProtocolError::BadMagic(_))));
        let mut b = FrameHeader::new(FrameKind::Ping, 0, 1).encode();
        b[4] = 9;
        assert!(matches!(FrameHeader::decode(&b), Err(ProtocolError::BadVersion(9))));
        let mut b = FrameHeader::new(FrameKind::Ping, 0, 1).encode();
        b[6] = 99;
        assert!(matches!(FrameHeader::decode(&b), Err(ProtocolError::BadKind(99))));
        let mut b = FrameHeader::new(FrameKind::Ping, 0, 1).encode();
        b[8..12].copy_from_slice(&(MAX_PAYLOAD_LEN + 1).to_le_bytes());
        assert!(matches!(FrameHeader::decode(&b), Err(ProtocolError::PayloadTooLarge(_))));
    }

    #[test]
    fn token_request_roundtrip() {
        let tokens = vec![1u32, 2, 3, u32::MAX];
        let p = encode_token_request(&tokens);
        assert_eq!(p.len(), 4 + 4 * tokens.len());
        assert_eq!(decode_token_request(&p).unwrap(), tokens);
        assert!(matches!(decode_token_request(&[4, 0, 0, 0, 1, 2]), Err(ProtocolError::BadPayload(_))));
    }

    #[test]
    fn stats_roundtrip() {
        let s = EngineStats { requests: 7, prompt_tokens: 128, completion_tokens: 64 };
        assert_eq!(EngineStats::decode(&s.encode()).unwrap(), s);
        assert!(EngineStats::decode(&[0u8; 23]).is_err());
    }

    #[test]
    fn frame_roundtrip_over_bytes() {
        let mut buf = Vec::new();
        write_frame(&mut buf, FrameKind::TokenDelta, 42, &encode_delta(7)).unwrap();
        let (h, p) = read_frame(&mut buf.as_slice()).unwrap();
        assert_eq!(h.kind().unwrap(), FrameKind::TokenDelta);
        assert_eq!(h.seq_id, 42);
        assert_eq!(decode_delta(&p).unwrap(), 7);
    }

    #[test]
    fn sampling_params_roundtrip_and_defaults() {
        let def = SamplingParams::default();
        assert_eq!(def.temperature, 0.0);
        assert_eq!(def.top_p, 1.0);
        assert_eq!(def.top_k, 0);
        assert_eq!(def.min_p, 0.0);
        assert_eq!(def.presence_penalty, 0.0);
        assert_eq!(def.frequency_penalty, 0.0);
        assert_eq!(def.repetition_penalty, 1.0);
        assert_eq!(def.thinking_token_budget, 0);
        assert_eq!(def.max_tokens, 0);
        assert_eq!(def.seed, 0);
        assert_eq!(SamplingParams::decode(&def.encode()).unwrap(), def);

        let p = SamplingParams {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.05,
            presence_penalty: 1.5,
            frequency_penalty: 0.25,
            repetition_penalty: 1.1,
            thinking_token_budget: 2048,
            max_tokens: 4096,
            seed: 0xDEAD_BEEF_CAFE_1234,
        };
        let enc = p.encode();
        assert_eq!(enc.len(), SamplingParams::WIRE_LEN);
        assert_eq!(SamplingParams::decode(&enc).unwrap(), p);
        assert!(matches!(SamplingParams::decode(&[0u8; 43]), Err(ProtocolError::BadPayload("sampling_params"))));
        assert!(matches!(SamplingParams::decode(&[0u8; 45]), Err(ProtocolError::BadPayload("sampling_params"))));
    }

    #[test]
    fn submit_with_params_roundtrip() {
        let params = SamplingParams {
            temperature: 0.6,
            top_p: 0.9,
            top_k: 20,
            min_p: 0.02,
            presence_penalty: 0.5,
            frequency_penalty: 0.15,
            repetition_penalty: 1.05,
            thinking_token_budget: 1024,
            max_tokens: 8192,
            seed: 42,
        };
        let tokens = vec![100u32, 200, 300, u32::MAX];
        let payload = encode_submit_with_params(&tokens, params);
        assert_eq!(payload.len(), SamplingParams::WIRE_LEN + 4 + 4 * tokens.len());
        let (dec_params, dec_tokens) = decode_submit_with_params(&payload).unwrap();
        assert_eq!(dec_params, params);
        assert_eq!(dec_tokens, tokens);

        let mut buf = Vec::new();
        write_frame(&mut buf, FrameKind::SubmitWithParams, 99, &payload).unwrap();
        let (hdr, frame_payload) = read_frame(&mut buf.as_slice()).unwrap();
        assert_eq!(hdr.kind().unwrap(), FrameKind::SubmitWithParams);
        assert_eq!(hdr.seq_id, 99);
        let (fp, ft) = decode_submit_with_params(&frame_payload).unwrap();
        assert_eq!(fp, params);
        assert_eq!(ft, tokens);

        assert!(matches!(decode_submit_with_params(&[0u8; 47]), Err(ProtocolError::BadPayload("submit_with_params"))));
        let mut truncated = payload.clone();
        truncated.pop();
        assert!(matches!(decode_submit_with_params(&truncated), Err(ProtocolError::BadPayload("submit"))));
    }

    #[test]
    fn token_batch_roundtrip() {
        let empty: Vec<u32> = Vec::new();
        let enc_empty = encode_token_batch(&empty);
        assert_eq!(enc_empty.len(), 4);
        assert_eq!(decode_token_batch(&enc_empty).unwrap(), empty);

        let batch = vec![10u32, 20, 30, 40, u32::MAX];
        let payload = encode_token_batch(&batch);
        assert_eq!(payload.len(), 4 + 4 * batch.len());
        assert_eq!(decode_token_batch(&payload).unwrap(), batch);

        let mut buf = Vec::new();
        write_frame(&mut buf, FrameKind::TokenBatch, 123, &payload).unwrap();
        let (hdr, frame_payload) = read_frame(&mut buf.as_slice()).unwrap();
        assert_eq!(hdr.kind().unwrap(), FrameKind::TokenBatch);
        assert_eq!(hdr.seq_id, 123);
        assert_eq!(decode_token_batch(&frame_payload).unwrap(), batch);

        assert!(matches!(
            decode_token_batch(&[0u8; 3]),
            Err(ProtocolError::BadPayload("token_batch"))
        ));
        assert!(matches!(
            decode_token_batch(&[2, 0, 0, 0, 1, 0, 0, 0]),
            Err(ProtocolError::BadPayload("token_batch"))
        ));
    }

    #[test]
    fn finish_info_roundtrip_and_backward_compat() {
        // Legacy 5-byte Finish payload (empty detail)
        let mut legacy = vec![FINISH_OK];
        legacy.extend_from_slice(&42u32.to_le_bytes());
        assert_eq!(
            decode_finish(&legacy).unwrap(),
            FinishInfo {
                status: FINISH_OK,
                sent: 42,
                detail: String::new(),
            }
        );

        for (status, sent, detail) in [
            (FINISH_OK, 128, ""),
            (FINISH_CANCELLED, 7, "client cancelled"),
            (FINISH_LENGTH, 2048, "max_tokens reached"),
            (FINISH_BAD_REQUEST, 0, "prompt token count out of range"),
            (FINISH_ERROR, 3, "kv pool overflow"),
        ] {
            let enc = encode_finish(status, sent, detail);
            assert_eq!(enc.len(), 5 + detail.len());
            let dec = decode_finish(&enc).unwrap();
            assert_eq!(
                dec,
                FinishInfo {
                    status,
                    sent,
                    detail: detail.to_string(),
                }
            );
        }

        // Truncated payload rejected
        assert!(matches!(
            decode_finish(&[0u8; 4]),
            Err(ProtocolError::BadPayload("finish"))
        ));
        // Invalid UTF-8 in detail rejected
        let bad_utf8 = [FINISH_ERROR, 0, 0, 0, 0, 0xFF, 0xFE];
        assert!(matches!(
            decode_finish(&bad_utf8),
            Err(ProtocolError::BadPayload("finish"))
        ));
    }

    #[test]
    fn prefill_meta_roundtrip_and_rejects() {
        assert_eq!(decode_prefill_meta(&encode_prefill_meta(0)).unwrap(), 0);
        assert_eq!(decode_prefill_meta(&encode_prefill_meta(70_000)).unwrap(), 70_000);
        assert_eq!(decode_prefill_meta(&encode_prefill_meta(u32::MAX)).unwrap(), u32::MAX);
        assert!(matches!(
            decode_prefill_meta(&[0u8; 3]),
            Err(ProtocolError::BadPayload("prefill_meta"))
        ));
        assert!(matches!(
            decode_prefill_meta(&[0u8; 5]),
            Err(ProtocolError::BadPayload("prefill_meta"))
        ));
        let mut buf = Vec::new();
        write_frame(&mut buf, FrameKind::PrefillMeta, 5, &encode_prefill_meta(42)).unwrap();
        let (hdr, payload) = read_frame(&mut buf.as_slice()).unwrap();
        assert_eq!(hdr.kind().unwrap(), FrameKind::PrefillMeta);
        assert_eq!(decode_prefill_meta(&payload).unwrap(), 42);
    }

    #[test]
    fn ttt_request_and_reply_roundtrip() {
        let req = TttRequest {
            action: TTT_ACTION_ADAPT,
            flags: TTT_FLAG_USE_SR | TTT_FLAG_USE_REPLAY | TTT_FLAG_SAVE_AFTER,
            epochs: 40,
            lr: 0.08,
            margin: 14.0,
            prompt_ids: vec![10, 20, 30],
            target_ids: vec![40, 50],
            path: "heretic-live.safetensors".to_string(),
        };
        let enc = req.encode();
        assert_eq!(TttRequest::decode(&enc).unwrap(), req);

        let mut buf = Vec::new();
        write_frame(&mut buf, FrameKind::TttControl, 77, &enc).unwrap();
        let (hdr, payload) = read_frame(&mut buf.as_slice()).unwrap();
        assert_eq!(hdr.kind().unwrap(), FrameKind::TttControl);
        assert_eq!(hdr.seq_id, 77);
        assert_eq!(TttRequest::decode(&payload).unwrap(), req);

        let rep = TttReply {
            ok: true,
            enabled: true,
            active: true,
            aql_resident: true,
            http_status: 200,
            rank: 16,
            hidden: 2048,
            vram_bytes: 65_600,
            scaling: 1.0,
            a_scale: 0.001,
            b_scale: 0.002,
            total_steps: 80,
            total_adaptations: 2,
            steps_run: 40,
            replay_count: 3,
            loss_before: 0.05,
            loss_after: 0.0001,
            elapsed_ms: 14.5,
            matched_before: 0,
            matched_after: 2,
            target_tokens: 2,
            target_logit_before: 1.5,
            target_logit_after: 18.2,
            top1_logit_before: 14.1,
            top1_logit_after: 18.2,
            top1_before_id: 99,
            top1_after_id: 40,
            target_first_id: 40,
            save_path: "live.safetensors".to_string(),
            error: String::new(),
        };
        assert_eq!(TttReply::decode(&rep.encode()).unwrap(), rep);
    }
}

/// `TttRequest::action` codes for `FrameKind::TttControl`.
pub const TTT_ACTION_STATUS: u8 = 0;
pub const TTT_ACTION_ADAPT: u8 = 1;
pub const TTT_ACTION_RESET: u8 = 2;
pub const TTT_ACTION_SAVE: u8 = 3;

/// `TttRequest::flags` bitmask.
pub const TTT_FLAG_SAVE_AFTER: u8 = 1 << 0;
pub const TTT_FLAG_USE_SR: u8 = 1 << 1;
pub const TTT_FLAG_USE_REPLAY: u8 = 1 << 2;

/// Pure-binary control request for live RDNA 4 stochastic FP8 Micro-TTT.
#[derive(Clone, Debug, PartialEq)]
pub struct TttRequest {
    pub action: u8,
    pub flags: u8,
    pub epochs: u16,
    pub lr: f32,
    pub margin: f32,
    pub prompt_ids: Vec<u32>,
    pub target_ids: Vec<u32>,
    pub path: String,
}

impl Default for TttRequest {
    fn default() -> Self {
        Self {
            action: TTT_ACTION_STATUS,
            flags: TTT_FLAG_USE_SR | TTT_FLAG_USE_REPLAY,
            epochs: 120,
            lr: 0.08,
            margin: 14.0,
            prompt_ids: Vec::new(),
            target_ids: Vec::new(),
            path: String::new(),
        }
    }
}

impl TttRequest {
    pub fn encode(&self) -> Vec<u8> {
        let path_bytes = self.path.as_bytes();
        let mut out = Vec::with_capacity(
            24 + self.prompt_ids.len() * 4 + self.target_ids.len() * 4 + path_bytes.len(),
        );
        out.push(self.action);
        out.push(self.flags);
        out.extend_from_slice(&self.epochs.to_le_bytes());
        out.extend_from_slice(&self.lr.to_le_bytes());
        out.extend_from_slice(&self.margin.to_le_bytes());
        out.extend_from_slice(&(self.prompt_ids.len() as u32).to_le_bytes());
        for &t in &self.prompt_ids {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out.extend_from_slice(&(self.target_ids.len() as u32).to_le_bytes());
        for &t in &self.target_ids {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out.extend_from_slice(&(path_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(path_bytes);
        out
    }

    pub fn decode(p: &[u8]) -> Result<Self, ProtocolError> {
        if p.len() < 16 {
            return Err(ProtocolError::BadPayload("ttt_request"));
        }
        let action = p[0];
        let flags = p[1];
        let epochs = u16::from_le_bytes([p[2], p[3]]);
        let lr = f32::from_le_bytes(p[4..8].try_into().unwrap());
        let margin = f32::from_le_bytes(p[8..12].try_into().unwrap());
        let mut cur = 12usize;
        let read_u32 = |buf: &[u8], off: &mut usize| -> Result<u32, ProtocolError> {
            if *off + 4 > buf.len() {
                return Err(ProtocolError::BadPayload("ttt_request"));
            }
            let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
            *off += 4;
            Ok(v)
        };
        let plen = read_u32(p, &mut cur)? as usize;
        if cur + plen.saturating_mul(4) > p.len() {
            return Err(ProtocolError::BadPayload("ttt_request"));
        }
        let mut prompt_ids = Vec::with_capacity(plen);
        for _ in 0..plen {
            prompt_ids.push(read_u32(p, &mut cur)?);
        }
        let tlen = read_u32(p, &mut cur)? as usize;
        if cur + tlen.saturating_mul(4) > p.len() {
            return Err(ProtocolError::BadPayload("ttt_request"));
        }
        let mut target_ids = Vec::with_capacity(tlen);
        for _ in 0..tlen {
            target_ids.push(read_u32(p, &mut cur)?);
        }
        let path_len = read_u32(p, &mut cur)? as usize;
        if cur + path_len != p.len() {
            return Err(ProtocolError::BadPayload("ttt_request"));
        }
        let path = std::str::from_utf8(&p[cur..cur + path_len])
            .map_err(|_| ProtocolError::BadPayload("ttt_request"))?
            .to_string();
        Ok(Self {
            action,
            flags,
            epochs,
            lr,
            margin,
            prompt_ids,
            target_ids,
            path,
        })
    }
}

/// Pure-binary control reply for live RDNA 4 stochastic FP8 Micro-TTT.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TttReply {
    pub ok: bool,
    pub enabled: bool,
    pub active: bool,
    pub aql_resident: bool,
    pub http_status: u16,
    pub rank: u16,
    pub hidden: u32,
    pub vram_bytes: u32,
    pub scaling: f32,
    pub a_scale: f32,
    pub b_scale: f32,
    pub total_steps: u64,
    pub total_adaptations: u64,
    pub steps_run: u32,
    pub replay_count: u32,
    pub loss_before: f32,
    pub loss_after: f32,
    pub elapsed_ms: f32,
    pub matched_before: u32,
    pub matched_after: u32,
    pub target_tokens: u32,
    pub target_logit_before: f32,
    pub target_logit_after: f32,
    pub top1_logit_before: f32,
    pub top1_logit_after: f32,
    pub top1_before_id: u32,
    pub top1_after_id: u32,
    pub target_first_id: u32,
    pub save_path: String,
    pub error: String,
}

impl TttReply {
    pub fn error(http_status: u16, msg: impl Into<String>) -> Self {
        Self {
            ok: false,
            http_status,
            error: msg.into(),
            ..Self::default()
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let sp = self.save_path.as_bytes();
        let er = self.error.as_bytes();
        let mut out = Vec::with_capacity(116 + sp.len() + er.len());
        out.push(u8::from(self.ok));
        out.push(u8::from(self.enabled));
        out.push(u8::from(self.active));
        out.push(u8::from(self.aql_resident));
        out.extend_from_slice(&self.http_status.to_le_bytes());
        out.extend_from_slice(&self.rank.to_le_bytes());
        out.extend_from_slice(&self.hidden.to_le_bytes());
        out.extend_from_slice(&self.vram_bytes.to_le_bytes());
        out.extend_from_slice(&self.scaling.to_le_bytes());
        out.extend_from_slice(&self.a_scale.to_le_bytes());
        out.extend_from_slice(&self.b_scale.to_le_bytes());
        out.extend_from_slice(&self.total_steps.to_le_bytes());
        out.extend_from_slice(&self.total_adaptations.to_le_bytes());
        out.extend_from_slice(&self.steps_run.to_le_bytes());
        out.extend_from_slice(&self.replay_count.to_le_bytes());
        out.extend_from_slice(&self.loss_before.to_le_bytes());
        out.extend_from_slice(&self.loss_after.to_le_bytes());
        out.extend_from_slice(&self.elapsed_ms.to_le_bytes());
        out.extend_from_slice(&self.matched_before.to_le_bytes());
        out.extend_from_slice(&self.matched_after.to_le_bytes());
        out.extend_from_slice(&self.target_tokens.to_le_bytes());
        out.extend_from_slice(&self.target_logit_before.to_le_bytes());
        out.extend_from_slice(&self.target_logit_after.to_le_bytes());
        out.extend_from_slice(&self.top1_logit_before.to_le_bytes());
        out.extend_from_slice(&self.top1_logit_after.to_le_bytes());
        out.extend_from_slice(&self.top1_before_id.to_le_bytes());
        out.extend_from_slice(&self.top1_after_id.to_le_bytes());
        out.extend_from_slice(&self.target_first_id.to_le_bytes());
        out.extend_from_slice(&(sp.len() as u32).to_le_bytes());
        out.extend_from_slice(sp);
        out.extend_from_slice(&(er.len() as u32).to_le_bytes());
        out.extend_from_slice(er);
        out
    }

    pub fn decode(p: &[u8]) -> Result<Self, ProtocolError> {
        if p.len() < 112 {
            return Err(ProtocolError::BadPayload("ttt_reply"));
        }
        let ok = p[0] != 0;
        let enabled = p[1] != 0;
        let active = p[2] != 0;
        let aql_resident = p[3] != 0;
        let http_status = u16::from_le_bytes([p[4], p[5]]);
        let rank = u16::from_le_bytes([p[6], p[7]]);
        let mut cur = 8usize;
        let r32 = |buf: &[u8], off: &mut usize| -> u32 {
            let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
            *off += 4;
            v
        };
        let r64 = |buf: &[u8], off: &mut usize| -> u64 {
            let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
            *off += 8;
            v
        };
        let rf32 = |buf: &[u8], off: &mut usize| -> f32 { f32::from_bits(r32(buf, off)) };
        let hidden = r32(p, &mut cur);
        let vram_bytes = r32(p, &mut cur);
        let scaling = rf32(p, &mut cur);
        let a_scale = rf32(p, &mut cur);
        let b_scale = rf32(p, &mut cur);
        let total_steps = r64(p, &mut cur);
        let total_adaptations = r64(p, &mut cur);
        let steps_run = r32(p, &mut cur);
        let replay_count = r32(p, &mut cur);
        let loss_before = rf32(p, &mut cur);
        let loss_after = rf32(p, &mut cur);
        let elapsed_ms = rf32(p, &mut cur);
        let matched_before = r32(p, &mut cur);
        let matched_after = r32(p, &mut cur);
        let target_tokens = r32(p, &mut cur);
        let target_logit_before = rf32(p, &mut cur);
        let target_logit_after = rf32(p, &mut cur);
        let top1_logit_before = rf32(p, &mut cur);
        let top1_logit_after = rf32(p, &mut cur);
        let top1_before_id = r32(p, &mut cur);
        let top1_after_id = r32(p, &mut cur);
        let target_first_id = r32(p, &mut cur);
        let sp_len = r32(p, &mut cur) as usize;
        if cur + sp_len + 4 > p.len() {
            return Err(ProtocolError::BadPayload("ttt_reply"));
        }
        let save_path = std::str::from_utf8(&p[cur..cur + sp_len])
            .map_err(|_| ProtocolError::BadPayload("ttt_reply"))?
            .to_string();
        cur += sp_len;
        let er_len = r32(p, &mut cur) as usize;
        if cur + er_len != p.len() {
            return Err(ProtocolError::BadPayload("ttt_reply"));
        }
        let error = std::str::from_utf8(&p[cur..cur + er_len])
            .map_err(|_| ProtocolError::BadPayload("ttt_reply"))?
            .to_string();
        Ok(Self {
            ok,
            enabled,
            active,
            aql_resident,
            http_status,
            rank,
            hidden,
            vram_bytes,
            scaling,
            a_scale,
            b_scale,
            total_steps,
            total_adaptations,
            steps_run,
            replay_count,
            loss_before,
            loss_after,
            elapsed_ms,
            matched_before,
            matched_after,
            target_tokens,
            target_logit_before,
            target_logit_after,
            top1_logit_before,
            top1_logit_after,
            top1_before_id,
            top1_after_id,
            target_first_id,
            save_path,
            error,
        })
    }
}
