//! ferrite-api — zero-HTTP binary IPC for the ferrite engine.
//!
//! Compact length-prefixed frames over Linux Unix Domain Sockets, pure
//! `std` (no async runtime, no JSON on the hot path). Protocol v1 framing
//! lives in [`protocol`]; the daemon/client transport lives in [`uds`];
//! the engine bridge ([`engine_bridge`]) wires an `FerriteEngine` into the
//! daemon's streaming `Generator` for the `ferrited` binary.

pub mod engine_bridge;
pub mod protocol;
pub mod uds;

pub use protocol::{
    EngineStats, FINISH_BAD_REQUEST, FINISH_CANCELLED, FINISH_ERROR, FINISH_LENGTH, FINISH_OK,
    FinishInfo, FrameHeader, FrameKind, MAX_PAYLOAD_LEN, ProtocolError, SamplingParams,
};
pub use uds::{
    CancelToken, FerriteClient, FerriteIpcServer, ReplyGenerator, ReplySender, StreamHandle,
};
