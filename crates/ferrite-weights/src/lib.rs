//! Zero-copy native `.rad` v2 container reader, placement classifier,
//! bit-exact IQR-V4 (`TrellisMad` / `w4nl64a8h` / `FWHT-128`) reference math,
//! pure-Rust weight plane relayout decoders, and the host-RAM PLE N-gram table.

pub mod ple_ngram;
pub mod promote;
pub mod quant_ref;
pub mod rad;
pub mod relayout;
pub mod relayout_gpu;
pub mod tokenizer;
pub mod uploader;

pub use ple_ngram::{
    PLE_NUM_HEADS, PLE_PREFETCH_DEPTH, PLE_ROW_WIDTH, PleNgramTable, PlePrefetchQueue,
    hash_ngram_rows,
};
pub use promote::{
    Bf16SafetensorsStore, LayerCensusRow, PromoteError, PromoteSummary, census_rad_moe_vs_bf16,
    decode_fwht128_i8_bf16_matrix, decode_trellis_u4_expert_logical, f32_to_bf16_rne,
    find_affine_i8_fwht128_encoding, promote_rad_moe_layers, quantize_fwht128_i8_bf16_row,
    realign_rad_4k, relative_l2,
};
pub use quant_ref::{
    TRELLIS_MAD_A, TRELLIS_MAD_B, TRELLIS_U5_CODES_PER_STATE, TRELLIS_U5_RUN_ROWS, W4NL_CODEBOOK,
    W4NL_GLOBAL_SCALE, fwht_128_inplace, trellis_mad_decode, unpack_trellis_u5_mad_row,
    w4nl_decode_code,
};
pub use rad::{
    MappingTier, RAD_FORMAT_VER, RAD_MAGIC, RadContainer, RadDtype, RadEncPlane, RadEncoding,
    RadEntryView, RadError, RadFileEntry, RadFileHeader, RadFileKv, RadFilePlane, RadKvValue,
    RadSummary, RadVocabHeader, encoding_scheme, encoding_transform, plane_role,
};
pub use relayout::{
    decode_bf16_to_f32, decode_e4m3_to_f32, pack_i8a8h_row_ref, unpack_trellis_mad_row,
    unpack_w4nl64a8h_row,
};
pub use relayout_gpu::{
    DevicePlaneLayout, EncodingKind, PackedW4Nl64A8H, U4_CODES_PER_WORD,
    cpu_verify_packed_trellis_dot, compute_plane_offsets, pack_trellis_u4_words,
    pack_w4nl64a8h_device, repack_trellis_u4_unit_cpu, repack_trellis_u5_unit_cpu,
    w4nl64a8h_device_row,
};
pub use tokenizer::RadTokenizer;
pub use uploader::{
    MAX_STAGING_CHUNK, VRAM_ALIGN, WeightPlacement, WeightUploadPlan, chunked_read_entry,
};
// Wave 9 Slice B — encoding-aware GPU upload relayout + live .rad BF16
// token embedding lookup (appended so existing export line numbers stay stable).
pub use uploader::{
    RadTokenEmbeddingLookup, UploadTransform, UploadTransformSummary, WeightsError,
    classify_upload_transform, decode_bf16_to_f32_slice, prepare_tensor_for_device,
};
// Wave 16 Slice B — device-plane offset layout + bounded streaming upload.
pub use uploader::{DeviceTensorPlan, stream_prepared_chunks};

/// Resolve the optional live `.rad` model path from `FERRITE_MODEL_PATH` for unit
/// tests, printing a skip message and returning `None` when unset or missing.
#[cfg(test)]
pub(crate) fn live_rad_path() -> Option<std::path::PathBuf> {
    if let Some(raw) = std::env::var_os("FERRITE_MODEL_PATH") {
        if !raw.is_empty() {
            let path = std::path::PathBuf::from(raw);
            if path.exists() {
                return Some(path);
            }
        }
    }
    eprintln!("skipping live .rad test (set FERRITE_MODEL_PATH to enable)");
    None
}
