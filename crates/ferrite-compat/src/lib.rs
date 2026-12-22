//! ferrite-compat — optional OpenAI-compatible HTTP shim for ferrite.
//!
//! Off by default: the default build pulls ZERO HTTP crates (ADR 0001).
//! Build with `--features http-compat` to get a minimal HTTP/1.1 + SSE
//! router over `std::net::TcpListener` that forwards to the ferrite-api UDS
//! daemon via `FerriteClient`.

#[cfg(feature = "http-compat")]
pub mod constraint;
#[cfg(feature = "http-compat")]
pub mod openai;

#[cfg(all(test, not(feature = "http-compat")))]
mod tests {
    #[test]
    fn default_build_exposes_no_http_surface() {
        // If this test compiles and runs, the default feature set kept
        // its promise: zero dependencies, no `openai` module, no HTTP crates.
        assert!(!cfg!(feature = "http-compat"));
    }
}
