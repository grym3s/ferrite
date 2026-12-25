//! `ferrite-http` — the opt-in OpenAI-compatible HTTP server (Wave 4 Slice B,
//! real-BPE wiring in Wave 15 Slice C).
//!
//! Serves `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`
//! and `/metrics` over `ferrite-compat`'s HTTP/1.1 + SSE shim, forwarding every
//! generation to the `ferrited` IPC daemon through its Unix Domain Socket
//! (`FerriteClient`). Built only with `--features http-compat`: the default
//! workspace build keeps zero HTTP dependencies (ADR 0001).
//!
//! Usage:
//!   ferrite-http [--socket <uds_path>] [--listen <addr>] [--model-name <str>]
//!            [--model-aliases <csv>] [--model <rad_path>]
//!
//! With `--model <rad_path>` the server loads the real Qwen4 BPE tokenizer
//! from the `.rad` container (read-only host mmap, no GPU) and speaks ChatML;
//! without it the legacy byte-fallback mock tokenizer stays in effect.
//! `--model-aliases` (default `Qwen4,Qwen4-35B-A3B,Qwen3.8,Qwen3.6,default`)
//! advertises extra model ids on `/v1/models` and accepts them in
//! `/v1/chat/completions` (Wave 78C; OpenAI-compatible serving).
//!
//! Default listen address `127.0.0.1:8014` (`scripts/serve.sh` passes `--listen 127.0.0.1:8012` via `FERRITE_PORT`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use ferrite_compat::openai::{self, CompatServer};
use ferrite_weights::{RadContainer, RadTokenizer};

/// Default daemon UDS path (matches `ferrited`'s default).
const DEFAULT_SOCKET: &str = "/tmp/ferrited.sock";
/// Default HTTP listen address (`scripts/serve.sh` overrides via `--listen`).
const DEFAULT_LISTEN: &str = "127.0.0.1:8014";
/// Default model id advertised on `/v1/models`.
const DEFAULT_MODEL_NAME: &str = "qwen4-35b-a3b-uncensored";
/// Default comma-separated model aliases advertised on `/v1/models` and
/// accepted in `/v1/chat/completions` (Wave 78C; OpenAI-compatible serving).
const DEFAULT_MODEL_ALIASES: &str = openai::DEFAULT_MODEL_ALIASES;

/// Parsed command line.
struct Args {
    socket: String,
    listen: String,
    model_name: String,
    model_aliases: Vec<String>,
    model_rad: Option<String>,
}

fn usage() -> String {
    format!(
        "usage: ferrite-http [--socket <uds_path>] [--listen <addr>] [--model-name <str>] [--model-aliases <csv>] [--model <rad_path>]\n\
         \x20 --socket <path>      ferrited UDS path (default {DEFAULT_SOCKET})\n\
         \x20 --listen <addr>      HTTP listen address (default {DEFAULT_LISTEN})\n\
         \x20 --model-name <id>    model id for /v1/models (default {DEFAULT_MODEL_NAME})\n\
         \x20 --model-aliases <csv> comma-separated alias ids advertised on\n\
         \x20                      /v1/models and accepted in chat requests\n\
         \x20                      (default {DEFAULT_MODEL_ALIASES})\n\
         \x20 --model <rad_path>   .rad container: load the real Qwen4 BPE tokenizer\n\
         \x20                      (default: byte-fallback mock tokenizer)"
    )
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut socket = DEFAULT_SOCKET.to_string();
    let mut listen = DEFAULT_LISTEN.to_string();
    let mut model_name = DEFAULT_MODEL_NAME.to_string();
    let mut model_aliases = openai::parse_model_aliases(DEFAULT_MODEL_ALIASES);
    let mut model_rad: Option<String> = None;

    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--socket" => {
                i += 1;
                let v = argv.get(i).ok_or("--socket needs a path")?;
                socket = v.clone();
            }
            "--listen" => {
                i += 1;
                let v = argv.get(i).ok_or("--listen needs an address")?;
                listen = v.clone();
            }
            "--model-name" => {
                i += 1;
                let v = argv.get(i).ok_or("--model-name needs an id")?;
                model_name = v.clone();
            }
            "--model-aliases" => {
                i += 1;
                let v = argv.get(i).ok_or("--model-aliases needs a csv list")?;
                model_aliases = openai::parse_model_aliases(v);
            }
            "--model" => {
                i += 1;
                let v = argv.get(i).ok_or("--model needs a .rad path")?;
                model_rad = Some(v.clone());
            }
            "--help" | "-h" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}\n{}", usage())),
        }
        i += 1;
    }
    Ok(Args { socket, listen, model_name, model_aliases, model_rad })
}

/// SIGINT/SIGTERM doorbell (same pattern as `ferrited`).
static STOPPING: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: libc::c_int) {
    STOPPING.store(true, Ordering::Relaxed);
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_args(&argv) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };

    // Optional real Qwen4 BPE: read-only mmap of the .rad container, CPU only.
    let tokenizer = match &args.model_rad {
        Some(path) => {
            let rad = match RadContainer::open(path) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("ferrite-http: open {path} failed: {e}");
                    std::process::exit(1);
                }
            };
            match RadTokenizer::from_container(&rad) {
                Ok(t) => {
                    println!("tokenizer: vocab {} from {path}", t.vocab_size());
                    Some(Arc::new(t))
                }
                Err(e) => {
                    eprintln!("ferrite-http: tokenizer from {path} failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        None => None,
    };

    let server = match CompatServer::bind_with_aliases(
        &args.listen,
        &args.socket,
        &args.model_name,
        tokenizer,
        Some(&args.model_aliases),
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ferrite-http: bind {} (ipc {}) failed: {e}", args.listen, args.socket);
            std::process::exit(1);
        }
    };
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }

    eprintln!(
        "ferrite-http: listening on {} (ipc {}, model {}, aliases {}, tokenizer {}, max_conns {})",
        args.listen,
        args.socket,
        args.model_name,
        args.model_aliases.join(","),
        if args.model_rad.is_some() { "rad-bpe" } else { "byte-fallback" },
        openai::max_http_conns()
    );
    while !STOPPING.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    eprintln!("ferrite-http: shutting down");
    server.shutdown();
}
