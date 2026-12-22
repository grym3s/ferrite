//! Minimal OpenAI-compatible HTTP/1.1 + SSE shim over `std::net`.
//!
//! Gated behind `--features http-compat` so the default build carries zero
//! HTTP crates (ADR 0001). One accept thread, one thread per connection,
//! no server framework. Generation is delegated to the ferrite-api UDS daemon
//! via `FerriteClient`; this module translates HTTP/JSON <-> binary frames and
//! owns tokenization: either the legacy byte fallback or the real Qwen4
//! BPE (`RadTokenizer` from a `.rad` container, Wave 15 Slice C) with
//! ChatML prompt formatting, EOS/`<|im_end|>` stop handling, OpenAI `stop`
//! strings, and incremental UTF-8-safe streaming decode.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use ferrite_api::uds::Generator;
use ferrite_api::{EngineStats, FerriteClient, SamplingParams, StreamHandle};
// Re-exported so `http-compat` consumers (and loopback tests) get the real
// tokenizer without depending on ferrite-weights directly.
pub use ferrite_weights::{RadContainer, RadTokenizer};

/// Default `max_tokens` when the client omits both `max_completion_tokens`
/// and `max_tokens` (16384 so long Qwen4 `<think>` + tool-call turns are
/// never truncated mid-thought).
pub const DEFAULT_MAX_TOKENS: usize = 16384;

/// Default maximum context length advertised on `/v1/models` (640K tokens,
/// matching `ferrited`'s `DEFAULT_SERVE_MAX_PROMPT_TOKENS` and `FERRITE_MAX_CONTEXT`).
pub const DEFAULT_MAX_CONTEXT: usize = 655_360;

fn parse_max_context(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_MAX_CONTEXT)
}

/// Resolve the advertised context length from `FERRITE_MAX_CONTEXT`, defaulting to
/// [`DEFAULT_MAX_CONTEXT`] (`655_360`).
pub fn advertised_max_context() -> usize {
    let raw = std::env::var("FERRITE_MAX_CONTEXT").ok();
    parse_max_context(raw.as_deref())
}

/// Model id advertised on `/v1/models` and echoed in completions.
pub const MODEL_ID: &str = "qwen4-35b-a3b";

/// Default model aliases advertised on `/v1/models` (Wave 78C): OpenAI-compatible
/// clients and multi-turn agents may request any of these ids and the shim
/// serves the bound model.
pub const DEFAULT_MODEL_ALIASES: &str = "Qwen4,Qwen4-35B-A3B,Qwen3.8,Qwen3.6,default";

/// Parse a comma-separated alias list into trimmed, non-empty ids.
pub fn parse_model_aliases(csv: &str) -> Vec<String> {
    csv.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

fn now_epoch() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Tokenizer backend mode for the shim (Wave 15 Slice C).
pub enum CompatTokenizer {
    /// Legacy mock contract: prompt bytes are token ids (all pre-Wave-15
    /// `bind`/`bind_with_model` mock tests depend on this behaviour).
    ByteFallback,
    /// Real Qwen4 BPE loaded from a `.rad` container: ChatML prompts,
    /// EOS/`<|im_end|>` stop tokens, and UTF-8-safe incremental decode.
    Rad {
        tok: Arc<RadTokenizer>,
        stop_ids: Vec<u32>,
    },
}

impl CompatTokenizer {
    /// Construct a `Rad` tokenizer mode, caching `rad_stop_ids` once at startup.
    pub fn rad(tok: Arc<RadTokenizer>) -> Self {
        let stop_ids = rad_stop_ids(&tok);
        Self::Rad { tok, stop_ids }
    }

    /// Cached stop token ids (`&[]` in byte-fallback mode) in O(1).
    pub fn stop_ids(&self) -> &[u32] {
        match self {
            Self::Rad { stop_ids, .. } => stop_ids,
            Self::ByteFallback => &[],
        }
    }
}

/// Per-request generation state shared between the HTTP handler and the
/// loopback IPC generator installed by [`CompatServer::install_generator`].
/// The generator records the token ids the daemon actually received (so
/// tests can prove the real BPE ran) and mirrors the finish cause.
pub struct GenState {
    /// Budget the stand-in generator honors (mirrors the request's max_tokens).
    pub max_tokens: usize,
    /// Stop token ids (EOS/EOT/`<|im_end|>`); empty in byte-fallback mode.
    pub stop_ids: Vec<u32>,
    /// EOS token appended by the stand-in generator after the replay.
    pub eos: Option<u32>,
    /// Token ids the daemon received on the last request.
    pub received: Vec<u32>,
    /// Tokens the generator emitted (excluding the stop token).
    pub generated: usize,
    /// Finish cause the generator observed: "stop" or "length".
    pub finish: &'static str,
}

impl GenState {
    fn new(max_tokens: usize, stop_ids: Vec<u32>, eos: Option<u32>) -> Self {
        Self { max_tokens, stop_ids, eos, received: Vec::new(), generated: 0, finish: "stop" }
    }
}

pub type CompatState = Arc<Mutex<GenState>>;

/// Stand-in generator for Rad mode: replay the prompt ids reversed (the
/// classic mock contract, but in real token-id space), then emit the EOS
/// token so the HTTP side exercises stop-token handling. Honors
/// `max_tokens` (finish "length") and stop ids (finish "stop").
fn replay_generator(state: CompatState) -> Generator {
    Arc::new(move |prompt: &[u32], sink: &mut dyn FnMut(u32) -> bool| {
        let (max_tokens, stop_ids, eos) = {
            let mut g = state.lock().unwrap();
            g.received = prompt.to_vec();
            g.generated = 0;
            g.finish = "stop";
            (g.max_tokens, g.stop_ids.clone(), g.eos)
        };
        let mut finish = "stop";
        let mut generated = 0usize;
        for &t in prompt.iter().rev() {
            if generated >= max_tokens {
                finish = "length";
                break;
            }
            if stop_ids.contains(&t) {
                finish = "stop";
                break;
            }
            if !sink(t) {
                finish = "stop";
                break;
            }
            generated += 1;
        }
        // Append EOS only when the replay ended naturally within budget.
        if finish == "stop" && generated < max_tokens {
            if let Some(e) = eos {
                if !stop_ids.contains(&e) {
                    sink(e);
                }
            }
        }
        let mut g = state.lock().unwrap();
        g.generated = generated;
        g.finish = finish;
    })
}

/// Byte-fallback generator: the legacy mock (reverse the prompt bytes),
/// capped at the request budget so "length" is reachable.
fn byte_reverse_generator(state: CompatState) -> Generator {
    Arc::new(move |prompt: &[u32], sink: &mut dyn FnMut(u32) -> bool| {
        let max_tokens = {
            let mut g = state.lock().unwrap();
            g.received = prompt.to_vec();
            g.generated = 0;
            g.finish = "stop";
            g.max_tokens
        };
        let mut generated = 0usize;
        let mut finish = "stop";
        for &t in prompt.iter().rev() {
            if generated >= max_tokens {
                finish = "length";
                break;
            }
            if !sink(t) {
                break;
            }
            generated += 1;
        }
        let mut g = state.lock().unwrap();
        g.generated = generated;
        g.finish = finish;
    })
}

/// HTTP shim bound to a TCP address, forwarding to an ferrite-api UDS daemon.
pub struct CompatServer {
    addr: SocketAddr,
    running: Arc<AtomicBool>,
    accept_thread: Option<thread::JoinHandle<()>>,
}

impl CompatServer {
    /// Bind serving [`MODEL_ID`] (the shim's default model id), byte fallback.
    pub fn bind(http_addr: &str, ipc_socket: impl AsRef<Path>) -> io::Result<Self> {
        Self::bind_with_model(http_addr, ipc_socket, MODEL_ID)
    }

    /// Bind serving an explicit model id (the `ferrite-http` binary's
    /// `--model-name`). The id is advertised on `/v1/models` and echoed in
    /// completions that do not name a model. Byte-fallback tokenizer.
    pub fn bind_with_model(
        http_addr: &str,
        ipc_socket: impl AsRef<Path>,
        model_name: &str,
    ) -> io::Result<Self> {
        Self::bind_with_tokenizer(http_addr, ipc_socket, model_name, None)
    }

    /// Bind with an optional real [`RadTokenizer`] (Wave 15 Slice C).
    /// `Some(tok)` enables real Qwen4 BPE + ChatML encoding of `/v1/completions`
    /// prompts and `/v1/chat/completions` messages; `None` keeps the legacy
    /// byte-fallback mock contract. Default alias list.
    pub fn bind_with_tokenizer(
        http_addr: &str,
        ipc_socket: impl AsRef<Path>,
        model_name: &str,
        tokenizer: Option<Arc<RadTokenizer>>,
    ) -> io::Result<Self> {
        Self::bind_with_aliases(http_addr, ipc_socket, model_name, tokenizer, None)
    }

    /// Bind with an explicit alias list (Wave 78C). Every alias is advertised
    /// on `/v1/models` next to `model_name`, and `/v1/chat/completions` accepts
    /// any of them as the request `model`. `None` uses
    /// [`DEFAULT_MODEL_ALIASES`]; an empty slice advertises no aliases.
    pub fn bind_with_aliases(
        http_addr: &str,
        ipc_socket: impl AsRef<Path>,
        model_name: &str,
        tokenizer: Option<Arc<RadTokenizer>>,
        aliases: Option<&[String]>,
    ) -> io::Result<Self> {
        let mode = Arc::new(match tokenizer {
            Some(t) => CompatTokenizer::rad(t),
            None => CompatTokenizer::ByteFallback,
        });
        let listener = TcpListener::bind(http_addr)?;
        let addr = listener.local_addr()?;
        let running = Arc::new(AtomicBool::new(true));
        let accept_running = running.clone();
        let accept_ipc = ipc_socket.as_ref().to_path_buf();
        let accept_model = model_name.to_string();
        let accept_aliases: Vec<String> = match aliases {
            Some(list) => list.to_vec(),
            None => parse_model_aliases(DEFAULT_MODEL_ALIASES),
        };
        let accept_requests = Arc::new(AtomicU64::new(0));
        let accept_in_flight = Arc::new(AtomicU64::new(0));
        let accept_completions = Arc::new(AtomicU64::new(0));
        let started = Instant::now();
        let started_at = now_epoch();
        let accept_thread = thread::spawn(move || {
            for stream in listener.incoming() {
                if !accept_running.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(stream) = stream else { continue };
                let ipc = accept_ipc.clone();
                let model = accept_model.clone();
                let aliases = accept_aliases.clone();
                let requests = accept_requests.clone();
                let in_flight = accept_in_flight.clone();
                let completions = accept_completions.clone();
                let mode = mode.clone();
                thread::spawn(move || {
                    let _ = handle_connection(
                        stream,
                        &ipc,
                        &model,
                        &aliases,
                        &requests,
                        &in_flight,
                        &completions,
                        started.elapsed().as_secs(),
                        started_at,
                        &mode,
                    );
                });
            }
        });
        Ok(CompatServer { addr, running, accept_thread: Some(accept_thread) })
    }

    /// Build the shim's stand-in generator + shared state for a loopback
    /// [`FerriteIpcServer::with_generator`] so the daemon replays requests in
    /// this server's tokenizer mode (Rad mode replays real token ids and
    /// appends EOS). Tests read `GenState::received` to prove the real BPE ran.
    pub fn loopback_generator(
        tokenizer: Option<&Arc<RadTokenizer>>,
        max_tokens: usize,
    ) -> (Generator, CompatState) {
        let (stop_ids, eos) = match tokenizer {
            Some(t) => (rad_stop_ids(t), t.eos()),
            None => (Vec::new(), None),
        };
        let state: CompatState = Arc::new(Mutex::new(GenState::new(max_tokens, stop_ids, eos)));
        let generator = match tokenizer {
            Some(_) => replay_generator(state.clone()),
            None => byte_reverse_generator(state.clone()),
        };
        (generator, state)
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(mut self) {
        self.running.store(false, Ordering::Relaxed);
        let _ = TcpStream::connect(self.addr);
        if let Some(t) = self.accept_thread.take() {
            let _ = t.join();
        }
    }
}

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(r: &mut BufReader<TcpStream>) -> io::Result<Option<Request>> {
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();
    let mut content_length = 0usize;
    loop {
        let mut header = String::new();
        if r.read_line(&mut header)? == 0 {
            break;
        }
        if header.trim().is_empty() {
            break;
        }
        if let Some(v) = header.to_ascii_lowercase().strip_prefix("content-length:") {
            content_length = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        r.read_exact(&mut body)?;
    }
    Ok(Some(Request { method, path, body }))
}

fn respond(w: &mut TcpStream, status: u16, reason: &str, ctype: &str, body: &[u8]) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    w.write_all(head.as_bytes())?;
    w.write_all(body)?;
    w.flush()
}

fn json_response(w: &mut TcpStream, status: u16, reason: &str, value: &Value) -> io::Result<()> {
    respond(w, status, reason, "application/json", value.to_string().as_bytes())
}

/// One SSE frame: `data: <payload>\n\n`.
pub fn sse_event(data: &str) -> String {
    format!("data: {data}\n\n")
}

/// SSE chunk for `/v1/completions` (delta carries a `token`).
pub fn completion_chunk(id: &str, created: u64, model: &str, text: &str) -> String {
    json!({
        "id": id, "object": "text_completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {"token": text}, "finish_reason": null}]
    })
    .to_string()
}

/// SSE chunk for `/v1/chat/completions` (delta carries `content`).
pub fn chat_chunk(id: &str, created: u64, model: &str, text: &str) -> String {
    json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]
    })
    .to_string()
}

/// Chunk carrying `delta.reasoning_content` (Wave 78C `` split).
pub fn reasoning_chunk(id: &str, created: u64, model: &str, text: &str) -> String {
    json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": null}]
    })
    .to_string()
}

/// Chunk carrying one completed `delta.tool_calls` entry (Wave 78C).
pub fn tool_calls_chunk(id: &str, created: u64, model: &str, call: &Value) -> String {
    json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": null}]
    })
    .to_string()
}

/// Terminal SSE chunk with the accurate `finish_reason` and `usage`, emitted
/// right before `data: [DONE]` on EVERY streaming response (Wave 77B: both
/// tokenizer modes; the object/delta shape matches the endpoint's chunk type).
pub fn finish_chunk(id: &str, created: u64, model: &str, chat: bool, finish: &str, usage: &Value) -> String {
    let object = if chat { "chat.completion.chunk" } else { "text_completion.chunk" };
    json!({
        "id": id, "object": object, "created": created, "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
        "usage": usage
    })
    .to_string()
}

fn final_json(
    id: &str,
    created: u64,
    model: &str,
    text: &str,
    reasoning: Option<&str>,
    tool_calls: Option<&Value>,
    chat: bool,
    finish: &str,
    usage: &Value,
    timings: Option<&Value>,
) -> Value {
    let mut out = if chat {
        let mut message = json!({"role": "assistant", "content": text});
        if let Some(r) = reasoning {
            message["reasoning_content"] = json!(r);
        }
        if let Some(calls) = tool_calls.filter(|c| !c.as_array().map_or(true, Vec::is_empty)) {
            message["tool_calls"] = calls.clone();
        }
        json!({
            "id": id, "object": "chat.completion", "created": created, "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage
        })
    } else {
        json!({
            "id": id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": text, "finish_reason": finish}],
            "usage": usage
        })
    };
    if let Some(t) = timings {
        out["timings"] = t.clone();
    }
    out
}

/// Shim tokenizer: prompt bytes become token ids (mock-engine contract;
/// kept for [`CompatTokenizer::ByteFallback`]).
fn tokenize(text: &str) -> Vec<u32> {
    text.bytes().map(|b| b as u32).collect()
}

fn detokenize(token: u32) -> char {
    char::from_u32(token & 0xFF).unwrap_or('\u{fffd}')
}

/// Extract one message's text content: a plain string, or OpenAI's
/// array-of-parts form (text parts joined; non-text parts ignored).
fn message_content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| match p {
                Value::String(s) => Some(s.as_str()),
                obj => obj.get("text").and_then(Value::as_str),
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn json_text_len(v: Option<&Value>) -> usize {
    match v {
        Some(Value::String(s)) => s.len(),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|p| match p {
                Value::String(s) => s.len(),
                obj => obj.get("text").and_then(Value::as_str).map_or(0, str::len),
            })
            .sum(),
        _ => 0,
    }
}

/// Real Qwen4 ChatML prompt (Wave 15 Slice C, updated Wave 87 for `<think>`
/// prefill): each `{role, content}` message becomes
/// `<|im_start|>{role}\n{content}<|im_end|>\n`, followed by the assistant
/// generation prompt `<|im_start|>assistant\n<think>`. The OpenAI `developer`
/// role maps to ChatML `system`.
pub fn format_qwen_chat_prompt(messages: &[Value]) -> String {
    let est_cap: usize = messages
        .iter()
        .map(|m| 32 + json_text_len(m.get("content")))
        .sum::<usize>()
        + 64;
    let mut out = String::with_capacity(est_cap);
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let role = if role == "developer" { "system" } else { role };
        let content = message_content_text(msg.get("content"));
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(&content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n<think>");
    out
}

/// Stop token ids for the real tokenizer: EOS, EOT, and `<|im_end|>`
/// (located by vocab scan so it stays correct across model families).
pub fn rad_stop_ids(tok: &RadTokenizer) -> Vec<u32> {
    let mut ids: Vec<u32> = [tok.eos(), tok.eot()].into_iter().flatten().collect();
    if let Some(id) = (0..tok.vocab_size() as u32).find(|&i| tok.token_text(i) == Some("<|im_end|>")) {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

/// Qwen4 `<tools>` system-block section, matching `qwen4-hardened.jinja`'s
/// `render_tools` macro: a `# Tools` preamble, one compact-JSON declaration
/// per tool inside `<tools>...</tools>`, then the `<tool_call>` format
/// instructions. A bare function dict is normalized to `{"type":
/// "function", "function": {...}}` exactly like the template.
fn render_tools_section(tools: &[Value]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        let normalized = if tool.get("type").and_then(Value::as_str) == Some("function") {
            tool.clone()
        } else if tool.get("function").is_some() {
            json!({"type": "function", "function": tool["function"]})
        } else {
            json!({"type": "function", "function": tool})
        };
        out.push_str(&normalized.to_string());
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
         {parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    out
}

/// Normalize an OpenAI `reasoning_effort` alias per `qwen4-hardened.jinja`
/// (L98–115):
/// - `"none"` / `"minimal"` / `"off"` -> `Some("off")`
/// - `"low"` -> `Some("low")`
/// - `"medium"` / `"high"` -> `Some("high")`
/// - `"max"` / `"xhigh"` -> `Some("xhigh")`
pub fn normalize_reasoning_effort(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" | "minimal" | "off" => Some("off"),
        "low" => Some("low"),
        "medium" | "high" => Some("high"),
        "max" | "xhigh" => Some("xhigh"),
        _ => None,
    }
}

/// Extract reasoning text from an assistant message's `reasoning_content` or
/// `reasoning` field (`qwen4-hardened.jinja` `render_reasoning`, L38–54).
fn render_reasoning(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                Value::String(s) => Some(s.clone()),
                Value::Object(map) => match map.get("type").and_then(Value::as_str) {
                    None | Some("text") => map.get("text").and_then(Value::as_str).map(str::to_string),
                    Some(_) => Some(Value::Object(map.clone()).to_string()),
                },
                other => Some(other.to_string()),
            })
            .collect::<Vec<_>>()
            .join("")
            .trim()
            .to_string(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string().trim().to_string(),
    }
}

/// One prior assistant `tool_calls` entry rendered in Qwen4's native XML
/// `<tool_call>\n<function=...>\n<parameter=...>\n...\n</parameter>\n</function>\n</tool_call>`
/// format (`qwen4-hardened.jinja` `render_tool_calls`, L72–93). Accepts
/// OpenAI `arguments` as either a stringified JSON object or a JSON object.
fn render_tool_call_xml(tool_call: &Value) -> String {
    let name = tool_call
        .pointer("/function/name")
        .and_then(Value::as_str)
        .or_else(|| tool_call.get("name").and_then(Value::as_str))
        .unwrap_or("");
    let raw_args = tool_call
        .pointer("/function/arguments")
        .or_else(|| tool_call.get("arguments"));
    let parsed_args: Option<Value> = match raw_args {
        Some(Value::String(s)) => {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                serde_json::from_str::<Value>(t).ok()
            }
        }
        Some(Value::Object(_)) => raw_args.cloned(),
        _ => None,
    };
    let mut out = format!("<tool_call>\n<function={name}>\n");
    if let Some(Value::Object(map)) = parsed_args {
        for (arg_name, arg_val) in map {
            out.push_str("<parameter=");
            out.push_str(&arg_name);
            out.push_str(">\n");
            match arg_val {
                Value::String(s) => out.push_str(&s),
                other => out.push_str(&other.to_string()),
            }
            out.push_str("\n</parameter>\n");
        }
    }
    out.push_str("</function>\n</tool_call>");
    out
}

fn flush_pending<'a>(
    out: &mut Vec<&'a Value>,
    pending: &mut Vec<(Option<usize>, &'a Value)>,
    unresolved: &mut bool,
) {
    if !*unresolved && pending.len() > 1 {
        pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
    }
    for (_, msg) in pending.drain(..) {
        out.push(msg);
    }
    *unresolved = false;
}

/// Sort contiguous `role: "tool"` runs to match the preceding assistant's
/// `tool_calls[].id` order when all `tool_call_id`s resolve
/// (`qwen4-hardened.jinja` L128–175); otherwise preserve input order.
fn reorder_tool_messages(messages: &[Value]) -> Vec<&Value> {
    let mut out: Vec<&Value> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, &Value)> = Vec::new();
    let mut unresolved = false;

    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        if role != "tool" {
            flush_pending(&mut out, &mut pending, &mut unresolved);
            if role == "assistant" {
                call_ids.clear();
                if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
                    for call in calls {
                        if let Some(id) = call.get("id").and_then(Value::as_str) {
                            call_ids.push(id.to_string());
                        }
                    }
                }
            }
            out.push(msg);
        } else {
            let cid = msg.get("tool_call_id").and_then(Value::as_str);
            let pos = cid.and_then(|id| call_ids.iter().position(|c| c == id));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, msg));
        }
    }
    flush_pending(&mut out, &mut pending, &mut unresolved);
    out
}

/// Resolve effective Qwen4 reasoning effort per the Qwen4 ChatML template:
/// - Explicit `reasoning_effort` normalizes (`none`/`minimal`/`off` -> `"off"`,
///   `low` -> `"low"`, `medium`/`high` -> `"high"`, `max`/`xhigh` -> `"xhigh"`);
/// - Otherwise `enable_thinking == Some(false)` -> `"off"`;
/// - Otherwise defaults to `"high"`.
pub fn resolve_qwen_effort(
    reasoning_effort: Option<&str>,
    enable_thinking: Option<bool>,
) -> &'static str {
    if let Some(eff) = reasoning_effort.and_then(normalize_reasoning_effort) {
        eff
    } else if enable_thinking == Some(false) {
        "off"
    } else {
        "high"
    }
}

/// ChatML prompt with exact Qwen4 template parity:
/// - ALWAYS emits the dedicated leading static system block first:
///   `<|im_start|>system\nReasoning effort is set to {effort}.[\n\n# Tools...]<|im_end|>\n`,
///   keeping the static tools preamble cache-hittable across independent sessions
///   even when the caller's own `system` message carries per-session metadata;
/// - renders all `messages` in order (`developer` -> `system`, contiguous `role: "tool"`
///   runs reordered by `tool_call_id`);
/// - with `preserve_thinking == false`, strips reasoning from assistant turns
///   preceding the last `user` message;
/// - appends `<|im_start|>assistant\n<think>` (or `<think></think>` when `effort == "off"`).
pub fn format_qwen_chat_prompt_with_tools_opts(
    messages: &[Value],
    tools: Option<&[Value]>,
    reasoning_effort: Option<&str>,
    enable_thinking: Option<bool>,
    preserve_thinking: bool,
) -> String {
    let effort = resolve_qwen_effort(reasoning_effort, enable_thinking);
    let tools_section = tools.filter(|t| !t.is_empty()).map(render_tools_section);

    let ordered = reorder_tool_messages(messages);
    let last_user_idx: Option<usize> = if !preserve_thinking {
        ordered
            .iter()
            .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"))
    } else {
        None
    };
    let est_cap: usize = ordered
        .iter()
        .map(|m| {
            64 + json_text_len(m.get("content"))
                + json_text_len(m.get("reasoning_content"))
                + json_text_len(m.get("reasoning"))
        })
        .sum::<usize>()
        + tools_section.as_ref().map_or(0, String::len)
        + 4096;
    let mut out = String::with_capacity(est_cap);

    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    if let Some(ref section) = tools_section {
        out.push_str("\n\n");
        out.push_str(section);
    }
    out.push_str("<|im_end|>\n");

    for (idx, msg) in ordered.into_iter().enumerate() {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let role = if role == "developer" { "system" } else { role };
        let content = message_content_text(msg.get("content"));
        if role == "tool" {
            out.push_str("<|im_start|>tool\n");
            out.push_str(&content);
            out.push_str("\n<|im_end|>\n");
            continue;
        }
        if role == "assistant" {
            let strip_reasoning = !preserve_thinking
                && last_user_idx.is_some_and(|lu| idx < lu);
            let reasoning = if strip_reasoning {
                String::new()
            } else {
                let reasoning_val = msg
                    .get("reasoning_content")
                    .filter(|v| !v.is_null())
                    .or_else(|| msg.get("reasoning").filter(|v| !v.is_null()));
                render_reasoning(reasoning_val)
            };
            out.push_str("<|im_start|>assistant\n<think>");
            out.push_str(&reasoning);
            out.push_str("</think>");
            out.push_str(content.trim());
            if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
                for call in calls {
                    out.push_str(&render_tool_call_xml(call));
                }
            }
            out.push_str("<|im_end|>\n");
            continue;
        }
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(&content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n<think>");
    if effort == "off" {
        out.push_str("</think>");
    }
    out
}

/// Convenience wrapper for [`format_qwen_chat_prompt_with_tools_opts`] with
/// default `enable_thinking = None` and `preserve_thinking = true`.
pub fn format_qwen_chat_prompt_with_tools(
    messages: &[Value],
    tools: Option<&[Value]>,
    reasoning_effort: Option<&str>,
) -> String {
    format_qwen_chat_prompt_with_tools_opts(messages, tools, reasoning_effort, None, true)
}

/// Assistant output after `` / `` splitting (Wave 78C).
#[derive(Debug, Default)]
pub struct SplitOutput {
    /// Text of the leading `` block (`None` when absent).
    pub reasoning: Option<String>,
    /// Content with `` and `` blocks removed.
    pub content: String,
    /// Parsed OpenAI `tool_calls` entries.
    pub tool_calls: Vec<Value>,
}

/// Parse ONE `` payload into an OpenAI tool_call entry. Supports both
/// formats: OpenAI JSON `{"name": "...", "arguments": {...}}` and Qwen4 XML
/// `<function=name>\n<parameter=k>\nv\n</parameter>\n</function>` (the format
/// `qwen4-hardened.jinja` teaches). Returns `None` for an unparseable block.
pub fn parse_tool_call_block(block: &str) -> Option<Value> {
    let mut trimmed = block.trim();
    if let Some(inner) = trimmed.strip_prefix("<tool_call>") {
        trimmed = inner.trim();
    }
    if let Some(inner) = trimmed.strip_suffix("</tool_call>") {
        trimmed = inner.trim();
    }
    if trimmed.is_empty() {
        return None;
    }
    // JSON form: {"name": "...", "arguments": ...}
    if trimmed.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            let name = v.get("name").and_then(Value::as_str).unwrap_or("").to_string();
            if name.is_empty() {
                return None;
            }
            let arguments = match v.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_string(),
            };
            return Some(json!({
                "type": "function",
                "function": {"name": name, "arguments": arguments}
            }));
        }
    }
    // XML form: <function=name> ... <parameter=k>value</parameter> ... </function>
    let open = trimmed.find("<function=")?;
    let name_start = open + "<function=".len();
    let name_end = trimmed[name_start..].find('>')? + name_start;
    let name = trimmed[name_start..name_end].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let body_end = trimmed.rfind("</function>").unwrap_or(trimmed.len());
    let mut args = serde_json::Map::new();
    let mut search = &trimmed[name_end + 1..body_end];
    while let Some(rel) = search.find("<parameter=") {
        let p_open = rel + "<parameter=".len();
        let Some(gt) = search[p_open..].find('>') else { break };
        let pname = search[p_open..p_open + gt].trim().to_string();
        let val_start = p_open + gt + 1;
        let Some(close) = search[val_start..].find("</parameter>") else { break };
        let raw_val = search[val_start..val_start + close].trim();
        let parsed_val = if raw_val.starts_with('[')
            || raw_val.starts_with('{')
            || raw_val == "true"
            || raw_val == "false"
            || raw_val == "null"
            || raw_val.bytes().next().is_some_and(|b| b.is_ascii_digit() || b == b'-')
        {
            serde_json::from_str::<Value>(raw_val)
                .unwrap_or_else(|_| Value::String(raw_val.to_string()))
        } else {
            Value::String(raw_val.to_string())
        };
        args.insert(pname, parsed_val);
        search = &search[val_start + close + "</parameter>".len()..];
    }
    Some(json!({
        "type": "function",
        "function": {"name": name, "arguments": Value::Object(args).to_string()}
    }))
}

/// Split assistant output into reasoning / clean content / OpenAI tool_calls:
/// a LEADING `<think>...</think>` block becomes `reasoning`, every
/// `<tool_call>...</tool_call>` block becomes a `tool_calls` entry
/// (`call_0`, `call_1`, ...), and `content` keeps everything else with the
/// tags removed.
pub fn split_assistant_output(text: &str) -> SplitOutput {
    split_assistant_output_with_prefix(text, "call_")
}

/// Split assistant output using a custom tool-call ID prefix (e.g.
/// `call_{boot:04x}_{seq:x}_` so multi-turn conversations and restarts never collide).
pub fn split_assistant_output_with_prefix(text: &str, call_prefix: &str) -> SplitOutput {
    split_assistant_output_with_prefill(text, call_prefix, false)
}

/// Split assistant output when `<think>` may already have been prefilled in
/// the prompt (`prefilled_think == true`). If `prefilled_think == true`, any
/// redundant leading `<think>` is stripped and the output is split at the
/// first `</think>` (or treated entirely as reasoning if unclosed).
pub fn split_assistant_output_with_prefill(
    text: &str,
    call_prefix: &str,
    prefilled_think: bool,
) -> SplitOutput {
    let mut out = SplitOutput::default();
    let mut rest = text;
    let think_body = if prefilled_think {
        Some(text.strip_prefix("<think>").unwrap_or(text))
    } else {
        text.strip_prefix("<think>")
    };
    if let Some(after_open) = think_body {
        match after_open.find("</think>") {
            Some(end) => {
                out.reasoning = Some(after_open[..end].to_string());
                rest = &after_open[end + "</think>".len()..];
            }
            None => {
                // Truncated stream: an unclosed think block is all reasoning.
                out.reasoning = Some(after_open.to_string());
                rest = "";
            }
        }
    }
    let mut content = String::new();
    let mut cursor = 0;
    while let Some(rel) = rest[cursor..].find("<tool_call>") {
        let open = cursor + rel;
        content.push_str(&rest[cursor..open]);
        match rest[open + "<tool_call>".len()..].find("</tool_call>") {
            Some(close) => {
                let block = &rest[open + "<tool_call>".len()..open + "<tool_call>".len() + close];
                if let Some(mut call) = parse_tool_call_block(block) {
                    if let Value::Object(map) = &mut call {
                        map.insert("id".into(), json!(format!("{call_prefix}{}", out.tool_calls.len())));
                    }
                    out.tool_calls.push(call);
                }
                cursor = open + "<tool_call>".len() + close + "</tool_call>".len();
            }
            None => {
                // Unclosed tool_call at stream end: keep it as content.
                cursor = rest.len();
            }
        }
    }
    content.push_str(&rest[cursor..]);
    out.content = content;
    out
}

/// One SSE delta produced by [`ResponseSplitter`] (Wave 78C).
#[derive(Debug)]
pub enum SplitDelta {
    /// `delta.reasoning_content` text from a `` block.
    Reasoning(String),
    /// `delta.content` text outside `` blocks.
    Content(String),
    /// One completed `` entry (already carries `call_N`).
    ToolCall(Value),
}

/// Incremental `` / `` splitter for SSE streaming.
///
/// Feed generated pieces with [`ResponseSplitter::push`]; each call returns
/// the deltas safe to emit now (partial markers are held back). [`flush`]
/// releases the tail at stream end. Non-streaming responses use the whole
/// text at once via [`split_assistant_output`].
pub struct ResponseSplitter {
    state: SplitState,
    pending: String,
    calls_emitted: usize,
    call_prefix: String,
    strip_leading_think: bool,
}

#[derive(Debug, PartialEq)]
enum SplitState {
    /// Undecided leading zone: hold until the text proves it is a ``
    /// block (-> `Think`) or not (-> `Content`).
    Start,
    /// Before/inside a `` block: looking for `
    Think,
    /// Plain content: looking for ``.
    Content,
    /// Inside one `` block: looking for ``.
    Call,
}

/// Longest suffix of `buf` that is a proper prefix of `marker` (held back
/// so a marker split across deltas never leaks; same trick as `StopSplitter`).
fn held_suffix_len(buf: &str, marker: &str) -> usize {
    if marker.is_ascii() {
        let b = buf.as_bytes();
        let m = marker.as_bytes();
        let max_k = m.len().saturating_sub(1).min(b.len());
        for k in (1..=max_k).rev() {
            if b[b.len() - k..] == m[..k] {
                return k;
            }
        }
        return 0;
    }
    let chars: Vec<char> = buf.chars().collect();
    let mchars: Vec<char> = marker.chars().collect();
    let mut best = 0usize;
    let max_k = (mchars.len().saturating_sub(1)).min(chars.len());
    for k in (1..=max_k).rev() {
        if mchars[..k] == chars[chars.len() - k..] {
            best = k;
            break;
        }
    }
    chars[chars.len() - best..].iter().map(|c| c.len_utf8()).sum()
}

impl ResponseSplitter {
    pub fn new() -> Self {
        Self::with_call_prefix("call_")
    }

    pub fn new_in_think() -> Self {
        Self::with_prefill("call_", true)
    }

    pub fn with_call_prefix(prefix: impl Into<String>) -> Self {
        Self {
            state: SplitState::Start,
            pending: String::new(),
            calls_emitted: 0,
            call_prefix: prefix.into(),
            strip_leading_think: false,
        }
    }

    /// Construct a splitter for prefilled ChatML prompts:
    /// - `in_think == true` (`<think>` prefilled): starts in `SplitState::Think`
    ///   so reasoning emits immediately on token 0 (stripping a stray leading
    ///   `<think>` only if the model still emits one).
    /// - `in_think == false` (`<think></think>` prefilled for `effort == "off"`):
    ///   starts in `SplitState::Content` so content emits immediately on token 0.
    pub fn with_prefill(prefix: impl Into<String>, in_think: bool) -> Self {
        Self {
            state: if in_think { SplitState::Think } else { SplitState::Content },
            pending: String::new(),
            calls_emitted: 0,
            call_prefix: prefix.into(),
            strip_leading_think: in_think,
        }
    }

    /// Feed one generated piece; returns the deltas safe to emit now.
    pub fn push(&mut self, piece: &str) -> Vec<SplitDelta> {
        self.pending.push_str(piece);
        let mut deltas = Vec::new();
        loop {
            if self.strip_leading_think {
                if self.pending.starts_with("<think>") {
                    self.pending.drain(.."<think>".len());
                    self.strip_leading_think = false;
                } else if self.pending.len() < "<think>".len()
                    && "<think>".starts_with(&self.pending)
                {
                    return deltas; // hold only if prefix could still complete `<think>`
                } else {
                    self.strip_leading_think = false;
                }
            }
            // Undecided leading zone: hold until the text proves whether it
            // opens a `` block or is plain content.
            if self.state == SplitState::Start {
                if let Some(pos) = self.pending.find("<think>") {
                    let head = self.pending[..pos].to_string();
                    self.pending.drain(..pos + "<think>".len());
                    if !head.is_empty() {
                        deltas.push(SplitDelta::Content(head));
                    }
                    self.state = SplitState::Think;
                    continue;
                }
                if self.pending.len() < "<think>".len() && "<think>".starts_with(&self.pending) {
                    return deltas; // hold: a split marker may still complete
                }
                self.state = SplitState::Content;
                continue; // reprocess the held text as plain content
            }
            let marker: &str = match self.state {
                SplitState::Start => unreachable!(),
                SplitState::Think => "</think>",
                SplitState::Content => "<tool_call>",
                SplitState::Call => "</tool_call>",
            };
            let Some(pos) = self.pending.find(marker) else {
                // Inside a `<tool_call>` block we must keep the ENTIRE block
                // buffered until `</tool_call>` arrives so JSON/XML parses intact.
                if self.state == SplitState::Call {
                    return deltas;
                }
                // No complete marker: release everything but a possible
                // partial marker suffix (held until the next push).
                let hold = held_suffix_len(&self.pending, marker);
                let cut = self.pending.len() - hold;
                let out = self.pending[..cut].to_string();
                self.pending.drain(..cut);
                if !out.is_empty() {
                    match self.state {
                        SplitState::Think => deltas.push(SplitDelta::Reasoning(out)),
                        SplitState::Content => deltas.push(SplitDelta::Content(out)),
                        SplitState::Call | SplitState::Start => {} // hold silently
                    }
                }
                return deltas;
            };
            // A complete marker: consume the zone head, emit, advance state.
            let head = self.pending[..pos].to_string();
            self.pending.drain(..pos + marker.len());
            match std::mem::replace(&mut self.state, SplitState::Think) {
                SplitState::Start => unreachable!(), // handled above
                SplitState::Think => {
                    if !head.is_empty() {
                        deltas.push(SplitDelta::Reasoning(head));
                    }
                    self.state = SplitState::Content;
                }
                SplitState::Content => {
                    if !head.is_empty() {
                        deltas.push(SplitDelta::Content(head));
                    }
                    self.state = SplitState::Call;
                }
                SplitState::Call => {
                    let mut call = parse_tool_call_block(&head);
                    if let Some(c) = &mut call {
                        if let Value::Object(map) = c {
                            map.insert("index".into(), json!(self.calls_emitted));
                            map.insert(
                                "id".into(),
                                json!(format!("{}{}", self.call_prefix, self.calls_emitted)),
                            );
                        }
                    }
                    if let Some(c) = call {
                        self.calls_emitted += 1;
                        deltas.push(SplitDelta::ToolCall(c));
                    }
                    self.state = SplitState::Content;
                }
            }
        }
    }

    /// End of stream: release whatever the markers never completed.
    pub fn flush(&mut self) -> Vec<SplitDelta> {
        let tail = std::mem::take(&mut self.pending);
        if tail.is_empty() {
            return Vec::new();
        }
        match self.state {
            SplitState::Think => vec![SplitDelta::Reasoning(tail)],
            SplitState::Start | SplitState::Content | SplitState::Call => vec![SplitDelta::Content(tail)],
        }
    }
}

/// Earliest byte offset of any stop string in `text`, if present.
fn find_stop_seq(text: &str, stop_seqs: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stop_seqs {
        if s.is_empty() {
            continue;
        }
        if let Some(p) = text.find(s.as_str()) {
            if best.is_none_or(|b| p < b) {
                best = Some(p);
            }
        }
    }
    best
}

/// OpenAI `stop`-string enforcement across streaming deltas. The longest
/// suffix of the pending buffer that is a proper prefix of a stop string is
/// held back (it may complete on the next delta); `flush` cuts at the first
/// complete stop string or releases the remainder.
struct StopSplitter<'a> {
    buf: String,
    stop_seqs: &'a [String],
    hit: bool,
}

impl<'a> StopSplitter<'a> {
    fn new(stop_seqs: &'a [String]) -> Self {
        Self { buf: String::new(), stop_seqs, hit: false }
    }

    fn push_text(&mut self, piece: &str) -> String {
        let mut out = String::new();
        self.push_text_into(piece, &mut out);
        out
    }

    fn push_text_into(&mut self, piece: &str, out: &mut String) {
        if self.hit {
            return;
        }
        self.buf.push_str(piece);
        if let Some(pos) = find_stop_seq(&self.buf, self.stop_seqs) {
            out.push_str(&self.buf[..pos]);
            self.buf.clear();
            self.hit = true;
            return;
        }
        let hold = self.hold_len();
        let cut = self.buf.len() - hold;
        if cut > 0 {
            out.push_str(&self.buf[..cut]);
            self.buf.drain(..cut);
        }
    }

    fn hold_len(&self) -> usize {
        if self.stop_seqs.is_empty() || self.buf.is_empty() {
            return 0;
        }
        let mut best_bytes = 0usize;
        let buf_bytes = self.buf.as_bytes();
        for s in self.stop_seqs {
            if s.is_empty() {
                continue;
            }
            if s.is_ascii() {
                let sb = s.as_bytes();
                let max_k = sb.len().min(buf_bytes.len());
                for k in (1..=max_k).rev() {
                    if k <= best_bytes {
                        break;
                    }
                    if buf_bytes[buf_bytes.len() - k..] == sb[..k] {
                        best_bytes = k;
                        break;
                    }
                }
            } else {
                for (idx, _) in self.buf.char_indices().rev() {
                    let suffix = &self.buf[idx..];
                    if suffix.len() > s.len() {
                        break;
                    }
                    if suffix.len() <= best_bytes {
                        continue;
                    }
                    if s.starts_with(suffix) {
                        best_bytes = suffix.len();
                    }
                }
            }
        }
        best_bytes
    }

    /// End of stream: `(text to emit, stop_string_hit)`. Text after a
    /// completed stop string is dropped.
    fn flush(&mut self) -> (String, bool) {
        (std::mem::take(&mut self.buf), self.hit)
    }
}

/// Incremental UTF-8-safe detokenizer across token boundaries (Rad mode).
///
/// Decodes each token directly into a byte buffer in `O(1)` per token and
/// flushes only valid UTF-8 prefixes, holding any trailing incomplete multi-byte
/// sequence (1..=3 bytes) until the next token completes it, and releasing any
/// remainder as lossy UTF-8 on `flush`. Stop strings are enforced by the inner
/// [`StopSplitter`].
struct DeltaDecoder<'a> {
    tok: &'a RadTokenizer,
    byte_buf: Vec<u8>,
    flushed_bytes: usize,
    piece_buf: String,
    stop: StopSplitter<'a>,
}

impl<'a> DeltaDecoder<'a> {
    fn new(tok: &'a RadTokenizer, stop_seqs: &'a [String]) -> Self {
        Self {
            tok,
            byte_buf: Vec::with_capacity(64),
            flushed_bytes: 0,
            piece_buf: String::with_capacity(64),
            stop: StopSplitter::new(stop_seqs),
        }
    }

    /// Feed one generated token id; returns the text safe to emit now.
    #[cfg_attr(not(test), allow(dead_code))]
    fn push(&mut self, id: u32) -> String {
        let mut out = String::new();
        self.push_into(id, &mut out);
        out
    }

    /// Feed one generated token id, appending safe-to-emit text into `out`.
    fn push_into(&mut self, id: u32, out: &mut String) {
        self.tok.decode_token_bytes(id, &mut self.byte_buf);
        self.piece_buf.clear();
        self.drain_delta_into();
        self.stop.push_text_into(&self.piece_buf, out);
    }

    /// Decode and flush valid UTF-8 bytes from `byte_buf[flushed_bytes..]` into
    /// `self.piece_buf`, holding back any incomplete trailing multi-byte sequence
    /// (`error_len() == None`).
    fn drain_delta_into(&mut self) {
        while self.flushed_bytes < self.byte_buf.len() {
            match std::str::from_utf8(&self.byte_buf[self.flushed_bytes..]) {
                Ok(valid) => {
                    self.piece_buf.push_str(valid);
                    self.flushed_bytes = self.byte_buf.len();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        // SAFETY: `from_utf8` guarantees `..valid_up_to` is valid UTF-8.
                        let valid = unsafe {
                            std::str::from_utf8_unchecked(
                                &self.byte_buf[self.flushed_bytes..self.flushed_bytes + valid_up_to],
                            )
                        };
                        self.piece_buf.push_str(valid);
                        self.flushed_bytes += valid_up_to;
                    }
                    match e.error_len() {
                        Some(err_len) => {
                            self.piece_buf.push('\u{FFFD}');
                            self.flushed_bytes += err_len;
                        }
                        None => break,
                    }
                }
            }
        }
        if self.flushed_bytes == self.byte_buf.len() {
            self.byte_buf.clear();
            self.flushed_bytes = 0;
        } else if self.flushed_bytes > 0 {
            self.byte_buf.drain(..self.flushed_bytes);
            self.flushed_bytes = 0;
        }
    }

    fn flush(&mut self) -> (String, bool) {
        // Release any still-held incomplete tail (a truncated stream can end
        // in U+FFFD — same as a full lossy decode).
        let tail = if self.flushed_bytes < self.byte_buf.len() {
            let s = String::from_utf8_lossy(&self.byte_buf[self.flushed_bytes..]).into_owned();
            self.byte_buf.clear();
            self.flushed_bytes = 0;
            s
        } else {
            String::new()
        };
        if tail.is_empty() {
            return self.stop.flush();
        }
        let mut out = self.stop.push_text(&tail);
        let (rest, hit) = self.stop.flush();
        out.push_str(&rest);
        (out, hit)
    }

    fn stopped(&self) -> bool {
        self.stop.hit
    }
}

/// Byte-fallback piece decoder: one char per token id, stop strings applied
/// with the same hold-back logic.
struct ByteDecoder<'a> {
    stop: StopSplitter<'a>,
}

impl<'a> ByteDecoder<'a> {
    fn new(stop_seqs: &'a [String]) -> Self {
        Self { stop: StopSplitter::new(stop_seqs) }
    }

    fn push_into(&mut self, id: u32, out: &mut String) {
        let mut buf = [0u8; 4];
        let piece = detokenize(id).encode_utf8(&mut buf);
        self.stop.push_text_into(piece, out);
    }

    fn flush(&mut self) -> (String, bool) {
        self.stop.flush()
    }

    fn stopped(&self) -> bool {
        self.stop.hit
    }
}

/// Collected generation result before HTTP framing.
struct GenResult {
    text: String,
    finish: &'static str,
    completion_tokens: usize,
    ttft_ms: f64,
    decode_ms: f64,
}

/// Drive one generation: pull tokens from the daemon, drop the stop token
/// (never emitted to the client), cap at `max_tokens` (finish "length" only
/// when the stream demonstrably continues), apply stop strings, and stream
/// each safe delta through `on_piece`.
fn run_generation<D: PushFlush>(
    stream: &mut StreamHandle,
    dec: &mut D,
    stop_ids: &[u32],
    max_tokens: usize,
    submit_t0: Instant,
    constraint: Option<&crate::constraint::TokenMask>,
    mut on_piece: impl FnMut(&str) -> io::Result<()>,
) -> io::Result<GenResult> {
    let mut text = String::new();
    let mut piece = String::with_capacity(64);
    let mut constrained_prefix = constraint.map(|_| Vec::new());
    let mut generated = 0usize;
    let mut finish: &'static str = "stop";
    let mut stop_seen = false;
    let mut first_tok_at: Option<Instant> = None;
    while generated < max_tokens {
        let Some(sampled) = stream.next_token().map_err(io::Error::other)? else { break };
        if first_tok_at.is_none() {
            first_tok_at = Some(Instant::now());
        }
        let token = match (constraint, constrained_prefix.as_deref()) {
            (Some(mask), Some(prefix)) => mask.select(prefix, sampled),
            _ => Some(sampled),
        };
        let Some(t) = token else { stop_seen = true; break; };
        if stop_ids.contains(&t) {
            stop_seen = true;
            break;
        }
        if let Some(prefix) = constrained_prefix.as_mut() { prefix.push(t); }
        generated += 1;
        piece.clear();
        dec.push_into(t, &mut piece);
        if !piece.is_empty() {
            text.push_str(&piece);
            on_piece(&piece)?;
        }
        if dec.stopped() {
            stop_seen = true; // stop string completed: end cleanly
            break;
        }
        if constraint.zip(constrained_prefix.as_deref()).is_some_and(|(mask, prefix)| mask.is_complete(prefix)) {
            stop_seen = true;
            break;
        }
    }
    if !stop_seen && generated >= max_tokens {
        // Budget exhausted: peek one token to tell "cut by budget" from
        // "stream ended exactly at budget".
        if let Some(t) = stream.next_token().map_err(io::Error::other)? {
            if !stop_ids.contains(&t) {
                finish = "length";
            }
        }
    }
    let done_at = Instant::now();
    let ttft_ms = first_tok_at
        .map(|t1| t1.saturating_duration_since(submit_t0).as_secs_f64() * 1000.0)
        .unwrap_or_else(|| done_at.saturating_duration_since(submit_t0).as_secs_f64() * 1000.0);
    let decode_ms = first_tok_at
        .map(|t1| done_at.saturating_duration_since(t1).as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let (rest, stop_seq_hit) = dec.flush();
    text.push_str(&rest);
    if stop_seq_hit {
        finish = "stop";
    }
    Ok(GenResult {
        text,
        finish,
        completion_tokens: generated,
        ttft_ms,
        decode_ms,
    })
}

/// Shared shape of the two decoder modes.
trait PushFlush {
    fn push_into(&mut self, id: u32, out: &mut String);
    fn flush(&mut self) -> (String, bool);
    fn stopped(&self) -> bool;
}

impl PushFlush for DeltaDecoder<'_> {
    fn push_into(&mut self, id: u32, out: &mut String) {
        DeltaDecoder::push_into(self, id, out)
    }
    fn flush(&mut self) -> (String, bool) {
        DeltaDecoder::flush(self)
    }
    fn stopped(&self) -> bool {
        DeltaDecoder::stopped(self)
    }
}

impl PushFlush for ByteDecoder<'_> {
    fn push_into(&mut self, id: u32, out: &mut String) {
        ByteDecoder::push_into(self, id, out)
    }
    fn flush(&mut self) -> (String, bool) {
        ByteDecoder::flush(self)
    }
    fn stopped(&self) -> bool {
        ByteDecoder::stopped(self)
    }
}

fn ipc_stats(path: &Path) -> Option<EngineStats> {
    FerriteClient::connect(path).ok()?.stats().ok()
}

struct InFlightGuard<'a>(&'a AtomicU64);
impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn handle_connection(
    mut sock: TcpStream,
    ipc_path: &Path,
    model_name: &str,
    aliases: &[String],
    requests: &AtomicU64,
    in_flight: &AtomicU64,
    completions: &AtomicU64,
    uptime_secs: u64,
    started_at: u64,
    mode: &Arc<CompatTokenizer>,
) -> io::Result<()> {
    sock.set_read_timeout(Some(Duration::from_secs(30)))?;
    let _ = sock.set_nodelay(true);
    let mut reader = BufReader::new(sock.try_clone()?);
    let Some(req) = read_request(&mut reader)? else { return Ok(()) };
    let seq = requests.fetch_add(1, Ordering::Relaxed) + 1;

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => json_response(
            &mut sock,
            200,
            "OK",
            &json!({"status": "ok", "service": "ferrite-compat", "version": env!("CARGO_PKG_VERSION")}),
        ),
        ("GET", "/stats") => {
            let active = in_flight.load(Ordering::Acquire);
            let total = completions.load(Ordering::Acquire);
            json_response(
                &mut sock,
                200,
                "OK",
                &json!({
                    "model": model_name,
                    "version": concat!("ferrite-", env!("CARGO_PKG_VERSION")),
                    "uptime_s": uptime_secs,
                    "started_at": started_at,
                    "in_flight": active,
                    "running": active,
                    "waiting": 0,
                    "preemptions": 0,
                    "total_requests": total,
                    "jobs": {"running": 0, "done": 0, "failed": 0},
                }),
            )
        }
        ("GET", "/v1/models") => {
            // Wave 78C: the primary model id plus every alias (deduped),
            // each a standard OpenAI model card with advertised context length.
            let max_context = advertised_max_context();
            let created = now_epoch();
            let model_card = |id: &str| {
                json!({
                    "id": id,
                    "object": "model",
                    "created": created,
                    "owned_by": "ferrite",
                    "context_length": max_context,
                    "max_model_len": max_context,
                })
            };
            let mut data = vec![model_card(model_name)];
            for alias in aliases {
                if alias != model_name && !data.iter().any(|m| m["id"] == json!(alias)) {
                    data.push(model_card(alias));
                }
            }
            json_response(&mut sock, 200, "OK", &json!({"object": "list", "data": data}))
        }
        ("GET", "/metrics") => {
            let body = match ipc_stats(ipc_path) {
                Some(s) => format!(
                    "# HELP ferrite_up IPC daemon reachable\n# TYPE ferrite_up gauge\nferrite_up 1\n\
                     # HELP ferrite_requests_total Engine requests served\n# TYPE ferrite_requests_total counter\nferrite_requests_total {}\n\
                     # HELP ferrite_prompt_tokens_total Prompt tokens processed\n# TYPE ferrite_prompt_tokens_total counter\nferrite_prompt_tokens_total {}\n\
                     # HELP ferrite_completion_tokens_total Completion tokens generated\n# TYPE ferrite_completion_tokens_total counter\nferrite_completion_tokens_total {}\n\
                     # HELP ferrite-http_requests_total HTTP requests handled by the shim\n# TYPE ferrite-http_requests_total counter\nferrite-http_requests_total {}\n\
                     # HELP ferrite_uptime_seconds Shim uptime\n# TYPE ferrite_uptime_seconds gauge\nferrite_uptime_seconds {}\n",
                    s.requests,
                    s.prompt_tokens,
                    s.completion_tokens,
                    seq,
                    uptime_secs
                ),
                None => format!(
                    "# HELP ferrite_up IPC daemon reachable\n# TYPE ferrite_up gauge\nferrite_up 0\n\
                     # HELP ferrite-http_requests_total HTTP requests handled by the shim\n# TYPE ferrite-http_requests_total counter\nferrite-http_requests_total {seq}\n"
                ),
            };
            respond(&mut sock, 200, "OK", "text/plain; version=0.0.4", body.as_bytes())
        }
        ("POST", "/v1/completions") | ("POST", "/v1/chat/completions") => {
            in_flight.fetch_add(1, Ordering::AcqRel);
            let _guard = InFlightGuard(in_flight);
            completions.fetch_add(1, Ordering::AcqRel);
            handle_completions(&mut sock, &req, ipc_path, model_name, seq, mode)
        }
        _ => json_response(&mut sock, 404, "Not Found", &json!({"error": {"message": "not found", "type": "invalid_request_error"}})),
    }
}

/// Process-startup nonce mixed into tool-call IDs so `ferrite-http` restarts
/// never collide with `call_{seq:x}_0` IDs already stored in long-running
/// conversation histories.
fn boot_nonce() -> u32 {
    static BOOT_NONCE: OnceLock<u32> = OnceLock::new();
    *BOOT_NONCE.get_or_init(|| {
        let dur = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let nanos = dur.as_nanos();
        let mixed = (nanos as u64)
            ^ ((nanos >> 64) as u64)
            ^ (dur.subsec_nanos() as u64).rotate_left(17)
            ^ (std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // SplitMix64 finalizer so consecutive restarts / matching PIDs diverge cleanly.
        let mut x = mixed;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (x ^ (x >> 31)) as u32
    })
}

fn call_prefix_for_seq(seq: u64) -> String {
    let boot = boot_nonce() & 0xFFFF_FF;
    format!("call_{boot:04x}_{seq:x}_")
}

fn body_field<'a>(body: &'a Value, key: &str) -> Option<&'a Value> {
    body.get(key)
        .filter(|v| !v.is_null())
        .or_else(|| body.get("extra_body").and_then(|eb| eb.get(key)).filter(|v| !v.is_null()))
}

fn request_constraint(body: &Value, mode: &CompatTokenizer) -> Result<Option<crate::constraint::TokenMask>, String> {
    let Some(format) = body.get("response_format") else { return Ok(None); };
    if format.get("type").and_then(Value::as_str) != Some("json_schema") {
        return Err("response_format supports only type=json_schema".into());
    }
    let schema = format.get("json_schema").and_then(|v| v.get("schema"))
        .ok_or("response_format.json_schema.schema is required")?;
    let grammar = crate::constraint::JsonSchemaGrammar::compile(schema)?;
    let alternatives = grammar.utf8_alternatives().iter().map(|bytes| {
        let text = std::str::from_utf8(bytes).map_err(|e| e.to_string())?;
        Ok(match mode {
            CompatTokenizer::Rad { tok, .. } => tok.encode(text),
            CompatTokenizer::ByteFallback => tokenize(text),
        })
    }).collect::<Result<Vec<_>, String>>()?;
    crate::constraint::TokenMask::new(alternatives).map(Some)
}

/// Process a completion request and apply an optional finite grammar mask.
fn handle_completions(
    sock: &mut TcpStream,
    req: &Request,
    ipc_path: &Path,
    model_name: &str,
    seq: u64,
    mode: &CompatTokenizer,
) -> io::Result<()> {
    let chat = req.path.contains("chat");
    let Ok(body) = serde_json::from_slice::<Value>(&req.body) else {
        return json_response(sock, 400, "Bad Request", &json!({"error": {"message": "invalid JSON body", "type": "invalid_request_error"}}));
    };
    let constraint = match request_constraint(&body, mode) {
        Ok(mask) => mask,
        Err(message) => return json_response(sock, 400, "Bad Request", &json!({"error": {"message": message, "type": "invalid_request_error"}})),
    };
    let model = body.get("model").and_then(Value::as_str).unwrap_or(model_name);
    let messages: &[Value] = body
        .get("messages")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    // Exact Qwen4 ChatML template parity: leading static system+tools block,
    // `reasoning_effort` (including `extra_body`), and
    // `chat_template_kwargs.{enable_thinking,preserve_thinking}`.
    let tools = body.get("tools").and_then(Value::as_array).map(Vec::as_slice);
    let reasoning_effort = body_field(&body, "reasoning_effort").and_then(Value::as_str);
    let chat_kwargs = body_field(&body, "chat_template_kwargs");
    let enable_thinking = chat_kwargs
        .and_then(|kw| kw.get("enable_thinking"))
        .and_then(Value::as_bool)
        .or_else(|| body_field(&body, "enable_thinking").and_then(Value::as_bool));
    let preserve_thinking = chat_kwargs
        .and_then(|kw| kw.get("preserve_thinking"))
        .and_then(Value::as_bool)
        .or_else(|| body_field(&body, "preserve_thinking").and_then(Value::as_bool))
        .unwrap_or(true);
    let effective_effort = resolve_qwen_effort(reasoning_effort, enable_thinking);
    let prompt_text = if chat {
        match mode {
            // Real BPE mode sends the model its exact Qwen4 ChatML template.
            CompatTokenizer::Rad { .. } => format_qwen_chat_prompt_with_tools_opts(
                messages,
                tools,
                reasoning_effort,
                enable_thinking,
                preserve_thinking,
            ),
            // Byte fallback keeps the legacy mock prompt (contents joined);
            // array-form content goes through the same text extractor (W77B).
            CompatTokenizer::ByteFallback => messages
                .iter()
                .map(|m| message_content_text(m.get("content")))
                .collect::<Vec<_>>()
                .join(" "),
        }
    } else {
        match body.get("prompt") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(" "),
            _ => String::new(),
        }
    };
    // `max_completion_tokens` is the current OpenAI name and supersedes
    // `max_tokens` when both are present (Wave 77B). Default is 2048
    // (Wave 79D) so Qwen4 `<think>` blocks are not truncated at 256 tokens.
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_MAX_TOKENS as u64)
        .max(1) as usize;
    let wants_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut stop_seqs: Vec<String> = match body.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => items.iter().filter_map(Value::as_str).map(String::from).collect(),
        _ => Vec::new(),
    };
    if matches!(mode, CompatTokenizer::Rad { .. }) {
        for s in ["<|im_end|>", "<|endoftext|>"] {
            if !stop_seqs.iter().any(|x| x == s) {
                stop_seqs.push(s.to_string());
            }
        }
    }
    let mut params = SamplingParams::default();
    if let Some(v) = body_field(&body, "temperature").and_then(Value::as_f64) {
        params.temperature = v as f32;
    }
    if let Some(v) = body_field(&body, "top_p").and_then(Value::as_f64) {
        params.top_p = v as f32;
    }
    if let Some(v) = body_field(&body, "top_k").and_then(Value::as_u64) {
        params.top_k = v.min(u32::MAX as u64) as u32;
    }
    if let Some(v) = body_field(&body, "min_p").and_then(Value::as_f64) {
        params.min_p = v as f32;
    }
    if let Some(v) = body_field(&body, "presence_penalty").and_then(Value::as_f64) {
        params.presence_penalty = v as f32;
    }
    if let Some(v) = body_field(&body, "thinking_token_budget").and_then(Value::as_u64) {
        params.thinking_token_budget = v.min(u32::MAX as u64) as u32;
    }
    if let Some(v) = body_field(&body, "seed").and_then(Value::as_u64) {
        params.seed = v;
    }
    params.max_tokens = max_tokens.min(u32::MAX as usize) as u32;
    if constraint.as_ref().and_then(crate::constraint::TokenMask::max_tokens).is_some_and(|need| need > max_tokens) {
        return json_response(sock, 400, "Bad Request", &json!({"error": {"message": "max_tokens is too small for the selected JSON schema", "type": "invalid_request_error"}}));
    }

    let id = format!("cmpl-{seq:08x}");
    let created = now_epoch();

    let tokens: Vec<u32> = match mode {
        CompatTokenizer::Rad { tok, .. } => tok.encode(&prompt_text),
        CompatTokenizer::ByteFallback => tokenize(&prompt_text),
    };
    let stop_ids = mode.stop_ids();

    let submit_t0 = Instant::now();
    let mut client = FerriteClient::connect(ipc_path)
        .map_err(|e| io::Error::other(format!("ipc daemon unreachable: {e}")))?;
    let mut stream = client
        .submit_with_params(&tokens, params)
        .map_err(|e| io::Error::other(format!("submit failed: {e}")))?;

    if wants_stream {
        sock.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        )?;
    }
    let rad_chat = chat && matches!(mode, CompatTokenizer::Rad { .. });
    let prefilled_think = rad_chat && effective_effort != "off" && constraint.is_none();
    let call_prefix = call_prefix_for_seq(seq);
    let mut splitter = if wants_stream && chat && constraint.is_none() {
        if rad_chat {
            Some(ResponseSplitter::with_prefill(call_prefix.as_str(), prefilled_think))
        } else {
            Some(ResponseSplitter::with_call_prefix(call_prefix.as_str()))
        }
    } else {
        None
    };
    let mut sse_buf: Vec<u8> = if wants_stream { Vec::with_capacity(256) } else { Vec::new() };
    let sse_tail = if wants_stream {
        let id_json = serde_json::to_string(&id).map_err(io::Error::other)?;
        let model_json = serde_json::to_string(model).map_err(io::Error::other)?;
        let object = if chat { "chat.completion.chunk" } else { "text_completion.chunk" };
        format!(
            r#"}},"finish_reason":null,"index":0}}],"created":{created},"id":{id_json},"model":{model_json},"object":"{object}"}}"#
        ) + "\n\n"
    } else {
        String::new()
    };
    let mut on_piece = |piece: &str| -> io::Result<()> {
        if !wants_stream {
            return Ok(());
        }
        if let Some(sp) = splitter.as_mut() {
            for delta in sp.push(piece) {
                emit_split_delta(sock, &id, created, model, &sse_tail, &mut sse_buf, delta)?;
            }
            return Ok(());
        }
        write_sse_text_field(sock, &mut sse_buf, if chat { "content" } else { "token" }, piece, &sse_tail)
    };

    let result = match mode {
        CompatTokenizer::Rad { tok, .. } => {
            let mut dec = DeltaDecoder::new(tok, if constraint.is_some() { &[] } else { &stop_seqs });
            run_generation(&mut stream, &mut dec, stop_ids, max_tokens, submit_t0, constraint.as_ref(), &mut on_piece)?
        }
        CompatTokenizer::ByteFallback => {
            let mut dec = ByteDecoder::new(if constraint.is_some() { &[] } else { &stop_seqs });
            run_generation(&mut stream, &mut dec, stop_ids, max_tokens, submit_t0, constraint.as_ref(), &mut on_piece)?
        }
    };
    let usage = json!({
        "prompt_tokens": tokens.len(),
        "completion_tokens": result.completion_tokens,
        "total_tokens": tokens.len() + result.completion_tokens,
    });
    let decode_toks = result.completion_tokens.saturating_sub(1);
    let predicted_per_second = if result.decode_ms > 0.0 && decode_toks > 0 {
        decode_toks as f64 / (result.decode_ms / 1000.0)
    } else {
        0.0
    };
    let timings = json!({
        "ttft_ms": result.ttft_ms,
        "prompt_ms": result.ttft_ms,
        "predicted_ms": result.decode_ms,
        "predicted_per_second": predicted_per_second,
        "prompt_n": tokens.len(),
        "predicted_n": result.completion_tokens,
    });

    if !wants_stream {
        // Wave 78C: split reasoning + tool calls out of the collected output;
        // a stop-finished chat response carrying tool calls finishes
        // "tool_calls" instead.
        let split = if chat && constraint.is_none() {
            split_assistant_output_with_prefill(&result.text, &call_prefix, prefilled_think)
        } else {
            SplitOutput::default()
        };
        let finish = if !split.tool_calls.is_empty() && result.finish == "stop" {
            "tool_calls"
        } else {
            result.finish
        };
        let (text, reasoning, calls) = if chat && constraint.is_none() {
            (split.content.as_str(), split.reasoning.as_deref(), Some(&json!(split.tool_calls)))
        } else if chat {
            (result.text.as_str(), None, Some(&json!([])))
        } else {
            (result.text.as_str(), None, None)
        };
        return json_response(
            sock,
            200,
            "OK",
            &final_json(&id, created, model, text, reasoning, calls, chat, finish, &usage, Some(&timings)),
        );
    }
    // Release any splitter-held tail, then the terminal chunk with the
    // accurate finish_reason + usage, then [DONE] (`stream_options.
    // include_usage` is accepted; usage is always present — Wave 77B).
    let calls_emitted = if let Some(sp) = splitter.as_mut() {
        for delta in sp.flush() {
            emit_split_delta(sock, &id, created, model, &sse_tail, &mut sse_buf, delta)?;
        }
        sp.calls_emitted
    } else {
        0
    };
    let finish = if chat && calls_emitted > 0 && result.finish == "stop" {
        "tool_calls"
    } else {
        result.finish
    };
    let object = if chat { "chat.completion.chunk" } else { "text_completion.chunk" };
    let fin = json!({
        "id": id, "object": object, "created": created, "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
        "usage": usage
    });
    write_sse_value(sock, &mut sse_buf, &fin)?;
    sock.write_all(b"data: [DONE]\n\n")?;
    sock.flush()
}

/// Write a text SSE delta directly into `buf` without intermediate `Value` or
/// `sse_event` string allocations.
fn write_sse_text_field(
    sock: &mut TcpStream,
    buf: &mut Vec<u8>,
    field: &str,
    text: &str,
    sse_tail: &str,
) -> io::Result<()> {
    buf.clear();
    buf.extend_from_slice(b"data: {\"choices\":[{\"delta\":{\"");
    buf.extend_from_slice(field.as_bytes());
    buf.extend_from_slice(b"\":");
    serde_json::to_writer(&mut *buf, text).map_err(io::Error::other)?;
    buf.extend_from_slice(sse_tail.as_bytes());
    sock.write_all(buf)
}

/// Write a `serde_json::Value` SSE frame directly into `buf`.
fn write_sse_value(sock: &mut TcpStream, buf: &mut Vec<u8>, value: &Value) -> io::Result<()> {
    buf.clear();
    buf.extend_from_slice(b"data: ");
    serde_json::to_writer(&mut *buf, value).map_err(io::Error::other)?;
    buf.extend_from_slice(b"\n\n");
    sock.write_all(buf)
}

/// Write one [`SplitDelta`] as its SSE chunk (Wave 78C).
fn emit_split_delta(
    sock: &mut TcpStream,
    id: &str,
    created: u64,
    model: &str,
    sse_tail: &str,
    buf: &mut Vec<u8>,
    delta: SplitDelta,
) -> io::Result<()> {
    match delta {
        SplitDelta::Reasoning(t) => write_sse_text_field(sock, buf, "reasoning_content", &t, sse_tail),
        SplitDelta::Content(t) => write_sse_text_field(sock, buf, "content", &t, sse_tail),
        SplitDelta::ToolCall(c) => {
            let chunk = json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {"tool_calls": [c]}, "finish_reason": null}]
            });
            write_sse_value(sock, buf, &chunk)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live_tokenizer() -> Option<Arc<RadTokenizer>> {
        let path = std::env::var_os("FERRITE_MODEL_PATH")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists());
        let Some(path) = path else {
            eprintln!("skipping live .rad test (set FERRITE_MODEL_PATH to enable)");
            return None;
        };
        let rad = ferrite_weights::RadContainer::open(&path).expect("open live .rad");
        Some(Arc::new(RadTokenizer::from_container(&rad).expect("bake live tokenizer")))
    }

    #[test]
    fn qwen_chatml_formatting_matches_template() {
        let msgs = vec![
            json!({"role": "system", "content": "You are helpful."}),
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "content": "Hello!"}),
            json!({"role": "user", "content": "Tell me about Paris."}),
        ];
        assert_eq!(
            format_qwen_chat_prompt(&msgs),
            "<|im_start|>system\nYou are helpful.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nHello!<|im_end|>\n\
             <|im_start|>user\nTell me about Paris.<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
        // Empty conversation still carries the generation prompt.
        assert_eq!(format_qwen_chat_prompt(&[]), "<|im_start|>assistant\n<think>");
        // OpenAI `developer` role maps to ChatML `system` (Wave 77B).
        let dev = vec![json!({"role": "developer", "content": "Be terse."})];
        assert_eq!(
            format_qwen_chat_prompt(&dev),
            "<|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        // OpenAI array-of-text-parts content is joined gracefully.
        let parts = vec![json!({
            "role": "user",
            "content": [{"type": "text", "text": "A"}, {"type": "image_url"}, {"type": "text", "text": "B"}],
        })];
        assert_eq!(
            format_qwen_chat_prompt(&parts),
            "<|im_start|>user\nAB<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }

    #[test]
    fn response_splitter_prefilled_think_and_off_emit_on_token_zero() {
        // 1. Prefilled `<think>`: real reasoning emits immediately on token 0,
        //    and a split `</think>` transitions cleanly to Content without leaking.
        let mut sp = ResponseSplitter::new_in_think();
        let d0 = sp.push("First");
        assert!(matches!(d0.as_slice(), [SplitDelta::Reasoning(s)] if s == "First"), "{d0:?}");
        let mut r = String::from("First");
        let mut c = String::new();
        for piece in [" thought</thi", "nk>ok!"] {
            for d in sp.push(piece) {
                match d {
                    SplitDelta::Reasoning(t) => r.push_str(&t),
                    SplitDelta::Content(t) => c.push_str(&t),
                    SplitDelta::ToolCall(_) => panic!("unexpected tool call"),
                }
            }
        }
        for d in sp.flush() {
            match d {
                SplitDelta::Reasoning(t) => r.push_str(&t),
                SplitDelta::Content(t) => c.push_str(&t),
                SplitDelta::ToolCall(_) => panic!("unexpected tool call"),
            }
        }
        assert_eq!(r, "First thought");
        assert_eq!(c, "ok!");

        // 2. Immediate `</think>` (empty reasoning) transitions cleanly to Content.
        let mut sp = ResponseSplitter::new_in_think();
        let mut deltas = sp.push("</think>Direct answer");
        deltas.extend(sp.flush());
        assert!(matches!(deltas.as_slice(), [SplitDelta::Content(s)] if s == "Direct answer"), "{deltas:?}");

        // 3. Redundant leading `<think>` is stripped cleanly.
        let mut sp = ResponseSplitter::new_in_think();
        let mut r = String::new();
        let mut c = String::new();
        for ch in "<think>hmm</think>ok".chars() {
            for d in sp.push(&ch.to_string()) {
                match d {
                    SplitDelta::Reasoning(t) => r.push_str(&t),
                    SplitDelta::Content(t) => c.push_str(&t),
                    SplitDelta::ToolCall(_) => panic!("unexpected tool call"),
                }
            }
        }
        for d in sp.flush() {
            match d {
                SplitDelta::Reasoning(t) => r.push_str(&t),
                SplitDelta::Content(t) => c.push_str(&t),
                SplitDelta::ToolCall(_) => panic!("unexpected tool call"),
            }
        }
        assert_eq!(r, "hmm");
        assert_eq!(c, "ok");

        // 4. `effort == "off"` (`in_think == false`): Content emits immediately on token 0.
        let mut sp = ResponseSplitter::with_prefill("call_", false);
        let d0 = sp.push("Hello");
        assert!(matches!(d0.as_slice(), [SplitDelta::Content(s)] if s == "Hello"), "{d0:?}");
    }

    #[test]
    fn split_assistant_output_prefilled_think_handles_all_cases() {
        let out = split_assistant_output_with_prefill(
            "plotting</think>Sure!<tool_call>\n{\"name\":\"f\",\"arguments\":{}}\n</tool_call>",
            "call_",
            true,
        );
        assert_eq!(out.reasoning.as_deref(), Some("plotting"));
        assert_eq!(out.content, "Sure!");
        assert_eq!(out.tool_calls.len(), 1);

        let dup = split_assistant_output_with_prefill("<think>plotting</think>Sure!", "call_", true);
        assert_eq!(dup.reasoning.as_deref(), Some("plotting"));
        assert_eq!(dup.content, "Sure!");

        let empty = split_assistant_output_with_prefill("</think>Sure!", "call_", true);
        assert_eq!(empty.reasoning.as_deref(), Some(""));
        assert_eq!(empty.content, "Sure!");

        let unclosed = split_assistant_output_with_prefill("still thinking", "call_", true);
        assert_eq!(unclosed.reasoning.as_deref(), Some("still thinking"));
        assert_eq!(unclosed.content, "");
    }

    #[test]
    fn stop_splitter_holds_back_across_deltas() {
        let stops = vec!["STOP".to_string()];
        let mut s = StopSplitter::new(&stops);
        assert_eq!(s.push_text("abc ST"), "abc "); // "ST" could grow into STOP
        assert_eq!(s.push_text("OPxyz"), ""); // completed stop: everything held
        let (rest, hit) = s.flush();
        assert_eq!(rest, "");
        assert!(hit);
        // No stop: flush releases the remainder.
        let mut s = StopSplitter::new(&stops);
        assert_eq!(s.push_text("xy"), "xy");
        let (rest, hit) = s.flush();
        assert_eq!(rest, "");
        assert!(!hit);
    }

    #[test]
    fn incremental_utf8_delta_handles_split_multibyte_tokens() {
        let Some(tok) = live_tokenizer() else { return };
        let no_stops: Vec<String> = Vec::new();
        // Split "世" (UTF-8 E4 B8 96) across three single-byte tokens: the
        // live vocab encodes it as ONE token, so feed its byte tokens.
        let b2u = ferrite_weights::tokenizer::byte_to_unicode_table();
        let byte_ids: Vec<u32> = "世"
            .as_bytes()
            .iter()
            .map(|&b| {
                let want = b2u[b as usize].to_string();
                (0..tok.vocab_size() as u32)
                    .find(|&i| tok.token_text(i) == Some(want.as_str()))
                    .expect("byte token in vocab")
            })
            .collect();
        assert_eq!(byte_ids.len(), 3);
        let mut dec = DeltaDecoder::new(&tok, &no_stops);
        assert_eq!(dec.push(byte_ids[0]), "", "1/3 of a char must be held back");
        assert_eq!(dec.push(byte_ids[1]), "", "2/3 of a char must be held back");
        let mut pending = dec.push(byte_ids[2]);
        let (rest, hit) = dec.flush();
        pending.push_str(&rest);
        assert!(!hit);
        assert!(!pending.contains('\u{FFFD}'), "no replacement chars: {pending:?}");
        assert_eq!(pending, "世界"[..3]); // first char only
        // A full mixed sentence streams cleanly across token boundaries.
        let s = "The capital of France is 世界 ✓ ünïcödé";
        let ids = tok.encode(s);
        assert!(ids.len() >= 4);
        let mut dec = DeltaDecoder::new(&tok, &no_stops);
        let mut streamed = String::new();
        for &id in &ids {
            let piece = dec.push(id);
            assert!(!piece.contains('\u{FFFD}'), "delta must be UTF-8-safe: {piece:?}");
            streamed.push_str(&piece);
        }
        let (rest, hit) = dec.flush();
        streamed.push_str(&rest);
        assert!(!hit);
        assert_eq!(streamed, s);
    }

    #[test]
    fn rad_stop_ids_cover_eos_and_im_end() {
        let Some(tok) = live_tokenizer() else { return };
        let ids = rad_stop_ids(&tok);
        assert!(ids.contains(&tok.eos().unwrap()));
        assert!(ids.iter().any(|&i| tok.token_text(i) == Some("<|im_end|>")));
    }

    #[test]
    fn parse_tool_call_block_handles_qwen4_xml_and_json() {
        // Native Qwen4 XML with multiple parameters and <tool_call> wrapper.
        let xml_wrapped = "<tool_call>\n<function=search_files>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=query>\nfn main\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_tool_call_block(xml_wrapped).expect("valid Qwen4 XML tool call");
        assert_eq!(parsed["type"], "function");
        assert_eq!(parsed["function"]["name"], "search_files");
        let args: Value = serde_json::from_str(parsed["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"path": "src/main.rs", "query": "fn main"}));

        // Zero-parameter Qwen4 XML tool call.
        let no_args = parse_tool_call_block("<function=get_time>\n</function>").unwrap();
        assert_eq!(no_args["function"]["name"], "get_time");
        assert_eq!(no_args["function"]["arguments"], "{}");

        // JSON form (wrapped or unwrapped) also parses into valid OpenAI JSON.
        let json_wrapped = parse_tool_call_block("<tool_call>\n{\"name\":\"ping\",\"arguments\":{\"host\":\"localhost\"}}\n</tool_call>").unwrap();
        assert_eq!(json_wrapped["function"]["name"], "ping");
        assert_eq!(json_wrapped["function"]["arguments"], r#"{"host":"localhost"}"#);
    }

    #[test]
    fn advertised_context_length_defaults_to_655360_and_parses_overrides() {
        assert_eq!(DEFAULT_MAX_CONTEXT, 655_360);
        assert_eq!(parse_max_context(None), 655_360);
        assert_eq!(parse_max_context(Some("")), 655_360);
        assert_eq!(parse_max_context(Some("0")), 655_360);
        assert_eq!(parse_max_context(Some("junk")), 655_360);
        assert_eq!(parse_max_context(Some("131072")), 131_072);
        assert_eq!(parse_max_context(Some(" 262144 ")), 262_144);
    }

    #[test]
    fn tool_call_ids_include_boot_nonce_and_are_unique_across_requests() {
        let b1 = boot_nonce();
        let b2 = boot_nonce();
        assert_eq!(b1, b2, "boot_nonce must stay constant within a process");
        let expected_boot = format!("{:04x}", b1 & 0xFFFF_FF);

        let p1 = call_prefix_for_seq(1);
        let p2 = call_prefix_for_seq(2);
        assert_ne!(p1, p2);
        assert!(p1.starts_with(&format!("call_{expected_boot}_1_")), "{p1}");
        assert!(p2.starts_with(&format!("call_{expected_boot}_2_")), "{p2}");

        let body = "<tool_call>\n{\"name\":\"a\",\"arguments\":{}}\n</tool_call>\
                    <tool_call>\n{\"name\":\"b\",\"arguments\":{}}\n</tool_call>";

        // Non-streaming path uses the restart-safe call_prefix.
        let non_stream_1 = split_assistant_output_with_prefill(body, &p1, false);
        let non_stream_2 = split_assistant_output_with_prefill(body, &p2, false);
        let ns_id_1a = non_stream_1.tool_calls[0]["id"].as_str().unwrap().to_string();
        let ns_id_1b = non_stream_1.tool_calls[1]["id"].as_str().unwrap().to_string();
        let ns_id_2a = non_stream_2.tool_calls[0]["id"].as_str().unwrap().to_string();
        assert!(ns_id_1a.starts_with("call_") && ns_id_1a.contains(&expected_boot));
        assert_eq!(ns_id_1a, format!("call_{expected_boot}_1_0"));
        assert_eq!(ns_id_1b, format!("call_{expected_boot}_1_1"));
        assert_eq!(ns_id_2a, format!("call_{expected_boot}_2_0"));
        assert_ne!(ns_id_1a, ns_id_2a);

        // Streaming path (`with_prefill` / `with_call_prefix`) uses the same prefix.
        let mut sp1 = ResponseSplitter::with_prefill(&p1, false);
        let mut sp2 = ResponseSplitter::with_call_prefix(&p2);
        let stream_ids_1: Vec<String> = sp1
            .push(body)
            .into_iter()
            .chain(sp1.flush())
            .filter_map(|d| match d {
                SplitDelta::ToolCall(v) => Some(v["id"].as_str().unwrap().to_string()),
                _ => None,
            })
            .collect();
        let stream_ids_2: Vec<String> = sp2
            .push(body)
            .into_iter()
            .chain(sp2.flush())
            .filter_map(|d| match d {
                SplitDelta::ToolCall(v) => Some(v["id"].as_str().unwrap().to_string()),
                _ => None,
            })
            .collect();
        assert_eq!(stream_ids_1, vec![ns_id_1a, ns_id_1b]);
        assert_eq!(stream_ids_2, vec![ns_id_2a, format!("call_{expected_boot}_2_1")]);
    }
}
