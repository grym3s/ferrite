//! Loopback tests for the opt-in OpenAI HTTP shim: bind `FerriteIpcServer` on
//! a temp UDS, `CompatServer` on 127.0.0.1:0, drive real HTTP requests.
#![cfg(feature = "http-compat")]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::Duration;

use ferrite_api::FerriteIpcServer;
use ferrite_compat::openai::{CompatServer, MODEL_ID, chat_chunk, completion_chunk, sse_event};

struct TempSock(PathBuf);

impl TempSock {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            // Short prefix: the UDS path must stay under SUN_LEN (108 B),
            // which a long TMPDIR (e.g. a profile cache dir) can otherwise break.
            "fct-{}-{}-{}",
            std::process::id(),
            name,
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempSock(dir.join("ferrited.sock"))
    }
}

impl Drop for TempSock {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(self.0.parent().unwrap());
    }
}

struct Harness {
    server: FerriteIpcServer,
    compat: CompatServer,
    _sock: TempSock,
}

impl Harness {
    fn new() -> Self {
        let sock = TempSock::new("h");
        let server = FerriteIpcServer::bind(&sock.0).unwrap();
        let compat = CompatServer::bind("127.0.0.1:0", server.path()).unwrap();
        Harness { server, compat, _sock: sock }
    }

    fn addr(&self) -> SocketAddr {
        self.compat.local_addr()
    }

    fn shutdown(self) {
        self.compat.shutdown();
        self.server.shutdown().unwrap();
    }
}

fn http_request(addr: SocketAddr, request: &str) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.write_all(request.as_bytes()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    out
}

fn http_get(addr: SocketAddr, path: &str) -> String {
    http_request(addr, &format!("GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"))
}

fn http_post(addr: SocketAddr, path: &str, body: &str) -> String {
    http_request(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        ),
    )
}

fn body_of(response: &str) -> &str {
    response.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("")
}

#[test]
fn health_and_models_endpoints() {
    let h = Harness::new();
    let resp = http_get(h.addr(), "/health");
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["status"], "ok");

    let resp = http_get(h.addr(), "/v1/models");
    assert!(resp.starts_with("HTTP/1.1 200 OK"));
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"][0]["id"], MODEL_ID);
    // Standard OpenAI model-card shape (Wave 77B).
    assert_eq!(body["data"][0]["object"], "model");
    assert!(body["data"][0]["created"].as_u64().is_some());
    assert_eq!(body["data"][0]["owned_by"], "ferrite");
    h.shutdown();
}

#[test]
fn completions_non_streaming() {
    let h = Harness::new();
    // Mock engine reverses prompt bytes: "abc" -> "cba".
    let resp = http_post(h.addr(), "/v1/completions", r#"{"model":"any","prompt":"abc","max_tokens":10}"#);
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"][0]["text"], "cba");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens"], 3);
    assert_eq!(body["usage"]["completion_tokens"], 3);
    h.shutdown();
}

#[test]
fn chat_completions_non_streaming() {
    let h = Harness::new();
    let resp = http_post(
        h.addr(),
        "/v1/chat/completions",
        r#"{"model":"any","messages":[{"role":"user","content":"hello"}]}"#,
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["content"], "olleh");
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    h.shutdown();
}

#[test]
fn chat_json_schema_masks_scripted_tokens_into_valid_json() {
    let h = Harness::new();
    let req = serde_json::json!({
        "messages": [{"role": "user", "content": "emit json"}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "status", "schema": {"enum": ["ok", "no"]}
        }}
    });
    let resp = http_post(h.addr(), "/v1/chat/completions", &req.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], r#""ok""#);
    h.shutdown();
}

#[test]
fn constrained_json_stream_uses_chat_content_deltas() {
    let h = Harness::new();
    let req = serde_json::json!({
        "messages": [{"role": "user", "content": "json"}], "stream": true,
        "response_format": {"type": "json_schema", "json_schema": {"schema": {"const": 4}}}
    });
    let resp = http_post(h.addr(), "/v1/chat/completions", &req.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body = body_of(&resp);
    assert!(body.ends_with("data: [DONE]\n\n"));
    let first = body.lines().find_map(|line| line.strip_prefix("data: ")).unwrap();
    let chunk: serde_json::Value = serde_json::from_str(first).unwrap();
    assert_eq!(chunk["choices"][0]["delta"]["content"], "4");
    h.shutdown();
}

#[test]
fn unsupported_json_schema_returns_bad_request() {
    let h = Harness::new();
    let req = r#"{"messages":[],"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"string"}}}}"#;
    let resp = http_post(h.addr(), "/v1/chat/completions", req);
    assert!(resp.starts_with("HTTP/1.1 400 Bad Request"), "{resp}");
    // Malformed variants: empty enum, non-object schema, non-object properties.
    for schema in [r#"{"enum": []}"#, r#""not-an-object""#, r#"{"type": "object", "properties": 5}"#] {
        let body = format!(
            r#"{{"messages":[],"response_format":{{"type":"json_schema","json_schema":{{"schema":{schema}}}}}}}"#
        );
        let resp = http_post(h.addr(), "/v1/chat/completions", &body);
        assert!(resp.starts_with("HTTP/1.1 400 Bad Request"), "{schema}: {resp}");
    }
    h.shutdown();
}

#[test]
fn general_json_schema_passes_through_and_reports_cached_tokens() {
    // Structurally valid general json_schema (infinite language) must succeed
    // unconstrained with HTTP 200, and usage must report the daemon's
    // PrefillMeta cached-token count via prompt_tokens_details.cached_tokens.
    let sock = TempSock::new("gs");
    let reply_gen: ferrite_api::uds::ReplyGenerator = std::sync::Arc::new(|prompt, _params, reply| {
        let _ = reply.send_prefill_meta(2);
        for &t in prompt.iter().rev() {
            if reply.send(t).is_err() {
                return;
            }
        }
    });
    let server = FerriteIpcServer::with_reply_generator(&sock.0, reply_gen).unwrap();
    let compat = CompatServer::bind("127.0.0.1:0", server.path()).unwrap();
    let req = r#"{"messages":[{"role":"user","content":"hello"}],"response_format":{"type":"json_schema","json_schema":{"name":"title","schema":{"type":"object","properties":{"title":{"type":"string"}},"required":["title"]}}}}"#;
    let resp = http_post(compat.local_addr(), "/v1/chat/completions", req);
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 2);
    compat.shutdown();
    server.shutdown().unwrap();
    drop(sock);
}

#[test]
fn chat_completions_stream_sse() {
    let h = Harness::new();
    let resp = http_post(h.addr(), "/v1/chat/completions", r#"{"prompt":"hi","messages":[{"role":"user","content":"abc"}],"stream":true,"stream_options":{"include_usage":true}}"#);
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert!(resp.contains("Content-Type: text/event-stream"));
    let body = body_of(&resp);
    assert!(body.ends_with("data: [DONE]\n\n"), "stream must end with [DONE]: {body:?}");
    let events: Vec<&str> = body.split("\n\n").filter(|e| e.starts_with("data: ")).collect();
    assert_eq!(events.len(), 5); // 3 token chunks + finish chunk + [DONE]
    let chunk: serde_json::Value = serde_json::from_str(events[0].strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(chunk["object"], "chat.completion.chunk");
    assert_eq!(chunk["choices"][0]["delta"]["content"], "c"); // reversed "abc" -> "cba"
    assert_eq!(chunk["choices"][0]["finish_reason"], serde_json::Value::Null);
    // Wave 77B: the terminal chunk carries finish_reason + usage
    // (stream_options.include_usage is accepted; usage is always present).
    let fin: serde_json::Value = serde_json::from_str(events[3].strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(fin["object"], "chat.completion.chunk");
    assert_eq!(fin["choices"][0]["finish_reason"], "stop");
    assert_eq!(fin["usage"]["prompt_tokens"], 3);
    assert_eq!(fin["usage"]["completion_tokens"], 3);
    assert_eq!(fin["usage"]["total_tokens"], 6);
    h.shutdown();
}

#[test]
fn metrics_endpoint_reports_ipc_stats() {
    let h = Harness::new();
    // Generate one completion so the daemon counters are non-zero.
    let _ = http_post(h.addr(), "/v1/completions", r#"{"prompt":"xy"}"#);
    let resp = http_get(h.addr(), "/metrics");
    assert!(resp.starts_with("HTTP/1.1 200 OK"));
    let body = body_of(&resp);
    assert!(body.contains("ferrite_up 1"), "daemon must be reachable: {body}");
    assert!(body.contains("ferrite_requests_total 1"));
    assert!(body.contains("ferrite_prompt_tokens_total 2"));
    assert!(body.contains("ferrite_completion_tokens_total 2"));
    h.shutdown();
}

#[test]
fn unknown_route_is_404() {
    let h = Harness::new();
    let resp = http_get(h.addr(), "/nope");
    assert!(resp.starts_with("HTTP/1.1 404 Not Found"));
    h.shutdown();
}

#[test]
fn sse_chunk_formatting() {
    assert_eq!(sse_event("[DONE]"), "data: [DONE]\n\n");
    let chat: serde_json::Value = serde_json::from_str(&chat_chunk("id1", 100, "m", "hi")).unwrap();
    assert_eq!(chat["object"], "chat.completion.chunk");
    assert_eq!(chat["choices"][0]["delta"]["content"], "hi");
    assert_eq!(chat["id"], "id1");
    assert_eq!(chat["created"], 100);
    let text: serde_json::Value = serde_json::from_str(&completion_chunk("id2", 101, "m", "tok")).unwrap();
    assert_eq!(text["object"], "text_completion.chunk");
    assert_eq!(text["choices"][0]["delta"]["token"], "tok");
}

// ---------------------------------------------------------------------------
// Wave 15 Slice C: real Qwen4 RadTokenizer over loopback HTTP.
// ---------------------------------------------------------------------------

use ferrite_compat::openai::{CompatState, RadContainer, RadTokenizer};

fn live_tokenizer() -> Option<std::sync::Arc<RadTokenizer>> {
    let path = std::env::var_os("FERRITE_MODEL_PATH")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .filter(|p| p.exists());
    let Some(path) = path else {
        eprintln!("skipping live .rad test (set FERRITE_MODEL_PATH to enable)");
        return None;
    };
    let rad = RadContainer::open(&path).expect("open live .rad");
    Some(std::sync::Arc::new(RadTokenizer::from_container(&rad).expect("bake live tokenizer")))
}

fn received_ids(state: &CompatState) -> Vec<u32> {
    state.lock().unwrap().received.clone()
}

struct RadHarness {
    server: FerriteIpcServer,
    compat: CompatServer,
    state: CompatState,
    tok: std::sync::Arc<RadTokenizer>,
    _sock: TempSock,
}

impl RadHarness {
    fn new() -> Option<Self> {
        let tok = live_tokenizer()?;
        let sock = TempSock::new("rad");
        // Daemon-side budget generous; per-request max_tokens tests the cap.
        let (generator, state) = CompatServer::loopback_generator(Some(&tok), 64);
        let server = FerriteIpcServer::with_generator(&sock.0, generator).unwrap();
        let compat =
            CompatServer::bind_with_tokenizer("127.0.0.1:0", server.path(), "qwen4-test", Some(tok.clone()))
                .unwrap();
        Some(RadHarness { server, compat, state, tok, _sock: sock })
    }

    fn addr(&self) -> SocketAddr {
        self.compat.local_addr()
    }

    fn shutdown(self) {
        self.compat.shutdown();
        self.server.shutdown().unwrap();
    }
}

/// The stand-in generator replays prompt ids reversed (the classic mock
/// contract in real token-id space) until the first stop id (`<|im_end|>` / EOS).
fn reversed_replayed(tok: &RadTokenizer, ids: &[u32]) -> (Vec<u32>, String) {
    let stop_ids = ferrite_compat::openai::rad_stop_ids(tok);
    let rev: Vec<u32> = ids
        .iter()
        .rev()
        .copied()
        .take_while(|id| !stop_ids.contains(id))
        .collect();
    let text = tok.decode(&rev);
    (rev, text)
}

fn reversed_decode(tok: &RadTokenizer, ids: &[u32]) -> String {
    reversed_replayed(tok, ids).1
}

#[test]
fn real_rad_tokenizer_http_chat_completion_and_sse_stream() {
    let Some(h) = RadHarness::new() else { return };
    let msgs = serde_json::json!([
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "The capital of France is"}
    ]);
    let chatml = ferrite_compat::openai::format_qwen_chat_prompt_with_tools(
        msgs.as_array().unwrap(),
        None,
        None,
    );
    assert!(chatml.ends_with("<|im_start|>assistant\n<think>"));
    let expected_ids = h.tok.encode(&chatml);
    // Real BPE, not ASCII bytes: ids exceed the byte range and compress.
    assert!(expected_ids.iter().any(|&t| t > 255), "expected real BPE ids: {expected_ids:?}");
    assert!(expected_ids.len() < chatml.len(), "BPE must compress vs raw bytes");
    // Wave 87: `<|im_end|>` must tokenize as a single special stop token (not raw BPE).
    let stop_ids = ferrite_compat::openai::rad_stop_ids(&h.tok);
    assert!(
        expected_ids.iter().any(|id| stop_ids.contains(id)),
        "ChatML <|im_end|> must be tokenized as a special stop id"
    );
    let (expected_rev_ids, expected_text) = reversed_replayed(&h.tok, &expected_ids);
    let expected_reasoning = expected_text.strip_prefix("<think>").unwrap_or(&expected_text);

    // Non-streaming: real ids in, decoded text out, accurate usage.
    let resp = http_post(
        h.addr(),
        "/v1/chat/completions",
        &serde_json::json!({"model": "qwen4-test", "messages": msgs}).to_string(),
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["reasoning_content"], expected_reasoning);
    assert_eq!(body["choices"][0]["message"]["content"], "");
    assert_eq!(body["choices"][0]["finish_reason"], "stop"); // <|im_end|> stop token
    assert_eq!(body["usage"]["prompt_tokens"], expected_ids.len() as u64);
    assert_eq!(body["usage"]["completion_tokens"], expected_rev_ids.len() as u64);
    assert_eq!(
        body["usage"]["total_tokens"],
        (expected_ids.len() + expected_rev_ids.len()) as u64
    );
    // The daemon received the real BPE token ids, not the ASCII bytes.
    assert_eq!(received_ids(&h.state), expected_ids);

    // Streaming SSE: per-token deltas, terminal finish chunk, [DONE].
    let resp = http_post(
        h.addr(),
        "/v1/chat/completions",
        &serde_json::json!({"model": "qwen4-test", "messages": msgs, "stream": true}).to_string(),
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert!(resp.contains("Content-Type: text/event-stream"));
    let body = body_of(&resp);
    assert!(body.ends_with("data: [DONE]\n\n"), "stream must end with [DONE]: {body:?}");
    let events: Vec<&str> = body.split("\n\n").filter(|e| e.starts_with("data: ")).collect();
    assert!(events.len() >= 3, "chunks + finish + [DONE]: got {}", events.len());
    let last: serde_json::Value =
        serde_json::from_str(events[events.len() - 2].strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert_eq!(last["usage"]["prompt_tokens"], expected_ids.len() as u64);
    assert_eq!(last["usage"]["completion_tokens"], expected_rev_ids.len() as u64);
    // Concatenated deltas equal the fully decoded text (UTF-8-safe stream).
    let mut streamed = String::new();
    for ev in &events[..events.len() - 2] {
        let chunk: serde_json::Value =
            serde_json::from_str(ev.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(chunk["object"], "chat.completion.chunk");
        streamed.push_str(chunk["choices"][0]["delta"]["reasoning_content"].as_str().unwrap_or(""));
    }
    assert_eq!(streamed, expected_reasoning);
    h.shutdown();
}

#[test]
fn real_rad_tokenizer_max_tokens_gives_length_finish() {
    let Some(h) = RadHarness::new() else { return };
    let msgs = serde_json::json!([{"role": "user", "content": "The capital of France is Paris and so on"}]);
    let resp = http_post(
        h.addr(),
        "/v1/chat/completions",
        &serde_json::json!({"messages": msgs, "max_tokens": 3}).to_string(),
    );
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["usage"]["completion_tokens"], 3);
    h.shutdown();
}

#[test]
fn real_rad_tokenizer_honors_openai_stop_strings() {
    let Some(h) = RadHarness::new() else { return };
    let msgs = serde_json::json!([{"role": "user", "content": "The capital of France is"}]);
    let chatml = ferrite_compat::openai::format_qwen_chat_prompt_with_tools(
        msgs.as_array().unwrap(),
        None,
        Some("off"),
    );
    let full = reversed_decode(&h.tok, &h.tok.encode(&chatml));
    // Stop on a real substring of the generated text outside `<think>`, mid-stream.
    let marker: String = full.chars().skip(2).take(3).collect();
    let resp = http_post(
        h.addr(),
        "/v1/chat/completions",
        &serde_json::json!({"messages": msgs, "reasoning_effort": "off", "stop": [marker]}).to_string(),
    );
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    let text = body["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(!text.contains(&marker), "stop string must not leak: {text:?}");
    assert!(full.starts_with(text), "prefix of full text: {text:?} vs {full:?}");
    assert!(text.len() < full.len(), "must have stopped early");
    h.shutdown();
}

// ---------------------------------------------------------------------------
// OpenAI client-traffic compatibility.
// ---------------------------------------------------------------------------

#[test]
fn max_completion_tokens_aliases_max_tokens() {
    let h = Harness::new();
    // The current OpenAI name is accepted in place of `max_tokens`.
    let resp = http_post(
        h.addr(),
        "/v1/completions",
        r#"{"model":"any","prompt":"abcdef","max_completion_tokens":3}"#,
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["text"], "fed"); // reversed "abcdef", capped at 3
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["usage"]["completion_tokens"], 3);
    // When both are present, max_completion_tokens supersedes max_tokens.
    let resp = http_post(
        h.addr(),
        "/v1/completions",
        r#"{"model":"any","prompt":"abcdef","max_tokens":6,"max_completion_tokens":2}"#,
    );
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["text"], "fe");
    assert_eq!(body["usage"]["completion_tokens"], 2);
    h.shutdown();
}

#[test]
fn developer_role_and_multipart_content_reach_the_daemon() {
    let Some(h) = RadHarness::new() else { return };
    let msgs = serde_json::json!([
        {"role": "developer", "content": [{"type": "text", "text": "You are terse."}]},
        {"role": "user", "content": "Hi"}
    ]);
    // Expected ChatML: dedicated leading effort system block, then `developer`
    // mapped to `system`, then user.
    let expected_chatml = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
                           <|im_start|>system\nYou are terse.<|im_end|>\n\
                           <|im_start|>user\nHi<|im_end|>\n\
                           <|im_start|>assistant\n<think>";
    let expected_ids = h.tok.encode(expected_chatml);
    let resp = http_post(
        h.addr(),
        "/v1/chat/completions",
        &serde_json::json!({"model": "qwen4-test", "messages": msgs}).to_string(),
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    // The daemon received exactly the mapped ChatML token ids.
    assert_eq!(received_ids(&h.state), expected_ids);
    h.shutdown();
}

#[test]
fn multipart_content_array_in_byte_mode() {
    let h = Harness::new();
    let resp = http_post(
        h.addr(),
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":[{"type":"text","text":"A"},{"type":"text","text":"B"}]}]}"#,
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    // Parts joined to "AB"; the mock reverses prompt bytes -> "BA".
    assert_eq!(body["choices"][0]["message"]["content"], "BA");
    h.shutdown();
}

#[test]
fn unknown_openai_fields_pass_through() {
    let h = Harness::new();
    // OpenAI SDK traffic carries these optional fields; the
    // shim must accept them without a 400 and still serve the request.
    let req = serde_json::json!({
        "model": "any",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": {
            "name": "get_time", "description": "clock",
            "parameters": {"type": "object", "properties": {}}}}],
        "tool_choice": "auto",
        "stream_options": {"include_usage": true},
        "reasoning_effort": "low",
        "top_p": 0.9,
        "presence_penalty": 0.5,
        "frequency_penalty": 0.25,
        "seed": 42,
        "user": "multi-turn-agent",
        "extra_body": {"custom": true}
    });
    let resp = http_post(h.addr(), "/v1/chat/completions", &req.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "unknown fields must not 400: {resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["content"], "olleh");
    h.shutdown();
}

#[test]
fn stop_string_form_strips_stop_token() {
    let Some(h) = RadHarness::new() else { return };
    let msgs = serde_json::json!([{"role": "user", "content": "The capital of France is"}]);
    let chatml = ferrite_compat::openai::format_qwen_chat_prompt_with_tools(
        msgs.as_array().unwrap(),
        None,
        Some("off"),
    );
    let full = reversed_decode(&h.tok, &h.tok.encode(&chatml));
    // `stop` as a plain string (not an array) behaves the same outside `<think>`.
    let marker: String = full.chars().skip(2).take(3).collect();
    let resp = http_post(
        h.addr(),
        "/v1/chat/completions",
        &serde_json::json!({"messages": msgs, "reasoning_effort": "off", "stop": marker}).to_string(),
    );
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    let text = body["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(!text.contains(&marker), "stop string must not leak: {text:?}");
    assert!(full.starts_with(text), "prefix of full text: {text:?} vs {full:?}");
    h.shutdown();
}

#[test]
fn im_end_and_endoftext_never_leak_into_streamed_content() {
    let Some(h) = RadHarness::new() else { return };
    let msgs = serde_json::json!([
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "The capital of France is"}
    ]);
    let resp = http_post(
        h.addr(),
        "/v1/chat/completions",
        &serde_json::json!({"model": "qwen4-test", "messages": msgs, "stream": true}).to_string(),
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body = body_of(&resp);
    assert!(body.ends_with("data: [DONE]\n\n"), "{body:?}");
    let events: Vec<&str> = body.split("\n\n").filter(|e| e.starts_with("data: ")).collect();
    assert!(events.len() >= 3, "chunks + finish + [DONE]: got {}", events.len());
    let mut streamed = String::new();
    for ev in &events[..events.len() - 2] {
        let chunk: serde_json::Value =
            serde_json::from_str(ev.strip_prefix("data: ").unwrap()).unwrap();
        streamed.push_str(chunk["choices"][0]["delta"]["content"].as_str().unwrap_or(""));
    }
    // Stop tokens (<|im_end|>, <|endoftext|>, EOS) are dropped, never emitted.
    assert!(!streamed.contains("<|im_end|>"), "im_end leaked: {streamed:?}");
    assert!(!streamed.contains("<|endoftext|>"), "eot leaked: {streamed:?}");
    let fin: serde_json::Value =
        serde_json::from_str(events[events.len() - 2].strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(fin["choices"][0]["finish_reason"], "stop");
    h.shutdown();
}
// ---------------------------------------------------------------------------
// Wave 78C: Qwen4 tool calling, reasoning content split, model aliases.
// ---------------------------------------------------------------------------

use ferrite_compat::openai::{
    format_qwen_chat_prompt_with_tools, normalize_reasoning_effort, parse_model_aliases,
    parse_tool_call_block, split_assistant_output, ResponseSplitter, SplitDelta,
    DEFAULT_MAX_TOKENS, DEFAULT_MODEL_ALIASES,
};

/// Byte-mode loopback harness whose generator emits a FIXED script (the
/// UTF-8 bytes of `script`, one token per byte) so the `` / ``
/// response split can be tested end to end without a live model.
struct ScriptHarness {
    server: FerriteIpcServer,
    compat: CompatServer,
    _sock: TempSock,
}

impl ScriptHarness {
    fn new(script: &str, aliases: Option<&[String]>) -> Self {
        let sock = TempSock::new("script");
        let script = script.to_string();
        let generator: ferrite_api::uds::Generator =
            std::sync::Arc::new(move |_prompt: &[u32], sink: &mut dyn FnMut(u32) -> bool| {
                for &b in script.as_bytes() {
                    if !sink(b as u32) {
                        return;
                    }
                }
            });
        let server = FerriteIpcServer::with_generator(&sock.0, generator).unwrap();
        let compat = match aliases {
            Some(a) => CompatServer::bind_with_aliases("127.0.0.1:0", server.path(), "qwen4-script", None, Some(a)).unwrap(),
            None => CompatServer::bind_with_tokenizer("127.0.0.1:0", server.path(), "qwen4-script", None).unwrap(),
        };
        ScriptHarness { server, compat, _sock: sock }
    }

    fn addr(&self) -> SocketAddr {
        self.compat.local_addr()
    }

    fn shutdown(self) {
        self.compat.shutdown();
        self.server.shutdown().unwrap();
    }
}

const TOOL_SPEC: &str = r#"{"type":"function","function":{"name":"get_weather","description":"weather now","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#;

fn tool_spec() -> serde_json::Value {
    serde_json::from_str(TOOL_SPEC).unwrap()
}

#[test]
fn chat_prompt_renders_tools_tool_results_and_assistant_tool_calls() {
    let msgs = vec![
        serde_json::json!({"role": "system", "content": "You are helpful."}),
        serde_json::json!({"role": "user", "content": "Weather in Paris?"}),
        serde_json::json!({"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}
        ]}),
        serde_json::json!({"role": "tool", "tool_call_id": "call_0", "content": "21C, sunny"}),
    ];
    let prompt = format_qwen_chat_prompt_with_tools(&msgs, Some(&[tool_spec()]), None);
    // Leading static system+tools block FIRST, followed by the caller's own
    // system message as a separate block.
    assert!(
        prompt.starts_with("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\n"),
        "{prompt}"
    );
    assert!(
        prompt.contains("</tool_call><|im_end|>\n<|im_start|>system\nYou are helpful.<|im_end|>\n"),
        "{prompt}"
    );
    assert!(prompt.contains("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"), "{prompt}");
    // Each tool declaration renders as one JSON line inside <tools>...</tools>
    // (serde_json sorts keys, so compare parsed values, not the raw string).
    let (decls, post) = prompt
        .split_once("<tools>\n")
        .and_then(|(_a, b)| b.split_once("\n</tools>\n\n").map(|(c, d)| (c, d)))
        .expect("tools block");
    let decls: Vec<serde_json::Value> =
        decls.lines().map(|l| serde_json::from_str(l).expect("tool declaration JSON")).collect();
    assert_eq!(decls, vec![tool_spec()], "{decls:?}");
    assert!(post.starts_with("If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"), "{post}");
    // The user turn survives.
    assert!(prompt.contains("<|im_start|>user\nWeather in Paris?<|im_end|>\n"), "{prompt}");
    // Prior assistant tool_calls render in native Qwen4 XML with <think>...</think>
    // (a stringified JSON `arguments` value is parsed into <parameter=...> tags).
    assert!(
        prompt.contains(
            "<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        ),
        "{prompt}"
    );
    // role: "tool" renders as native Qwen4 `<|im_start|>tool\n...\n<|im_end|>\n`.
    assert!(prompt.contains("<|im_start|>tool\n21C, sunny\n<|im_end|>\n"), "{prompt}");
    // Generation prompt last.
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>"), "{prompt}");
    // Tools without any system message get a dedicated system block.
    let bare = format_qwen_chat_prompt_with_tools(
        &[serde_json::json!({"role": "user", "content": "Hi"})],
        Some(&[tool_spec()]),
        None,
    );
    assert!(bare.starts_with("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\n"), "{bare}");
    assert!(bare.contains("<|im_start|>user\nHi<|im_end|>\n"), "{bare}");
    // No tools + no effort: tool/assistant rendering still works, and the
    // prompt keeps the plain formatter's shape otherwise.
    let plain = format_qwen_chat_prompt_with_tools(&msgs, None, None);
    assert!(!plain.contains("# Tools"), "{plain}");
    assert!(plain.contains("<|im_start|>tool\n21C, sunny\n<|im_end|>\n"), "{plain}");

    // Object `arguments`, `reasoning_content`, `reasoning`, and out-of-order tool results.
    let rich_msgs = vec![
        serde_json::json!({"role": "user", "content": "Compare Paris and Rome"}),
        serde_json::json!({
            "role": "assistant",
            "reasoning_content": "Need both cities.",
            "content": "Checking both.",
            "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}},
                {"id": "call_b", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}}
            ]
        }),
        serde_json::json!({"role": "tool", "tool_call_id": "call_b", "content": "25C"}),
        serde_json::json!({"role": "tool", "tool_call_id": "call_a", "content": "21C"}),
        serde_json::json!({"role": "assistant", "reasoning": "Got both.", "content": "Paris 21C, Rome 25C."}),
        serde_json::json!({"role": "user", "content": "Thanks"}),
    ];
    let rich = format_qwen_chat_prompt_with_tools(&rich_msgs, None, None);
    assert!(
        rich.contains(
            "<|im_start|>assistant\n<think>Need both cities.</think>Checking both.\
             <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>\
             <tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        ),
        "{rich}"
    );
    // Out-of-order tool results sorted to call_a then call_b.
    let tool_pos_a = rich.find("<|im_start|>tool\n21C\n<|im_end|>\n").unwrap();
    let tool_pos_b = rich.find("<|im_start|>tool\n25C\n<|im_end|>\n").unwrap();
    assert!(tool_pos_a < tool_pos_b, "{rich}");
    assert!(rich.contains("<|im_start|>assistant\n<think>Got both.</think>Paris 21C, Rome 25C.<|im_end|>\n"), "{rich}");
}

#[test]
fn reasoning_effort_none_injects_empty_think_block() {
    let msgs = vec![serde_json::json!({"role": "user", "content": "Hi"})];
    for alias in ["none", "minimal", "off"] {
        assert_eq!(normalize_reasoning_effort(alias), Some("off"));
        let off = format_qwen_chat_prompt_with_tools(&msgs, None, Some(alias));
        assert_eq!(
            off,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "alias={alias}: {off}"
        );
    }
    // Explicit non-off efforts normalize and inject `Reasoning effort is set to {effort}.`.
    for (alias, norm) in [("low", "low"), ("medium", "high"), ("high", "high"), ("max", "xhigh"), ("xhigh", "xhigh")] {
        assert_eq!(normalize_reasoning_effort(alias), Some(norm));
        let p = format_qwen_chat_prompt_with_tools(&msgs, None, Some(alias));
        assert_eq!(
            p,
            format!("<|im_start|>system\nReasoning effort is set to {norm}.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"),
            "alias={alias}: {p}"
        );
    }
    // Default (`None`) sets effort = high.
    let none = format_qwen_chat_prompt_with_tools(&msgs, None, None);
    assert_eq!(
        none,
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
    );

    // Existing system message + tools + medium effort -> dedicated leading
    // static effort+tools block FIRST, then caller's system message.
    let with_sys = vec![
        serde_json::json!({"role": "system", "content": "Be concise."}),
        serde_json::json!({"role": "user", "content": "Hi"}),
    ];
    let p_sys = format_qwen_chat_prompt_with_tools(&with_sys, Some(&[tool_spec()]), Some("medium"));
    assert!(p_sys.starts_with("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\n"), "{p_sys}");
    assert!(p_sys.contains("</tool_call><|im_end|>\n<|im_start|>system\nBe concise.<|im_end|>\n"), "{p_sys}");
}

#[test]
fn split_assistant_output_separates_reasoning_content_and_tool_calls() {
    // JSON tool_call form.
    let out = split_assistant_output(
        "<think>Let me think.</think>Sure!<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    );
    assert_eq!(out.reasoning.as_deref(), Some("Let me think."));
    assert_eq!(out.content, "Sure!");
    assert_eq!(out.tool_calls.len(), 1);
    assert_eq!(out.tool_calls[0]["id"], "call_0");
    assert_eq!(out.tool_calls[0]["type"], "function");
    assert_eq!(out.tool_calls[0]["function"]["name"], "get_weather");
    assert_eq!(out.tool_calls[0]["function"]["arguments"], r#"{"city":"Paris"}"#);
    // Qwen4 XML form (qwen4-hardened.jinja teaches this format).
    let xml = parse_tool_call_block(
        "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>",
    )
    .unwrap();
    assert_eq!(xml["function"]["name"], "get_weather");
    assert_eq!(xml["function"]["arguments"], r#"{"city":"Paris"}"#);
    // Multiple calls get sequential ids; text between/after stays in content.
    let multi = split_assistant_output(
        "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>between<tool_call>\n{\"name\": \"b\", \"arguments\": {}}\n</tool_call>after",
    );
    assert_eq!(multi.content, "betweenafter");
    assert_eq!(multi.tool_calls.len(), 2);
    assert_eq!(multi.tool_calls[0]["id"], "call_0");
    assert_eq!(multi.tool_calls[1]["id"], "call_1");
    assert_eq!(multi.tool_calls[1]["function"]["name"], "b");
    // No think block: reasoning stays None, content untouched.
    let plain = split_assistant_output("just text");
    assert_eq!(plain.reasoning, None);
    assert_eq!(plain.content, "just text");
    assert!(plain.tool_calls.is_empty());
}

#[test]
fn response_splitter_streams_reasoning_content_and_tool_calls() {
    let script = "<think>hmm</think>ok <tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 1}}\n</tool_call>tail";
    // Feed the script ONE CHAR AT A TIME: markers split across deltas must
    // never leak into a delta and the reassembled text must match.
    let mut sp = ResponseSplitter::new();
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls = Vec::new();
    for c in script.chars() {
        for d in sp.push(&c.to_string()) {
            match d {
                SplitDelta::Reasoning(t) => reasoning.push_str(&t),
                SplitDelta::Content(t) => content.push_str(&t),
                SplitDelta::ToolCall(v) => calls.push(v),
            }
        }
    }
    for d in sp.flush() {
        match d {
            SplitDelta::Reasoning(t) => reasoning.push_str(&t),
            SplitDelta::Content(t) => content.push_str(&t),
            SplitDelta::ToolCall(v) => calls.push(v),
        }
    }
    assert_eq!(reasoning, "hmm");
    assert_eq!(content, "ok tail");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "call_0");
    assert_eq!(calls[0]["function"]["name"], "f");
    // Raw markers never leak into the streamed deltas.
    assert!(!reasoning.contains("<") && !content.contains("<tool_call>"), "{reasoning:?} {content:?}");
    // A stream with NO think block streams plain content (Start state).
    let mut sp = ResponseSplitter::new();
    let mut got = String::new();
    for c in "plain output".chars() {
        for d in sp.push(&c.to_string()) {
            if let SplitDelta::Content(t) = d {
                got.push_str(&t);
            }
        }
    }
    for d in sp.flush() {
        if let SplitDelta::Content(t) = d {
            got.push_str(&t);
        }
    }
    assert_eq!(got, "plain output");
}

#[test]
fn chat_completions_split_reasoning_and_tool_calls_end_to_end() {
    let script = "<think>plotting</think>Calling now.<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
    let h = ScriptHarness::new(script, None);
    let req = serde_json::json!({
        "model": "qwen4-script",
        "messages": [{"role": "user", "content": "Weather?"}],
        "tools": [tool_spec()]
    });
    // Non-streaming: reasoning_content + clean content + tool_calls.
    let resp = http_post(h.addr(), "/v1/chat/completions", &req.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    let msg = &body["choices"][0]["message"];
    assert_eq!(msg["content"], "Calling now.");
    assert_eq!(msg["reasoning_content"], "plotting");
    assert_eq!(msg["tool_calls"][0]["function"]["name"], "get_weather");
    assert_eq!(msg["tool_calls"][0]["function"]["arguments"], r#"{"city":"Paris"}"#);
    assert!(msg["tool_calls"][0]["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    // Streaming: reasoning deltas, content deltas, a tool_calls delta,
    // terminal finish chunk with "tool_calls", then [DONE].
    let mut req_s = req.clone();
    req_s["stream"] = serde_json::json!(true);
    let resp = http_post(h.addr(), "/v1/chat/completions", &req_s.to_string());
    assert!(resp.contains("Content-Type: text/event-stream"), "{resp}");
    let body = body_of(&resp);
    assert!(body.ends_with("data: [DONE]\n\n"), "{body:?}");
    let events: Vec<&str> = body.split("\n\n").filter(|e| e.starts_with("data: ")).collect();
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut saw_call = false;
    for ev in &events[..events.len() - 2] {
        let chunk: serde_json::Value =
            serde_json::from_str(ev.strip_prefix("data: ").unwrap()).unwrap();
        let delta = &chunk["choices"][0]["delta"];
        if let Some(r) = delta["reasoning_content"].as_str() {
            reasoning.push_str(r);
        }
        if let Some(c) = delta["content"].as_str() {
            content.push_str(c);
        }
        if let Some(calls) = delta["tool_calls"].as_array() {
            assert!(!calls.is_empty());
            assert_eq!(calls[0]["function"]["name"], "get_weather");
            assert_eq!(calls[0]["index"], 0);
            assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
            saw_call = true;
        }
        // Raw markers never leak into a streaming delta.
        let dstr = delta.to_string();
        assert!(!dstr.contains("<think>") && !dstr.contains("</think>"), "marker leaked: {dstr}");
    }
    assert_eq!(reasoning, "plotting");
    assert_eq!(content, "Calling now.");
    assert!(saw_call, "a tool_calls delta must stream");
    let fin: serde_json::Value =
        serde_json::from_str(events[events.len() - 2].strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(fin["choices"][0]["finish_reason"], "tool_calls");
    h.shutdown();
}

#[test]
fn model_aliases_advertised_and_accepted() {
    // Default aliases (the ferrite-http binary default) on /v1/models.
    let h = ScriptHarness::new("abc", None);
    let resp = http_get(h.addr(), "/v1/models");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    let ids: Vec<&str> =
        body["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids[0], "qwen4-script", "{ids:?}");
    let defaults = parse_model_aliases(DEFAULT_MODEL_ALIASES);
    for alias in &defaults {
        assert!(ids.contains(&alias.as_str()), "default alias {alias} missing: {ids:?}");
    }
    assert_eq!(ids.len(), 1 + defaults.len(), "{ids:?}");
    // Any alias is accepted by /v1/chat/completions and echoed back.
    let resp = http_post(h.addr(), "/v1/chat/completions", r#"{"model":"Qwen4","messages":[{"role":"user","content":"hi"}]}"#);
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["model"], "Qwen4");
    h.shutdown();

    // Custom alias list via bind_with_aliases (the --model-aliases path).
    let h2 = ScriptHarness::new("xyz", Some(&["AliasA".to_string(), "AliasB".to_string()]));
    let resp = http_get(h2.addr(), "/v1/models");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    let ids: Vec<&str> =
        body["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, vec!["qwen4-script", "AliasA", "AliasB"], "{ids:?}");
    // An alias equal to the primary id is not duplicated.
    let h3 = ScriptHarness::new("q", Some(&["qwen4-script".to_string(), "Zeta".to_string()]));
    let resp = http_get(h3.addr(), "/v1/models");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    let ids: Vec<&str> =
        body["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, vec!["qwen4-script", "Zeta"], "{ids:?}");
    h2.shutdown();
    h3.shutdown();
}

#[test]
fn reasoning_effort_none_reaches_the_real_bpe_daemon() {
    let Some(h) = RadHarness::new() else { return };
    let msgs = serde_json::json!([{"role": "user", "content": "Hi"}]);
    for alias in ["none", "minimal", "off", "medium", "max"] {
        let resp = http_post(
            h.addr(),
            "/v1/chat/completions",
            &serde_json::json!({"messages": msgs, "reasoning_effort": alias, "max_tokens": 4}).to_string(),
        );
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "alias={alias}: {resp}");
        let expected = format_qwen_chat_prompt_with_tools(msgs.as_array().unwrap(), None, Some(alias));
        if matches!(alias, "none" | "minimal" | "off") {
            assert!(expected.ends_with("<|im_start|>assistant\n<think></think>"), "{expected}");
        } else if alias == "medium" {
            assert!(expected.starts_with("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"), "{expected}");
            assert!(expected.ends_with("<|im_start|>assistant\n<think>"), "{expected}");
        } else if alias == "max" {
            assert!(expected.starts_with("<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"), "{expected}");
            assert!(expected.ends_with("<|im_start|>assistant\n<think>"), "{expected}");
        }
        assert_eq!(received_ids(&h.state), h.tok.encode(&expected), "alias={alias}");
    }
    h.shutdown();
}

#[test]
fn chat_completions_xml_tool_calls_non_streaming_and_sse() {
    let script = "<think>checking</think>Calling tool.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>";
    let h = ScriptHarness::new(script, None);
    let req = serde_json::json!({
        "model": "qwen4-script",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [tool_spec()]
    });
    // Non-streaming: reasoning_content + clean content + XML-parsed tool_calls.
    let resp = http_post(h.addr(), "/v1/chat/completions", &req.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    let msg = &body["choices"][0]["message"];
    assert_eq!(msg["reasoning_content"], "checking");
    assert_eq!(msg["content"], "Calling tool.");
    assert!(msg["tool_calls"][0]["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(msg["tool_calls"][0]["type"], "function");
    assert_eq!(msg["tool_calls"][0]["function"]["name"], "get_weather");
    let args: serde_json::Value =
        serde_json::from_str(msg["tool_calls"][0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, serde_json::json!({"city": "Paris", "unit": "celsius"}));
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");

    // SSE streaming: XML tool_call held until </tool_call> and emitted as delta.tool_calls.
    let mut req_s = req.clone();
    req_s["stream"] = serde_json::json!(true);
    let resp = http_post(h.addr(), "/v1/chat/completions", &req_s.to_string());
    assert!(resp.contains("Content-Type: text/event-stream"), "{resp}");
    let body = body_of(&resp);
    assert!(body.ends_with("data: [DONE]\n\n"), "{body:?}");
    let events: Vec<&str> = body.split("\n\n").filter(|e| e.starts_with("data: ")).collect();
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut saw_call = false;
    for ev in &events[..events.len() - 2] {
        let chunk: serde_json::Value =
            serde_json::from_str(ev.strip_prefix("data: ").unwrap()).unwrap();
        let delta = &chunk["choices"][0]["delta"];
        if let Some(r) = delta["reasoning_content"].as_str() {
            reasoning.push_str(r);
        }
        if let Some(c) = delta["content"].as_str() {
            content.push_str(c);
        }
        if let Some(calls) = delta["tool_calls"].as_array() {
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0]["index"], 0);
            assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
            assert_eq!(calls[0]["function"]["name"], "get_weather");
            let sargs: serde_json::Value =
                serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(sargs, serde_json::json!({"city": "Paris", "unit": "celsius"}));
            saw_call = true;
        }
    }
    assert_eq!(reasoning, "checking");
    assert_eq!(content, "Calling tool.");
    assert!(saw_call, "streamed XML tool_calls delta missing");
    let fin: serde_json::Value =
        serde_json::from_str(events[events.len() - 2].strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(fin["choices"][0]["finish_reason"], "tool_calls");
    h.shutdown();
}

#[test]
fn default_max_tokens_is_16384_when_omitted() {
    assert_eq!(DEFAULT_MAX_TOKENS, 16384);
    // 300 tokens (< 16384) must complete naturally with finish_reason "stop".
    let s300 = "a".repeat(300);
    let h300 = ScriptHarness::new(&s300, None);
    let resp = http_post(
        h300.addr(),
        "/v1/chat/completions",
        r#"{"model":"qwen4-script","messages":[{"role":"user","content":"go"}]}"#,
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["completion_tokens"], 300);
    assert_eq!(body["choices"][0]["message"]["content"], s300);
    h300.shutdown();

    // Explicit max_tokens=2048 still caps cleanly with finish_reason "length".
    let s2100 = "b".repeat(2100);
    let h2100 = ScriptHarness::new(&s2100, None);
    let resp = http_post(
        h2100.addr(),
        "/v1/chat/completions",
        r#"{"model":"qwen4-script","max_tokens":2048,"messages":[{"role":"user","content":"go"}]}"#,
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["usage"]["completion_tokens"], 2048);
    h2100.shutdown();
}

#[test]
fn xml_tool_call_parses_json_array_and_scalar_parameters() {
    let raw = "<function=tool_call>\n<parameter=calls>\n[{\"name\":\"terminal\",\"arguments\":{\"command\":\"ls\"}}]\n</parameter>\n<parameter=limit>\n5\n</parameter>\n<parameter=verbose>\ntrue\n</parameter>\n<parameter=note>\nhello\n</parameter>\n</function>";
    let parsed = ferrite_compat::openai::parse_tool_call_block(raw).expect("must parse XML tool call");
    assert_eq!(parsed["function"]["name"], "tool_call");
    let args: serde_json::Value =
        serde_json::from_str(parsed["function"]["arguments"].as_str().unwrap()).unwrap();
    assert!(args["calls"].is_array(), "calls must be a JSON array, got: {args}");
    assert_eq!(args["calls"][0]["name"], "terminal");
    assert_eq!(args["limit"], 5);
    assert_eq!(args["verbose"], true);
    assert_eq!(args["note"], "hello");
}

#[test]
fn sampling_params_and_thinking_budget_reach_ipc_daemon() {
    use std::sync::{Arc, Mutex};
    use ferrite_api::SamplingParams;
    use ferrite_api::uds::GeneratorWithParams;

    let sock = TempSock::new("params");
    let captured: Arc<Mutex<Option<SamplingParams>>> = Arc::new(Mutex::new(None));
    let cap_clone = captured.clone();
    let generator: GeneratorWithParams = Arc::new(
        move |_prompt: &[u32], params: SamplingParams, sink: &mut dyn FnMut(u32) -> bool| {
            *cap_clone.lock().unwrap() = Some(params);
            for &b in b"ok" {
                if !sink(b as u32) {
                    return;
                }
            }
        },
    );
    let server = FerriteIpcServer::with_generator_with_params(&sock.0, generator).unwrap();
    let compat = CompatServer::bind("127.0.0.1:0", server.path()).unwrap();

    // 1. Top-level sampling parameters.
    let req = serde_json::json!({
        "model": "any",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.05,
        "presence_penalty": 0.75,
        "thinking_token_budget": 1024,
        "max_tokens": 2048,
        "seed": 123456789u64
    });
    let resp = http_post(compat.local_addr(), "/v1/chat/completions", &req.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let got = captured.lock().unwrap().take().expect("daemon must receive SamplingParams");
    assert_eq!(got.temperature, 0.6_f32);
    assert_eq!(got.top_p, 0.95_f32);
    assert_eq!(got.top_k, 20);
    assert_eq!(got.min_p, 0.05_f32);
    assert_eq!(got.presence_penalty, 0.75_f32);
    assert_eq!(got.thinking_token_budget, 1024);
    assert_eq!(got.max_tokens, 2048);
    assert_eq!(got.seed, 123456789u64);

    // 2. Parameters nested in `extra_body` (e.g. OpenAI Python SDK clients).
    let req_extra = serde_json::json!({
        "model": "any",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.8,
        "max_completion_tokens": 512,
        "extra_body": {
            "top_p": 0.9,
            "top_k": 40,
            "min_p": 0.02,
            "presence_penalty": 1.25,
            "frequency_penalty": 0.25,
            "repetition_penalty": 1.1,
            "thinking_token_budget": 4096,
            "seed": 42
        }
    });
    let resp = http_post(compat.local_addr(), "/v1/chat/completions", &req_extra.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let got = captured.lock().unwrap().take().expect("daemon must receive SamplingParams");
    assert_eq!(got.temperature, 0.8_f32);
    assert_eq!(got.top_p, 0.9_f32);
    assert_eq!(got.top_k, 40);
    assert_eq!(got.min_p, 0.02_f32);
    assert_eq!(got.presence_penalty, 1.25_f32);
    assert_eq!(got.frequency_penalty, 0.25_f32);
    assert_eq!(got.repetition_penalty, 1.1_f32);
    assert_eq!(got.thinking_token_budget, 4096);
    assert_eq!(got.max_tokens, 512);
    assert_eq!(got.seed, 42);

    compat.shutdown();
    server.shutdown().unwrap();
}

#[test]
fn literal_im_end_string_is_stripped_in_rad_mode() {
    let Some(tok) = live_tokenizer() else { return };
    let sock = TempSock::new("lit-im-end");
    // Encode "<|im" and "_end|>" separately so the tokens are ordinary BPE pieces
    // rather than the special `<|im_end|>` token id.
    let mut emitted_ids = Vec::new();
    emitted_ids.extend(tok.encode("Hello"));
    emitted_ids.extend(tok.encode("<|im"));
    emitted_ids.extend(tok.encode("_end|>"));
    emitted_ids.extend(tok.encode("LEAK"));
    assert!(
        emitted_ids.iter().all(|id| !ferrite_compat::openai::rad_stop_ids(&tok).contains(id)),
        "test pieces must not hit stop_ids so StopSplitter is exercised"
    );

    let ids_for_gen = emitted_ids.clone();
    let generator: ferrite_api::uds::Generator =
        std::sync::Arc::new(move |_prompt: &[u32], sink: &mut dyn FnMut(u32) -> bool| {
            for &id in &ids_for_gen {
                if !sink(id) {
                    return;
                }
            }
        });
    let server = FerriteIpcServer::with_generator(&sock.0, generator).unwrap();
    let compat = CompatServer::bind_with_tokenizer(
        "127.0.0.1:0",
        server.path(),
        "qwen4-test",
        Some(tok),
    )
    .unwrap();

    // Non-streaming with reasoning_effort="off".
    let req = serde_json::json!({
        "model": "qwen4-test",
        "messages": [{"role": "user", "content": "Hi"}],
        "reasoning_effort": "off"
    });
    let resp = http_post(compat.local_addr(), "/v1/chat/completions", &req.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "Hello");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");

    // Streaming SSE with reasoning_effort="off".
    let mut req_s = req;
    req_s["stream"] = serde_json::json!(true);
    let resp = http_post(compat.local_addr(), "/v1/chat/completions", &req_s.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body = body_of(&resp);
    let events: Vec<&str> = body.split("\n\n").filter(|e| e.starts_with("data: ")).collect();
    let mut streamed = String::new();
    for ev in &events[..events.len() - 2] {
        let chunk: serde_json::Value =
            serde_json::from_str(ev.strip_prefix("data: ").unwrap()).unwrap();
        streamed.push_str(chunk["choices"][0]["delta"]["content"].as_str().unwrap_or(""));
    }
    assert_eq!(streamed, "Hello");
    assert!(!streamed.contains("<|im_end|>"));
    let fin: serde_json::Value =
        serde_json::from_str(events[events.len() - 2].strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(fin["choices"][0]["finish_reason"], "stop");

    compat.shutdown();
    server.shutdown().unwrap();
}

#[test]
fn content_length_over_64mib_returns_413_and_chunked_decoding_works() {
    let h = ScriptHarness::new("ok", None);

    // 1. Content-Length > 64 MiB -> 413 Payload Too Large immediately (without reading body).
    let huge = ferrite_compat::openai::MAX_HTTP_BODY_BYTES + 1;
    let resp = http_request(
        h.addr(),
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {huge}\r\nConnection: close\r\n\r\n"
        ),
    );
    assert!(resp.starts_with("HTTP/1.1 413 Payload Too Large"), "{resp}");

    // 2. Transfer-Encoding: chunked decodes cleanly across multiple chunks.
    let payload = r#"{"model":"qwen4-script","messages":[{"role":"user","content":"hi"}]}"#;
    let (p1, p2) = payload.split_at(24);
    let chunked_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x};ext=1\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
        p1.len(),
        p1,
        p2.len(),
        p2
    );
    let resp = http_request(h.addr(), &chunked_req);
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "ok");

    h.shutdown();
}

#[test]
fn malformed_and_unclosed_tool_calls_preserved_streaming_and_non_streaming() {
    let script = "pre <tool_call>\n{bad json\n</tool_call> mid <tool_call>\n{\"name\":\"cut\"";
    let h = ScriptHarness::new(script, None);
    let req = serde_json::json!({
        "model": "qwen4-script",
        "messages": [{"role": "user", "content": "hi"}]
    });

    // Non-streaming.
    let resp = http_post(h.addr(), "/v1/chat/completions", &req.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], script);
    assert!(body["choices"][0]["message"]["tool_calls"].is_null());
    assert_eq!(body["choices"][0]["finish_reason"], "stop");

    // Streaming SSE.
    let mut req_s = req;
    req_s["stream"] = serde_json::json!(true);
    let resp = http_post(h.addr(), "/v1/chat/completions", &req_s.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body = body_of(&resp);
    let events: Vec<&str> = body.split("\n\n").filter(|e| e.starts_with("data: ")).collect();
    let mut streamed = String::new();
    for ev in &events[..events.len() - 2] {
        let chunk: serde_json::Value =
            serde_json::from_str(ev.strip_prefix("data: ").unwrap()).unwrap();
        streamed.push_str(chunk["choices"][0]["delta"]["content"].as_str().unwrap_or(""));
    }
    assert_eq!(streamed, script);

    h.shutdown();
}

#[test]
fn stop_splitter_flush_tail_emitted_in_streaming() {
    // Ends with partial prefix "ST" of stop string "STOP" -> must NOT be dropped in SSE.
    let h = ScriptHarness::new("hello ST", None);
    let req = serde_json::json!({
        "model": "qwen4-script",
        "messages": [{"role": "user", "content": "hi"}],
        "stop": ["STOP"],
        "stream": true
    });
    let resp = http_post(h.addr(), "/v1/chat/completions", &req.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body = body_of(&resp);
    let events: Vec<&str> = body.split("\n\n").filter(|e| e.starts_with("data: ")).collect();
    let mut streamed = String::new();
    for ev in &events[..events.len() - 2] {
        let chunk: serde_json::Value =
            serde_json::from_str(ev.strip_prefix("data: ").unwrap()).unwrap();
        streamed.push_str(chunk["choices"][0]["delta"]["content"].as_str().unwrap_or(""));
    }
    assert_eq!(streamed, "hello ST");
    let fin: serde_json::Value =
        serde_json::from_str(events[events.len() - 2].strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(fin["choices"][0]["finish_reason"], "stop");
    h.shutdown();
}

#[test]
fn stop_sequences_ignored_inside_think_and_matched_outside() {
    let h = ScriptHarness::new("<think>a STOP b</think>c STOP d", None);
    let req = serde_json::json!({
        "model": "qwen4-script",
        "messages": [{"role": "user", "content": "hi"}],
        "stop": ["STOP"]
    });
    let resp = http_post(h.addr(), "/v1/chat/completions", &req.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["message"]["reasoning_content"], "a STOP b");
    assert_eq!(body["choices"][0]["message"]["content"], "c ");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    h.shutdown();
}

#[test]
fn response_format_null_text_json_object_and_prefix_overlapping_enum() {
    let h = ScriptHarness::new("12", None);

    // 1. response_format: null, {"type":"text"}, {"type":"json_object"} all succeed cleanly.
    for rf in [
        serde_json::Value::Null,
        serde_json::json!({"type": "text"}),
        serde_json::json!({"type": "json_object"}),
    ] {
        let req = serde_json::json!({
            "model": "qwen4-script",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": rf
        });
        let resp = http_post(h.addr(), "/v1/chat/completions", &req.to_string());
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "rf={rf}: {resp}");
        let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "12");
    }

    // 2. json_schema with prefix-overlapping enum [1, 12] must NOT truncate "12" to "1".
    let req = serde_json::json!({
        "model": "qwen4-script",
        "messages": [{"role": "user", "content": "pick"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "num", "schema": {"enum": [1, 12]}}
        }
    });
    let resp = http_post(h.addr(), "/v1/chat/completions", &req.to_string());
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "12");

    // 3. When Rad mode uses response_format=json_schema, prompt does NOT prefill <think>.
    if let Some(rh) = RadHarness::new() {
        let req = serde_json::json!({
            "model": "qwen4-test",
            "messages": [{"role": "user", "content": "pick"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "num", "schema": {"enum": ["ok", "no"]}}
            }
        });
        let resp = http_post(rh.addr(), "/v1/chat/completions", &req.to_string());
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        let expected_prompt = ferrite_compat::openai::format_qwen_chat_prompt_with_tools(
            &[serde_json::json!({"role": "user", "content": "pick"})],
            None,
            Some("off"),
        );
        assert!(expected_prompt.ends_with("<|im_start|>assistant\n<think></think>"));
        assert_eq!(received_ids(&rh.state), rh.tok.encode(&expected_prompt));
        rh.shutdown();
    }

    h.shutdown();
}

#[test]
fn max_tokens_le_zero_and_empty_or_oversized_prompt_return_400() {
    let h = Harness::new();

    for bad_req in [
        r#"{"prompt":"hi","max_tokens":0}"#,
        r#"{"prompt":"hi","max_tokens":-5}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":0}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":-1}"#,
        r#"{"prompt":""}"#,
        r#"{"messages":[]}"#,
    ] {
        let path = if bad_req.contains("messages") {
            "/v1/chat/completions"
        } else {
            "/v1/completions"
        };
        let resp = http_post(h.addr(), path, bad_req);
        assert!(resp.starts_with("HTTP/1.1 400 Bad Request"), "req={bad_req}: {resp}");
    }

    // Oversized prompt (> advertised_max_context()) -> 400 context_length_exceeded.
    let huge_prompt = "a".repeat(ferrite_compat::openai::DEFAULT_MAX_CONTEXT + 1);
    let oversized_req = serde_json::json!({"prompt": huge_prompt}).to_string();
    let resp = http_post(h.addr(), "/v1/completions", &oversized_req);
    assert!(resp.starts_with("HTTP/1.1 400 Bad Request"), "{resp}");
    assert!(resp.contains("context_length_exceeded"), "{resp}");

    h.shutdown();
}

#[test]
fn effort_off_streaming_vs_non_streaming_parity() {
    let script = "<think>\n\n</think>Final answer.";
    let h = ScriptHarness::new(script, None);
    let req = serde_json::json!({
        "model": "qwen4-script",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "off"
    });
    let ns_resp = http_post(h.addr(), "/v1/chat/completions", &req.to_string());
    assert!(ns_resp.starts_with("HTTP/1.1 200 OK"), "{ns_resp}");
    let ns_body: serde_json::Value = serde_json::from_str(body_of(&ns_resp)).unwrap();

    let mut req_s = req;
    req_s["stream"] = serde_json::json!(true);
    let s_resp = http_post(h.addr(), "/v1/chat/completions", &req_s.to_string());
    assert!(s_resp.starts_with("HTTP/1.1 200 OK"), "{s_resp}");
    let body = body_of(&s_resp);
    let events: Vec<&str> = body.split("\n\n").filter(|e| e.starts_with("data: ")).collect();
    let mut s_reasoning = String::new();
    let mut s_content = String::new();
    for ev in &events[..events.len() - 2] {
        let chunk: serde_json::Value =
            serde_json::from_str(ev.strip_prefix("data: ").unwrap()).unwrap();
        let delta = &chunk["choices"][0]["delta"];
        s_reasoning.push_str(delta["reasoning_content"].as_str().unwrap_or(""));
        s_content.push_str(delta["content"].as_str().unwrap_or(""));
    }
    assert_eq!(s_content, ns_body["choices"][0]["message"]["content"].as_str().unwrap());
    assert_eq!(
        s_reasoning,
        ns_body["choices"][0]["message"]["reasoning_content"].as_str().unwrap_or("")
    );
    h.shutdown();
}

#[test]
fn empty_stream_still_emits_sse_headers_finish_and_done_zero_0_byte_streams() {
    let h = ScriptHarness::new("", None);
    let resp = http_post(
        h.addr(),
        "/v1/chat/completions",
        r#"{"model":"qwen4-script","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    assert!(resp.contains("Content-Type: text/event-stream"));
    let body = body_of(&resp);
    assert!(body.ends_with("data: [DONE]\n\n"), "{body:?}");
    let events: Vec<&str> = body.split("\n\n").filter(|e| e.starts_with("data: ")).collect();
    assert_eq!(events.len(), 2);
    let fin: serde_json::Value = serde_json::from_str(events[0].strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(fin["choices"][0]["finish_reason"], "stop");
    assert_eq!(fin["usage"]["completion_tokens"], 0);
    h.shutdown();
}

#[test]
fn client_disconnect_cancels_daemon_and_stats_tracks_waiting_and_conns_limit_503() {
    use std::sync::{Arc, atomic::{AtomicBool, Ordering}};

    let sock = TempSock::new("cancel-stats");
    let cancelled_seen = Arc::new(AtomicBool::new(false));
    let cancelled_clone = cancelled_seen.clone();
    let release = Arc::new(AtomicBool::new(false));
    let release_clone = release.clone();
    let entered = Arc::new(AtomicBool::new(false));
    let entered_clone = entered.clone();

    let generator: ferrite_api::uds::Generator =
        Arc::new(move |_prompt: &[u32], sink: &mut dyn FnMut(u32) -> bool| {
            entered_clone.store(true, Ordering::Release);
            while !release_clone.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(20));
            }
            if !sink(b'x' as u32) {
                cancelled_clone.store(true, Ordering::Release);
                return;
            }
            for _ in 0..1000 {
                if !sink(b'y' as u32) {
                    cancelled_clone.store(true, Ordering::Release);
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        });
    let server = FerriteIpcServer::with_generator(&sock.0, generator).unwrap();
    let compat = CompatServer::bind_with_aliases_and_limit(
        "127.0.0.1:0",
        server.path(),
        "qwen4-test",
        None,
        None,
        2,
    )
    .unwrap();
    let addr = compat.local_addr();

    // Start a slow streaming request that blocks before token 1.
    let mut s1 = TcpStream::connect(addr).unwrap();
    let body = r#"{"messages":[{"role":"user","content":"wait"}],"stream":true}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s1.write_all(req.as_bytes()).unwrap();
    while !entered.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(5));
    }

    // While s1 is waiting for first token, /stats must show in_flight=1, waiting=1, running=0.
    let stats_resp = http_get(addr, "/stats");
    assert!(stats_resp.starts_with("HTTP/1.1 200 OK"), "{stats_resp}");
    let stats: serde_json::Value = serde_json::from_str(body_of(&stats_resp)).unwrap();
    assert_eq!(stats["in_flight"], 1);
    assert_eq!(stats["waiting"], 1);
    assert_eq!(stats["running"], 0);

    // Concurrency limit = 2: hold two connections open, third gets 503 with Retry-After: 1.
    let s2 = TcpStream::connect(addr).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    let mut s3 = TcpStream::connect(addr).unwrap();
    s3.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut resp3 = String::new();
    let _ = s3.read_to_string(&mut resp3);
    assert!(resp3.starts_with("HTTP/1.1 503 Service Unavailable"), "{resp3}");
    assert!(resp3.contains("Retry-After: 1"), "{resp3}");
    drop(s2);

    // Drop s1 before releasing tokens -> daemon must observe cancellation!
    drop(s1);
    release.store(true, Ordering::Release);
    for _ in 0..100 {
        if cancelled_seen.load(Ordering::Acquire) {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(cancelled_seen.load(Ordering::Acquire), "daemon must receive cancel on client disconnect");

    compat.shutdown();
    server.shutdown().unwrap();
}

#[test]
fn finish_info_maps_bad_request_error_and_length_for_streaming_and_non_streaming() {
    use std::sync::{Arc, atomic::{AtomicU8, Ordering}};
    use ferrite_api::protocol::{FINISH_BAD_REQUEST, FINISH_ERROR, FINISH_LENGTH};

    let sock = TempSock::new("finish-info");
    // Mode 0: FINISH_BAD_REQUEST (0 tokens)
    // Mode 1: FINISH_ERROR (0 tokens)
    // Mode 2: FINISH_ERROR (after 1 token)
    // Mode 3: FINISH_LENGTH (after 2 tokens, below request max_tokens)
    let mode = Arc::new(AtomicU8::new(0));
    let mode_clone = mode.clone();
    let generator: ferrite_api::uds::ReplyGenerator = Arc::new(move |_prompt, _params, reply| {
        match mode_clone.load(Ordering::Acquire) {
            0 => reply.set_finish(FINISH_BAD_REQUEST, "bad prompt length"),
            1 => reply.set_finish(FINISH_ERROR, "kv cache failed"),
            2 => {
                let _ = reply.send(b'a' as u32);
                reply.set_finish(FINISH_ERROR, "midstream boom");
            }
            _ => {
                let _ = reply.send_batch(&[b'h' as u32, b'i' as u32]);
                reply.set_finish(FINISH_LENGTH, "serve_max reached");
            }
        }
    });
    let server = FerriteIpcServer::with_reply_generator(&sock.0, generator).unwrap();
    let compat = CompatServer::bind("127.0.0.1:0", server.path()).unwrap();
    let addr = compat.local_addr();

    // 1. FINISH_BAD_REQUEST before token 1 -> HTTP 400 (non-stream & stream).
    mode.store(0, Ordering::Release);
    for stream in [false, true] {
        let resp = http_post(
            addr,
            "/v1/chat/completions",
            &serde_json::json!({"messages":[{"role":"user","content":"hi"}],"stream":stream}).to_string(),
        );
        assert!(resp.starts_with("HTTP/1.1 400 Bad Request"), "stream={stream}: {resp}");
        assert!(resp.contains("bad prompt length"), "{resp}");
    }

    // 2. FINISH_ERROR before token 1 -> HTTP 500 (non-stream & stream).
    mode.store(1, Ordering::Release);
    for stream in [false, true] {
        let resp = http_post(
            addr,
            "/v1/chat/completions",
            &serde_json::json!({"messages":[{"role":"user","content":"hi"}],"stream":stream}).to_string(),
        );
        assert!(resp.starts_with("HTTP/1.1 500 Internal Server Error"), "stream={stream}: {resp}");
        assert!(resp.contains("kv cache failed"), "{resp}");
    }

    // 3. FINISH_ERROR after token 1 (streaming) -> SSE error event + [DONE].
    mode.store(2, Ordering::Release);
    let resp = http_post(
        addr,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#,
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body = body_of(&resp);
    assert!(body.contains("midstream boom"), "{body}");
    assert!(body.contains(r#""type":"server_error""#), "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");

    // 4. FINISH_LENGTH -> finish_reason: "length" even with generated < max_tokens.
    mode.store(3, Ordering::Release);
    let resp = http_post(
        addr,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":100}"#,
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "hi");
    assert_eq!(body["choices"][0]["finish_reason"], "length");

    compat.shutdown();
    server.shutdown().unwrap();
}

#[test]
fn rad_token_driven_think_keeps_literal_bpe_close_tag_inside_reasoning() {
    let Some(tok) = live_tokenizer() else { return };
    let think_close_id = (0..tok.vocab_size() as u32)
        .find(|&i| tok.token_text(i) == Some("</think>"))
        .expect("</think> special id");
    let im_end_id = (0..tok.vocab_size() as u32)
        .find(|&i| tok.token_text(i) == Some("<|im_end|>"))
        .expect("<|im_end|> special id");

    // Scripted tokens: ordinary BPE text quoting `</think>` INSIDE thought, followed by
    // the real special token `think_close_id`, followed by post-think content containing
    // literal `</think>` again, then `<|im_end|>`.
    let mut scripted: Vec<u32> = Vec::new();
    scripted.extend(tok.encode_with_special_spans("User quoted </think> literally.", &[]));
    scripted.push(think_close_id);
    scripted.extend(tok.encode_with_special_spans("def has_close(s): return '</think>' in s", &[]));
    scripted.push(im_end_id);

    let sock = TempSock::new("rad_tok_think");
    let scripted_arc = std::sync::Arc::new(scripted);
    let generator: ferrite_api::uds::Generator = std::sync::Arc::new(move |_prompt, sink| {
        for &t in scripted_arc.iter() {
            if !sink(t) {
                break;
            }
        }
    });
    let server = FerriteIpcServer::with_generator(&sock.0, generator).unwrap();
    let compat =
        CompatServer::bind_with_tokenizer("127.0.0.1:0", &sock.0, "qwen4", Some(tok)).unwrap();
    let addr = compat.local_addr();

    // 1. Non-streaming: literal `</think>` inside thought stays in reasoning_content;
    //    content starts cleanly after real special token `think_close_id`.
    let resp = http_post(
        addr,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"The token </think> is literal."}],"stream":false}"#,
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
    let body: serde_json::Value = serde_json::from_str(body_of(&resp)).unwrap();
    assert_eq!(body["choices"][0]["message"]["reasoning_content"], "User quoted </think> literally.");
    assert_eq!(body["choices"][0]["message"]["content"], "def has_close(s): return '</think>' in s");

    // 2. Streaming SSE: identical split between delta.reasoning_content and delta.content.
    let sresp = http_post(
        addr,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"The token </think> is literal."}],"stream":true}"#,
    );
    assert!(sresp.starts_with("HTTP/1.1 200 OK"), "{sresp}");
    let mut r_acc = String::new();
    let mut c_acc = String::new();
    for line in body_of(&sresp).lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            let ev: serde_json::Value = serde_json::from_str(data).unwrap();
            let delta = &ev["choices"][0]["delta"];
            if let Some(r) = delta.get("reasoning_content").and_then(|v| v.as_str()) {
                r_acc.push_str(r);
            }
            if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                c_acc.push_str(c);
            }
        }
    }
    assert_eq!(r_acc, "User quoted </think> literally.");
    assert_eq!(c_acc, "def has_close(s): return '</think>' in s");

    compat.shutdown();
    server.shutdown().unwrap();
}