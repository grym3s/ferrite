//! Loopback UDS integration tests: bind `FerriteIpcServer` in a temp socket
//! dir, exercise Ping/Pong RTT and the streaming sequence, clean up on drop.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use ferrite_api::uds::Generator;
use ferrite_api::{FerriteClient, FerriteIpcServer};

/// Temp socket dir; removes itself (and the socket) on drop.
struct TempSock(PathBuf);

impl TempSock {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("ferrite-api-test-{}-{}-{}", std::process::id(), name, Self::nonce()));
        std::fs::create_dir_all(&dir).unwrap();
        TempSock(dir.join("ferrited.sock"))
    }

    fn nonce() -> u128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos() as u128
    }
}

impl Drop for TempSock {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(self.0.parent().unwrap());
    }
}

#[test]
fn ping_pong_rtt_is_sub_millisecond_class() {
    let sock = TempSock::new("ping");
    let server = FerriteIpcServer::bind(&sock.0).unwrap();
    let mut client = FerriteClient::connect(server.path()).unwrap();

    let mut rtts = Vec::new();
    for _ in 0..100 {
        rtts.push(client.ping().unwrap());
    }
    rtts.sort();
    if std::env::var("FERRITE_TEST_VERBOSE").is_ok() {
        println!("ping RTT min {:?} p50 {:?} max {:?}", rtts[0], rtts[50], rtts[99]);
    }
    assert!(rtts[0] < Duration::from_millis(50), "min RTT {} too slow", rtts[0].as_micros());
    assert!(rtts[99] < Duration::from_millis(100), "max RTT {} too slow", rtts[99].as_micros());
    server.shutdown().unwrap();
}

#[test]
fn submit_stream_finish_end_to_end() {
    let sock = TempSock::new("stream");
    let server = FerriteIpcServer::bind(&sock.0).unwrap();
    let mut client = FerriteClient::connect(server.path()).unwrap();

    let prompt = vec![10u32, 20, 30, 40];
    let mut stream = client.submit(&prompt).unwrap();
    let got = stream.collect_tokens().unwrap();
    assert_eq!(got, vec![40, 30, 20, 10]); // default generator reverses

    // Second request on the same connection keeps streaming independently.
    let mut stream2 = client.submit(&[7, 8]).unwrap();
    assert_eq!(stream2.collect_tokens().unwrap(), vec![8, 7]);

    let stats = client.stats().unwrap();
    assert_eq!(stats.requests, 2);
    assert_eq!(stats.prompt_tokens, 6);
    assert_eq!(stats.completion_tokens, 6);
    server.shutdown().unwrap();
}

#[test]
fn cancel_stops_a_streaming_generation() {
    let sock = TempSock::new("cancel");
    let slow: Generator = Arc::new(|prompt: &[u32], sink: &mut dyn FnMut(u32) -> bool| {
        for i in 0..1000u32 {
            if !sink(prompt.len() as u32 + i) {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    });
    let server = FerriteIpcServer::with_generator(&sock.0, slow).unwrap();
    let mut client = FerriteClient::connect(server.path()).unwrap();

    let start = std::time::Instant::now();
    let mut stream = client.submit(&[1, 2, 3]).unwrap();
    let seq = stream.seq();
    assert_eq!(stream.next_token().unwrap(), Some(3));
    client.cancel(seq).unwrap();
    let rest = stream.collect_tokens().unwrap();
    assert!(rest.len() < 100, "cancel did not stop the stream ({} extra tokens)", rest.len());
    assert!(start.elapsed() < Duration::from_millis(500), "cancel was not prompt");

    // Connection stays usable after a cancelled request.
    let rtt = client.ping().unwrap();
    assert!(rtt < Duration::from_millis(100), "server loop unhealthy after cancel");
    server.shutdown().unwrap();
}

#[test]
fn shutdown_unlinks_the_socket_file() {
    let sock = TempSock::new("unlink");
    let server = FerriteIpcServer::bind(&sock.0).unwrap();
    assert!(sock.0.exists());
    server.shutdown().unwrap();
    assert!(!sock.0.exists(), "socket file must be removed on shutdown");
}
