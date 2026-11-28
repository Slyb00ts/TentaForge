// =============================================================================
// File: shutdown.rs
// Description: A signal ends a running `tenta` server promptly, even one launched with SIGINT
//              ignored (a background job of a non-interactive shell), as the AMD box launched
//              `tenta serve` on 2026-11-12 and then could not stop it with `kill -INT`.
// Example: cargo test -p tenta --test shutdown
// =============================================================================

#![cfg(unix)]

use std::io::{BufRead, BufReader};
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const BOUND: Duration = Duration::from_secs(5);

/// Starts `tenta cache-server` (a real accept loop with the main thread waiting on it, the shape
/// of the stuck process) with `SIGINT` ignored and `SIGTERM` blocked in its inherited state,
/// serves it one connection, signals it and returns how long it took to end.
fn signalled_server_ends(signal: &str) -> (Duration, Option<i32>) {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::process::ExitStatusExt;

    let directory = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("shutdown-{signal}-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("a scratch directory");
    let secret = directory.join("secret");
    std::fs::write(&secret, [7u8; 32]).expect("the secret file");
    std::fs::set_permissions(&secret, std::fs::Permissions::from_mode(0o600)).expect("0600");

    // A non-interactive shell's background job inherits SIGINT ignored; `trap '' INT` is that.
    let mut child = Command::new("sh")
        .arg("-c")
        .arg("trap '' INT; exec \"$0\" \"$@\"")
        .arg(env!("CARGO_BIN_EXE_tenta"))
        .args([
            "cache-server",
            "--listen",
            "127.0.0.1:0",
            "--size",
            "1MiB",
            "--dir",
        ])
        .arg(directory.join("cache"))
        .arg("--secret-file")
        .arg(&secret)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("tenta starts");
    let mut line = String::new();
    BufReader::new(child.stdout.take().expect("stdout"))
        .read_line(&mut line)
        .expect("the listening line");
    let address = line
        .split_whitespace()
        .find_map(|word| word.strip_prefix("listening="))
        .unwrap_or_else(|| panic!("no listening address in {line:?}"))
        .to_owned();

    // One request: the acceptor takes the connection and the server keeps listening.
    drop(TcpStream::connect(&address).expect("the server accepts"));
    std::thread::sleep(Duration::from_millis(200));

    let sent = Instant::now();
    let status = Command::new("kill")
        .arg(format!("-{signal}"))
        .arg(child.id().to_string())
        .status()
        .expect("kill runs");
    assert!(status.success(), "kill -{signal} reached the process");
    let ended = loop {
        if let Some(status) = child.try_wait().expect("wait") {
            break status;
        }
        if sent.elapsed() > BOUND {
            let _ = child.kill();
            let _ = child.wait();
            panic!("the server was still running {BOUND:?} after {signal}");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let _ = std::fs::remove_dir_all(&directory);
    (sent.elapsed(), ended.signal())
}

#[test]
fn sigint_ends_a_server_that_was_started_with_sigint_ignored() {
    let (took, by) = signalled_server_ends("INT");
    assert!(took < BOUND, "ended in {took:?}");
    assert_eq!(by, Some(2), "ended by the signal");
}

#[test]
fn sigterm_ends_a_running_server() {
    let (took, by) = signalled_server_ends("TERM");
    assert!(took < BOUND, "ended in {took:?}");
    assert_eq!(by, Some(15), "ended by the signal");
}
