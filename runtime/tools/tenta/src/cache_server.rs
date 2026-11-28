// =============================================================================
// File: cache_server.rs
// Description: `tenta cache-server`: the remote prefix cache server (ADR-0054 decision 7) as a
//              command. It needs no model and no device: it stores sealed bytes under addresses.
// Example: tenta cache-server --listen 0.0.0.0:7800 --dir /var/cache/tenta --size 200GiB --secret-file ~/.tenta-cache.secret
// =============================================================================

use std::ffi::OsString;
use std::io;
use std::path::PathBuf;
use std::process::ExitCode;
use tenta_serving::prefix_cache_server::{CacheServer, ServerConfig};

const USAGE: &str = "\
usage: tenta cache-server --listen <host:port> --dir <path> --size <size> --secret-file <path>

  --listen <host:port>   where to listen (e.g. 0.0.0.0:7800)
  --dir <path>           where sealed entries are kept (created 0700); kept across restarts
  --size <size>          the most bytes the directory holds, least recently used out first
                         (a number of bytes, or one followed by KiB, MiB or GiB)
  --secret-file <path>   32 bytes (or 64 hex digits) of shared secret in an owner-only file: the
                         clients' `--prefix-cache-remote-secret-file`. Every client proves it holds
                         it before it is answered, and so does this server

The server holds sealed bytes it cannot open: entry keys are wrapped under the cluster key
(`--prefix-cache-remote-key-file` of the serving processes), which this command is never given.
";

struct Arguments {
    listen: String,
    directory: PathBuf,
    size: u64,
    secret: PathBuf,
}

fn parse(words: Vec<OsString>) -> io::Result<Arguments> {
    let invalid = |message: String| io::Error::new(io::ErrorKind::InvalidInput, message);
    let (mut listen, mut directory, mut size, mut secret) = (None, None, None, None);
    let mut words = words.into_iter();
    while let Some(word) = words.next() {
        let flag = word.to_string_lossy().into_owned();
        let mut value = |flag: &str| {
            words
                .next()
                .ok_or_else(|| invalid(format!("{flag} needs a value")))
        };
        match flag.as_str() {
            "--listen" => listen = Some(value(&flag)?.to_string_lossy().into_owned()),
            "--dir" => directory = Some(PathBuf::from(value(&flag)?)),
            "--size" => size = Some(value(&flag)?.to_string_lossy().into_owned()),
            "--secret-file" => secret = Some(PathBuf::from(value(&flag)?)),
            other => return Err(invalid(format!("tenta cache-server does not know {other}"))),
        }
    }
    let need = |name: &str| invalid(format!("tenta cache-server needs {name}"));
    let size = crate::prefix_size_of(Some(&size.ok_or_else(|| need("--size"))?), "--size")?;
    if size == 0 {
        return Err(invalid(
            "--size 0 keeps nothing: a cache server with no size is a server that does nothing"
                .to_owned(),
        ));
    }
    Ok(Arguments {
        listen: listen.ok_or_else(|| need("--listen"))?,
        directory: directory.ok_or_else(|| need("--dir"))?,
        size,
        secret: secret.ok_or_else(|| need("--secret-file"))?,
    })
}

/// Runs the command until the process ends.
pub(crate) fn run(words: Vec<OsString>) -> ExitCode {
    if words.iter().any(|word| word == "--help" || word == "-h") {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let started = parse(words).and_then(|arguments| {
        let secret = tenta_serving::prefix_persist::read_secret_file(&arguments.secret)
            .map_err(|reason| io::Error::new(io::ErrorKind::InvalidInput, reason))?;
        let config = ServerConfig::new(arguments.directory.clone(), arguments.size, secret);
        let server = CacheServer::start(arguments.listen.as_str(), config)?;
        println!(
            "tenta cache-server listening={} dir={} size={}",
            server.local_addr(),
            arguments.directory.display(),
            arguments.size
        );
        Ok(server)
    });
    match started {
        Ok(server) => {
            server.wait();
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("tenta cache-server: {error}\n\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}
