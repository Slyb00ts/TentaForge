// =============================================================================
// File: isolated_converter.rs
// Description: The converter as a process: an empty environment, a refusal that stays inside it,
//              and a data-only document that really converts.
// Example: cargo test -p tenta-model-runtime --test isolated_converter
// =============================================================================

//! The unit tests in `src/tests.rs` exercise the reader. This one exercises the *boundary*: that
//! the reader runs in another process, that the process refuses to run with an environment, and
//! that a refused checkpoint's bytes do not come back across the pipe.

use std::path::{Path, PathBuf};
use std::process::Command;
use tenta_model_runtime::{
    ConvertedCheckpoint, IsolatedConverter, ModelRuntimeRefusal, default_conversion_allowlist,
};

const CONVERTER: &str = env!("CARGO_BIN_EXE_tenta-checkpoint-converter");

/// A marker no report may ever contain: if it comes back, the child leaked its input.
const MARKER: &str = "secret-payload-marker";

fn scratch(name: &str) -> PathBuf {
    // One directory per process: two test runs that share a target directory (for instance two
    // gates started together) must not write the same fixture file while the other's converter
    // is reading it, which showed up as a "Truncated, offset 0" refusal.
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("isolated-converter")
        .join(std::process::id().to_string());
    std::fs::create_dir_all(&directory).expect("the target temporary directory is writable");
    directory.join(name)
}

fn push_text(stream: &mut Vec<u8>, text: &str) {
    stream.push(0x8c);
    stream.push(u8::try_from(text.len()).expect("fixture strings are short"));
    stream.extend_from_slice(text.as_bytes());
}

fn data_only_document() -> Vec<u8> {
    let mut stream = vec![0x80, 0x04, b'}'];
    push_text(&mut stream, "tensors");
    stream.push(b'}');
    push_text(&mut stream, "weight");
    stream.push(b'}');
    push_text(&mut stream, "dtype");
    push_text(&mut stream, "float16");
    stream.push(b's');
    push_text(&mut stream, "shape");
    stream.push(b']');
    stream.push(b'(');
    stream.push(b'K');
    stream.push(4);
    stream.push(b'e');
    stream.push(b's');
    push_text(&mut stream, "data_offset");
    stream.push(b'K');
    stream.push(0);
    stream.push(b's');
    push_text(&mut stream, "byte_len");
    stream.push(b'K');
    stream.push(8);
    stream.push(b's');
    stream.push(b's');
    stream.push(b's');
    push_text(&mut stream, "metadata");
    stream.push(b'}');
    push_text(&mut stream, "note");
    push_text(&mut stream, MARKER);
    stream.push(b's');
    stream.push(b's');
    stream.push(b'.');
    stream
}

/// The shape a stock `torch.save` file has: a global, then the call that would run it. The marker
/// sits in the stream before both, so a leak would be visible.
fn executable_document() -> Vec<u8> {
    let mut stream = vec![0x80, 0x04];
    push_text(&mut stream, MARKER);
    push_text(&mut stream, "torch._utils");
    push_text(&mut stream, "_rebuild_tensor_v2");
    stream.push(0x93); // STACK_GLOBAL
    stream.push(b')');
    stream.push(b'R'); // REDUCE
    stream.push(b'.');
    stream
}

#[test]
fn a_data_only_checkpoint_converts_in_a_separate_process() {
    let path = scratch("data-only.pkl");
    std::fs::write(&path, data_only_document()).expect("the fixture is written");

    let converted: ConvertedCheckpoint = IsolatedConverter::at(PathBuf::from(CONVERTER))
        .convert(&path, &default_conversion_allowlist())
        .expect("a data-only document converts");

    assert_eq!(converted.tensors().len(), 1);
    let tensor = converted.tensors().first().expect("one tensor");
    assert_eq!(tensor.name(), "weight");
    assert_eq!(tensor.dtype(), "float16");
    assert_eq!(tensor.shape(), &[4]);
    assert_eq!(tensor.byte_len(), 8);
    assert!(converted.opcodes() > 5);

    // The report carries the hash of the bytes, and it is the hash of the file the parent wrote.
    let expected = {
        use sha2::Digest as _;
        let mut hasher = sha2::Sha256::new();
        hasher.update(data_only_document());
        let digest: [u8; 32] = hasher.finalize().into();
        digest
    };
    assert_eq!(converted.input_sha256(), &expected);
    assert_eq!(converted.input_bytes(), data_only_document().len() as u64);
}

#[test]
fn pickle_checkpoint_never_executes_and_never_leaves_the_child() {
    let path = scratch("executable.pkl");
    let document = executable_document();
    std::fs::write(&path, &document).expect("the fixture is written");

    // Through the isolated converter: a refusal, not a conversion.
    let refusal = IsolatedConverter::at(PathBuf::from(CONVERTER))
        .convert(&path, &default_conversion_allowlist())
        .expect_err("a checkpoint that names a global must be refused");
    let ModelRuntimeRefusal::ConverterProcessFailed { reason } = &refusal else {
        panic!("expected the converter to report a refusal, got {refusal:?}");
    };
    assert!(
        reason.contains("GlobalReference"),
        "the refusal must say which capability the file was reaching for: {reason}"
    );
    assert!(
        !reason.contains(MARKER),
        "the refusal carried a string out of the checkpoint: {reason}"
    );

    // And at the raw boundary: whatever the child wrote to its pipes, none of it is the input.
    let output = Command::new(CONVERTER)
        .arg(&path)
        .arg("float32")
        .env_clear()
        .output()
        .expect("the converter runs");
    assert!(
        !output.status.success(),
        "the child must exit non-zero on a refusal"
    );
    let stdout = String::from_utf8(output.stdout).expect("the report is utf-8");
    assert!(stdout.starts_with("tenta-checkpoint-converter/1\n"));
    assert!(stdout.contains("status=refused"));
    assert!(
        !stdout.contains(MARKER),
        "the child wrote part of the checkpoint to stdout: {stdout}"
    );
    assert!(
        !output
            .stderr
            .windows(MARKER.len())
            .any(|window| window == MARKER.as_bytes()),
        "the child wrote part of the checkpoint to stderr"
    );
    assert!(
        stdout.is_ascii(),
        "the report grammar is ascii, so no byte of a checkpoint can ride in it"
    );
}

#[test]
fn the_converter_refuses_to_run_with_an_environment() {
    let path = scratch("data-only.pkl");
    std::fs::write(&path, data_only_document()).expect("the fixture is written");

    // Started by hand, inheriting whatever the shell had: refused before the file is opened.
    let output = Command::new(CONVERTER)
        .arg(&path)
        .arg("float16")
        .env_clear()
        .env("AWS_SECRET_ACCESS_KEY", "not-really")
        .output()
        .expect("the converter runs");
    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).expect("the report is utf-8");
    assert!(stdout.contains("status=refused"));
    assert!(stdout.contains("empty environment"));

    // Started the only sanctioned way, it converts — so the refusal is about the environment and
    // not about the file.
    assert!(
        IsolatedConverter::at(PathBuf::from(CONVERTER))
            .convert(&path, &default_conversion_allowlist())
            .is_ok()
    );
}

#[test]
fn the_converter_refuses_a_checkpoint_larger_than_it_will_read() {
    let path = scratch("oversized.pkl");
    // One byte past the bound, written as a sparse file so the test costs no real bytes.
    let file = std::fs::File::create(&path).expect("the fixture is created");
    file.set_len(tenta_model_runtime::MAX_CHECKPOINT_BYTES + 1)
        .expect("the length is settable");
    drop(file);

    let refusal = IsolatedConverter::at(PathBuf::from(CONVERTER))
        .convert(&path, &default_conversion_allowlist())
        .expect_err("an oversized checkpoint must be refused");
    let ModelRuntimeRefusal::ConverterProcessFailed { reason } = &refusal else {
        panic!("expected a converter refusal, got {refusal:?}");
    };
    assert!(
        reason.contains("admitted size"),
        "the refusal must name the bound: {reason}"
    );
}

/// Chapter 19 asks the converter for a *size* limit. A checkpoint that is not a regular file has no
/// size to check: `fs::metadata` on a fifo or a character device reports zero and the bytes keep
/// coming. Before the fix this test could not be written — the converter read `/dev/zero` until the
/// allocator gave up, roughly sixteen times past the bound.
///
/// The refusal names the file type rather than the size, which is the honest answer: the input was
/// refused for what it is, not for how big it turned out to be.
#[cfg(unix)]
#[test]
fn the_converter_refuses_an_input_that_is_not_a_regular_file() {
    let refusal = IsolatedConverter::at(PathBuf::from(CONVERTER))
        .convert(Path::new("/dev/zero"), &default_conversion_allowlist())
        .expect_err("a character device is not a checkpoint");
    let ModelRuntimeRefusal::ConverterProcessFailed { reason } = &refusal else {
        panic!("expected a converter refusal, got {refusal:?}");
    };
    assert!(
        reason.contains("regular file"),
        "the refusal must say what was wrong with the input: {reason}"
    );
}

/// The same gap through a symlink, which is the shape that defeats a stat taken on the path: the
/// path is a symlink to a character device, so `fs::metadata` answers about the device and
/// `fs::read` reads it. The check is taken on the opened handle, so what the symlink points at is
/// what is judged.
#[cfg(unix)]
#[test]
fn the_converter_refuses_a_symlink_that_leads_out_of_the_regular_files() {
    let path = scratch("symlink-to-device.pkl");
    let _ = std::fs::remove_file(&path);
    std::os::unix::fs::symlink("/dev/zero", &path).expect("the symlink is created");

    let refusal = IsolatedConverter::at(PathBuf::from(CONVERTER))
        .convert(&path, &default_conversion_allowlist())
        .expect_err("a symlink to a character device is not a checkpoint");
    let ModelRuntimeRefusal::ConverterProcessFailed { reason } = &refusal else {
        panic!("expected a converter refusal, got {refusal:?}");
    };
    assert!(
        reason.contains("regular file"),
        "the refusal must say what was wrong with the input: {reason}"
    );
}
