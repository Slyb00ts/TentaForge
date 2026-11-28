// =============================================================================
// File: guard_tests.rs
// Description: Keeps the crate's unsafe set closed: which modules may hold `unsafe` at all, that the pool holds exactly one block (the lifetime erasure) the bands their Sync impl and two slice blocks, and the columns their Sync impl and one slice block, each with a SAFETY comment.
// Example: cargo test -p tenta-cpu-simd guard
// =============================================================================

use std::fs;
use std::path::Path;

/// Modules allowed to contain `unsafe`, and why: the dispatch entries, the lane intrinsics, the
/// pool's erasure, the affinity system call, the disjoint output cells, and the zeroed buffer's
/// ownership, the scratch slots' once-each claim, the `CPUID` cache-parameter queries (an instruction every x86-64 processor has, asked only for leaves
/// the processor reports it implements), the three `kernel32` calls of the Windows topology and pinning (`win32.rs`, owner-approved 2026-11-05, nothing else on Windows),
/// and the W4A8 expert product's lane intrinsics (`x86_w4a8.rs`, `neon_w4a8.rs`, TF-P02-138 F2a).
const ALLOWED: [&str; 15] = [
    "bands.rs",
    "columns.rs",
    "isa.rs",
    "x86.rs",
    "x86_pixel.rs",
    "x86_w4a8.rs",
    "neon.rs",
    "neon_pixel.rs",
    "neon_w4a8.rs",
    "pool.rs",
    "affinity.rs",
    "memory.rs",
    "scratch.rs",
    "cpuid_cache.rs",
    "win32.rs",
];

fn sources() -> Vec<(String, String)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "rs") {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            out.push((name, fs::read_to_string(&path).unwrap()));
        }
    }
    out
}

/// Lines of code (not comments) that open an `unsafe` block or declare `unsafe` items, outside
/// test modules (`#[cfg(test)]` and everything after it in the file).
fn unsafe_lines(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let code = line.trim_start();
        if code.starts_with("#[cfg(test)]") {
            break;
        }
        if code.starts_with("//") {
            continue;
        }
        let code = code.split("//").next().unwrap_or("");
        let words: Vec<&str> = code
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .collect();
        if words.contains(&"unsafe") && !code.contains("\"") {
            out.push((number + 1, line.to_owned()));
        }
    }
    out
}

#[test]
fn unsafe_lives_only_in_the_reviewed_modules() {
    for (name, text) in sources() {
        if name == "guard_tests.rs" {
            continue;
        }
        let lines = unsafe_lines(&text);
        if !ALLOWED.contains(&name.as_str()) {
            assert!(lines.is_empty(), "{name} holds unsafe: {lines:?}");
        }
    }
}

#[test]
fn every_unsafe_block_has_a_safety_comment() {
    for (name, text) in sources() {
        if name == "guard_tests.rs" {
            continue;
        }
        let all: Vec<&str> = text.lines().collect();
        for (number, line) in unsafe_lines(&text) {
            // The comment is on one of the lines above the statement holding the block.
            let window = all[number.saturating_sub(8)..number].join("\n");
            assert!(
                window.contains("SAFETY:"),
                "{name}:{number} `{line}` has no SAFETY comment"
            );
        }
    }
}

#[test]
fn the_pool_has_exactly_one_unsafe_block() {
    let pool = sources()
        .into_iter()
        .find(|(name, _)| name == "pool.rs")
        .unwrap()
        .1;
    let lines = unsafe_lines(&pool);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].1.contains("unsafe { &*pointer }"));
}

#[test]
fn the_bands_have_exactly_the_sync_impl_and_two_slices() {
    let bands = sources()
        .into_iter()
        .find(|(name, _)| name == "bands.rs")
        .unwrap()
        .1;
    let lines = unsafe_lines(&bands);
    assert_eq!(lines.len(), 3, "{lines:?}");
    assert!(
        lines[0]
            .1
            .contains("unsafe impl Sync for PlaneSplit<'_> {}")
    );
    assert!(
        lines[1]
            .1
            .contains("unsafe { std::slice::from_raw_parts_mut(pointer, self.span.len()) }")
    );
    assert!(
        lines[2]
            .1
            .contains("unsafe { std::slice::from_raw_parts_mut(pointer, len) }")
    );
}

#[test]
fn the_columns_have_exactly_the_sync_impl_and_one_slice() {
    let columns = sources()
        .into_iter()
        .find(|(name, _)| name == "columns.rs")
        .unwrap()
        .1;
    let lines = unsafe_lines(&columns);
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        lines[0]
            .1
            .contains("unsafe impl Sync for ColumnSplit<'_> {}")
    );
    assert!(
        lines[1]
            .1
            .contains("unsafe { std::slice::from_raw_parts_mut(pointer, len) }")
    );
}

#[test]
fn the_scratch_slots_have_exactly_the_sync_impl_and_one_dereference() {
    let scratch = sources()
        .into_iter()
        .find(|(name, _)| name == "scratch.rs")
        .unwrap()
        .1;
    let lines = unsafe_lines(&scratch);
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        lines[0]
            .1
            .contains("unsafe impl<S: Send> Sync for ScratchSlots<'_, S> {}")
    );
    assert!(lines[1].1.contains("unsafe { pointer.as_mut() }"));
}
