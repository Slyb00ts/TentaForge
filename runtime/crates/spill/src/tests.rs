// =============================================================================
// File: tests.rs
// Description: The spill file, the handoff ledger and the per-leaf staging check, held without a
//              device.
// =============================================================================

use super::*;
use std::io;
use tenta_execution_artifact::ChunkDigest;

fn leaves_of(bytes: &[u8]) -> Vec<ChunkDigest> {
    tenta_execution_artifact::chunk_leaves_parallel(bytes, 2)
}

/// A unit of two tensors with a gap between them and a gap after the second.
fn a_unit(first: &[u8], second: &[u8]) -> DiskUnit {
    DiskUnit {
        start: 1000,
        end: 1000 + 64 + first.len() as u64 + 128 + second.len() as u64 + 32,
        file_offset: 0,
        tensors: vec![
            StagedTensor {
                name: "blk.9.ffn_up".to_owned(),
                offset: 1000 + 64,
                length: first.len() as u64,
                leaves: leaves_of(first),
            },
            StagedTensor {
                name: "blk.9.ffn_down".to_owned(),
                offset: 1000 + 64 + first.len() as u64 + 128,
                length: second.len() as u64,
                leaves: leaves_of(second),
            },
        ],
    }
}

fn laid_out(unit: &DiskUnit, first: &[u8], second: &[u8], gap: u8) -> Vec<u8> {
    let mut bytes = vec![gap; unit.length() as usize];
    let at = |tensor: &StagedTensor| (tensor.offset - unit.start) as usize;
    bytes[at(&unit.tensors[0])..at(&unit.tensors[0]) + first.len()].copy_from_slice(first);
    bytes[at(&unit.tensors[1])..at(&unit.tensors[1]) + second.len()].copy_from_slice(second);
    bytes
}

/// **The handoff rule, with no card**: a slot the plan being built names, or a submission not
/// yet seen complete names, is never claimed; completion frees it; a plan never submitted frees
/// its slots at the next pass; a submission never seen complete refuses every later pass.
#[test]
fn no_slot_is_rewritten_before_the_submission_that_read_it_completes() {
    let mut ledger = SlotLedger::default();
    assert!(ledger.begin_pass(), "a first pass");
    // Units 0 and 1 fill the two slots for plan 0.
    assert!(!ledger.needs_flush(0));
    assert!(ledger.claim(0).expect("slot 0 free"));
    ledger.staged(0);
    assert!(ledger.claim(1).expect("slot 1 free"));
    ledger.staged(1);
    assert_eq!((ledger.named(0), ledger.named(1)), (Some(0), Some(1)));
    // Unit 2 wants slot 0, which plan 0 names: the engine must flush, and a claim is refused.
    assert!(ledger.needs_flush(2));
    assert!(ledger.claim(2).is_err());
    // A completion no submission was handed for releases nothing.
    ledger.completed();
    assert_eq!((ledger.named(0), ledger.named(1)), (Some(0), Some(1)));
    assert!(ledger.claim(2).is_err());
    // Handed to the queue and not yet complete: still refused.
    ledger.submitting();
    assert!(ledger.claim(2).is_err());
    assert!(ledger.claim(3).is_err());
    // Seen complete: both slots are free, and plan 1 names nothing yet.
    ledger.completed();
    assert_eq!((ledger.named(0), ledger.named(1)), (None, None));
    assert!(!ledger.needs_flush(2));
    assert!(ledger.claim(2).expect("slot 0 free again"));
    ledger.staged(2);
    assert_eq!(ledger.named(2), Some(0));
    assert_eq!(ledger.named(0), None, "unit 0's bytes are gone from slot 0");
    // Unit 1 is still in slot 1 from a completed submission: named again, not read again.
    assert!(!ledger.claim(1).expect("slot 1 holds unit 1"));
    ledger.staged(1);
    assert_eq!(ledger.named(1), Some(1));
    // A plan built and never submitted: the next pass frees its slots, since no card read them.
    assert!(ledger.begin_pass(), "an unsubmitted plan is released");
    assert_eq!((ledger.named(2), ledger.named(1)), (None, None));
    assert!(ledger.claim(0).expect("slot 0 free"));
    ledger.staged(0);
    // A submission never seen complete: every later pass is refused.
    ledger.submitting();
    assert!(!ledger.begin_pass());
    assert!(ledger.claim(2).is_err());
}

#[test]
fn a_unit_whose_leaves_match_passes_and_its_gaps_are_zeroed() {
    let first: Vec<u8> = (0..(3 << 20) + 17).map(|at| (at % 251) as u8).collect();
    let second: Vec<u8> = (0..5000).map(|at| (at % 13) as u8).collect();
    let unit = a_unit(&first, &second);
    let bytes = laid_out(&unit, &first, &second, 0xAB);
    let mut slot = vec![0x5A_u8; bytes.len()];
    stage_into(&unit, &bytes, &mut slot).expect("verified");
    assert_eq!(slot, laid_out(&unit, &first, &second, 0));
}

/// **A unit read straight into its slot is checked where it lies**: matching leaves pass and the
/// gaps are zeroed, exactly [`stage_into`]'s slot; a flipped byte is refused naming its tensor and
/// leaf **and the slot is left all zeros**, the matching leaves beside it too, so no byte of a
/// layer that did not match stays where a pass could read it.
///
/// Mutation: leave the slot as read on a refusal, or skip a leaf's digest when no source buffer is
/// given: this fails.
#[test]
fn a_unit_checked_in_place_passes_or_leaves_its_slot_zeroed() {
    let first: Vec<u8> = (0..(3 << 20) + 17).map(|at| (at % 251) as u8).collect();
    let second: Vec<u8> = (0..5000).map(|at| (at % 13) as u8).collect();
    let unit = a_unit(&first, &second);
    let mut slot = laid_out(&unit, &first, &second, 0xAB);
    stage_in_place(&unit, &mut slot).expect("verified where it lies");
    assert_eq!(slot, laid_out(&unit, &first, &second, 0));
    let first_at = 64;
    let second_at = 64 + first.len() + 128;
    for (flip, tensor, leaf) in [
        (first_at + (1 << 20) + 5, "blk.9.ffn_up", 1),
        (second_at + 4999, "blk.9.ffn_down", 0),
    ] {
        let mut slot = laid_out(&unit, &first, &second, 0xAB);
        slot[flip] ^= 0x01;
        let error = stage_in_place(&unit, &mut slot).expect_err("refused");
        let mismatch = error
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<StagedLeafMismatch>())
            .expect("a typed mismatch");
        assert_eq!(
            mismatch,
            &StagedLeafMismatch {
                tensor: tensor.to_owned(),
                leaf,
            }
        );
        assert!(
            slot.iter().all(|byte| *byte == 0),
            "a refused slot keeps no byte of the layer"
        );
    }
    // a manifest with another count of leaves is refused before any leaf is read, the slot zeroed
    let mut longer = a_unit(&first, &second);
    longer.tensors[1].leaves.push([0; 32]);
    let mut slot = laid_out(&unit, &first, &second, 0xAB);
    stage_in_place(&longer, &mut slot).expect_err("a leaf count");
    assert!(slot.iter().all(|byte| *byte == 0));
}

/// **A flipped byte is refused with the tensor and the leaf it is in, and nothing is said to
/// pass** — in the first leaf, a middle leaf and the ragged last one, of either tensor.
#[test]
fn a_flipped_byte_is_refused_naming_its_tensor_and_leaf() {
    let first: Vec<u8> = (0..(3 << 20) + 17).map(|at| (at % 251) as u8).collect();
    let second: Vec<u8> = (0..5000).map(|at| (at % 13) as u8).collect();
    let unit = a_unit(&first, &second);
    let base = laid_out(&unit, &first, &second, 0);
    let first_at = 64;
    let second_at = 64 + first.len() + 128;
    for (flip, tensor, leaf) in [
        (first_at, "blk.9.ffn_up", 0),
        (first_at + (1 << 20) + 5, "blk.9.ffn_up", 1),
        (first_at + (3 << 20) + 16, "blk.9.ffn_up", 3),
        (second_at + 4999, "blk.9.ffn_down", 0),
    ] {
        let mut bytes = base.clone();
        bytes[flip] ^= 0x01;
        let mut slot = vec![0_u8; bytes.len()];
        let error = stage_into(&unit, &bytes, &mut slot).expect_err("refused");
        let mismatch = error
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<StagedLeafMismatch>())
            .expect("a typed mismatch");
        assert_eq!(
            mismatch,
            &StagedLeafMismatch {
                tensor: tensor.to_owned(),
                leaf,
            }
        );
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }
    // A flipped byte in a gap is no tensor's: it is zeroed, never read, and refuses nothing.
    let mut bytes = base.clone();
    bytes[3] ^= 0xFF;
    let mut slot = vec![0x77_u8; bytes.len()];
    stage_into(&unit, &bytes, &mut slot).expect("a gap is cleared");
    assert_eq!(slot, base);
    // A manifest that holds another count of leaves than the tensor's bytes cut into is refused,
    // whether the bytes would pass every leaf they have or not.
    let mut longer = a_unit(&first, &second);
    longer.tensors[1].leaves.push([0; 32]);
    let mut slot = vec![0_u8; base.len()];
    let error = stage_into(&longer, &base, &mut slot).expect_err("a leaf count");
    assert_eq!(
        error
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<StagedLeafMismatch>()),
        Some(&StagedLeafMismatch {
            tensor: "blk.9.ffn_down".to_owned(),
            leaf: 1,
        })
    );
    // Two flipped leaves: the first in the layer's order is the one named.
    let mut bytes = base.clone();
    bytes[second_at + 10] ^= 0x01;
    bytes[first_at + (2 << 20) + 1] ^= 0x01;
    let mut slot = vec![0_u8; bytes.len()];
    let error = stage_into(&unit, &bytes, &mut slot).expect_err("refused");
    assert_eq!(
        error
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<StagedLeafMismatch>()),
        Some(&StagedLeafMismatch {
            tensor: "blk.9.ffn_up".to_owned(),
            leaf: 2,
        })
    );
}

fn scratch() -> std::path::PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "tentaforge-spill-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&directory).expect("a scratch directory");
    directory
}

#[test]
fn an_aligned_buffer_starts_on_a_page_and_holds_what_it_was_asked_for() {
    for length in [0, 1, 4095, 4096, 4097, 1 << 20] {
        let mut buffer = AlignedBytes::zeroed(length).expect("a buffer");
        assert_eq!(buffer.bytes().len(), length);
        assert_eq!(buffer.bytes().as_ptr() as usize % SPILL_PAGE as usize, 0);
        assert!(buffer.bytes().iter().all(|byte| *byte == 0));
        buffer.bytes_mut().fill(7);
        assert!(buffer.bytes().iter().all(|byte| *byte == 7));
    }
}

/// **Writes at every alignment read back exactly, and leave their neighbours alone** — the
/// read-modify-write of a partial page is what keeps a write from zeroing the tensor beside it.
#[test]
fn unaligned_writes_read_back_and_keep_their_neighbours() {
    let directory = scratch();
    let mut spill = SpillFile::create(&directory, 5 * SPILL_PAGE + 100).expect("a spill");
    assert_eq!(spill.length(), 6 * SPILL_PAGE);
    // Nothing was named in the directory: the file has no name (Linux and macOS; Windows keeps a name).
    #[cfg(unix)]
    assert_eq!(std::fs::read_dir(&directory).expect("listed").count(), 0);
    let mut expected = vec![0_u8; spill.length() as usize];
    for (position, length, value) in [
        (0_u64, 300_usize, 1_u8),
        (300, 5000, 2),
        (5300, 256, 3),
        (8192, 4096, 4),
        (12_000, 10, 5),
        (4090, 12, 6),
    ] {
        let bytes = vec![value; length];
        spill.write_at(position, &bytes).expect("written");
        expected[position as usize..position as usize + length].copy_from_slice(&bytes);
    }
    let mut read = AlignedBytes::zeroed(spill.length() as usize).expect("a buffer");
    spill.read_at(0, read.bytes_mut(), 3).expect("read");
    assert_eq!(read.bytes(), &expected[..]);
    // A write past the file, or an unbuffered read off a page, is refused by name.
    assert!(spill.write_at(spill.length() - 1, &[0, 0]).is_err());
    if spill.direct() {
        let mut short = AlignedBytes::zeroed(100).expect("a buffer");
        assert!(spill.read_at(0, short.bytes_mut(), 1).is_err());
    }
    drop(spill);
    std::fs::remove_dir_all(&directory).expect("cleaned");
}

#[test]
fn a_directory_that_is_not_one_is_refused_with_its_path() {
    let missing = std::env::temp_dir().join("tentaforge-no-such-spill-directory");
    let error = SpillFile::create(&missing, SPILL_PAGE).expect_err("refused");
    assert!(
        error
            .to_string()
            .contains("tentaforge-no-such-spill-directory"),
        "{error}"
    );
}
