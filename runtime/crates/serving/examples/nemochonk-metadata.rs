// =============================================================================
// File: nemochonk-metadata.rs
// Description: Verify real Nano target GGUF metadata and tensor leaf receipts.
// Example: cargo run --release -p tenta-serving --example nemochonk-metadata -- first.gguf second.gguf
// =============================================================================

use sha2::{Digest, Sha256};
use std::fs::File;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_model_formats::{
    GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
    NanoTargetSource,
};
use tenta_request_runtime::intake::PinnedVersions;

fn main() -> Result<(), String> {
    let paths = std::env::args().skip(1).collect::<Vec<_>>();
    if !(1..=2).contains(&paths.len()) {
        return Err("expected one target or two ordered members".into());
    }
    let mut owners = Vec::new();
    for path in paths {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len();
        let reader = file;
        let mut read = GgufReadConstruction::holding(
            GgufReadInput::Reader { reader, file_len },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).map_err(|_| {
            read.refusal()
                .map_or_else(|| "interrupted".to_owned(), |e| e.to_string())
        })?;
        let GgufReadOutcome::Ready(owner) = read.into_ready() else {
            return Err("incomplete document".into());
        };
        owners.push(owner);
    }

    let mut set = NanoTargetSource::from_files("target", &mut owners)?;
    let pin = |name: &str| {
        SchemaId::new(name, 1)
            .map(|id| ContentHash::new(id, *set.identity().1.digest()))
            .map_err(|e| e.to_string())
    };
    let pins = PinnedVersions::pin(
        ContentHash::new(
            SchemaId::new("tenta-serving-model-version", 1).map_err(|e| e.to_string())?,
            *set.identity().1.digest(),
        ),
        pin("tenta-serving-tokenizer-version")?,
        pin("tenta-serving-configuration")?,
        1048576,
    );
    let target =
        tenta_serving::model::prepare_nano_target(&mut set, &pins).map_err(|e| e.to_string())?;
    let bytes = target.manifest().encode().map_err(|e| e.to_string())?;
    let mut invalid = target.manifest().clone();
    let bank = invalid
        .tensors
        .iter_mut()
        .find(|t| t.name.ends_with("_exps.weight"))
        .unwrap();
    bank.dimensions[2] = 511;
    assert!(tenta_tensor_parallel::nemochonk::NanoRankLayout::new(&invalid, &[u64::MAX]).is_err());
    assert!(target.rank_upload(&[]).is_err());
    let source = set
        .tensors()
        .map(|s| (s.tensor().name.as_str(), s.tensor()))
        .collect::<std::collections::BTreeMap<_, _>>();
    let mut formats = std::collections::BTreeSet::new();
    for t in &target.manifest().tensors {
        let raw = source[t.name.as_str()];
        let g = t.nano_row_geometry().map_err(|e| e.to_string())?;
        assert_eq!(g.ggml_type, raw.quantization.ggml_type());
        assert_eq!(g.columns, raw.dimensions[0]);
        assert_eq!(g.rows, raw.dimensions[1..].iter().product::<u64>());
        assert_eq!(g.rows * g.stride, raw.byte_len);
        formats.insert(g.ggml_type);
    }
    let mut checked = 0;
    for ranks in 1..=6 {
        let (sizes, _) = placements(target.manifest(), ranks);
        let plan = target.rank_upload(&sizes).map_err(|e| e.to_string())?;
        assert_eq!(plan.layout().arena_bytes(), sizes);
        let mut cursors = vec![0u64; ranks];
        for t in &target.manifest().tensors {
            let raw = source[t.name.as_str()];
            let units = if raw.dimensions.get(2) == Some(&512) {
                512
            } else {
                1
            };
            let rows = raw.dimensions[1..].iter().product::<u64>() / units;
            let bytes = raw.byte_len / units;
            for unit in 0..units {
                // Invert the floor cuts independently for each expert.
                let rank = if units == 1 {
                    0
                } else {
                    ((unit + 1) * ranks as u64 - 1) / units
                } as usize;
                if unit == 0 || unit == units * rank as u64 / ranks as u64 {
                    cursors[rank] = cursors[rank].next_multiple_of(256);
                }
                let bound = plan
                    .layout()
                    .locate_rows(t.span, t.offset, unit * rows, rows)
                    .unwrap();
                assert_eq!(bound, (rank, cursors[rank], bytes));
                cursors[rank] += bytes;
                checked += 1;
            }
            if ranks > 1 && units > 1 {
                assert!(
                    plan.layout()
                        .locate_rows(t.span, t.offset, 0, rows * units)
                        .is_err()
                );
            }
        }
        cursors[0] = cursors[0].next_multiple_of(256) + target.manifest().sections[0].length;
        assert_eq!(cursors, sizes);
        for rank in 0..ranks {
            let mut short = sizes.clone();
            short[rank] -= 1;
            assert!(target.rank_upload(&short).is_err());
        }
    }
    eprintln!("checked row bindings={checked} formats={formats:?}");
    let (limits, mut expected) = placements(target.manifest(), 3);
    let plan = target.rank_upload(&limits).map_err(|e| e.to_string())?;
    let mut scratch = vec![0; tenta_execution_artifact::TREE_CHUNK_BYTES as usize];
    let mut calls = 0;
    assert!(
        plan.upload(
            &mut set,
            &mut scratch,
            || true,
            |_, _, _| {
                calls += 1;
                Ok(())
            }
        )
        .is_err()
    );
    assert_eq!(calls, 0);
    let written = std::cell::Cell::new(false);
    assert!(
        plan.upload(
            &mut set,
            &mut scratch,
            || written.get(),
            |_, _, _| {
                assert!(!written.replace(true));
                Ok(())
            }
        )
        .is_err()
    );
    assert!(written.get());
    let mut failed = false;
    assert!(
        plan.upload(
            &mut set,
            &mut scratch,
            || false,
            |rank, off, _| {
                assert!(!failed);
                if expected[&(rank, off)].in_leaf != 0 {
                    failed = true;
                    return Err("injected fragment failure".into());
                }
                Ok(())
            }
        )
        .is_err()
    );
    assert!(failed);
    let mut rejected = false;
    assert!(
        plan.upload(
            &mut set,
            &mut scratch,
            || false,
            |rank, off, data| {
                assert!(!rejected);
                if rank == 0 && off + data.len() as u64 == limits[0] {
                    assert_eq!(data, target.metadata());
                    rejected = true;
                    return Err("injected metadata failure".into());
                }
                Ok(())
            }
        )
        .is_err()
    );
    assert!(rejected);
    let mut leaves = 0;
    let mut transferred = 0;
    let mut partial = Vec::new();
    let mut metadata = false;
    plan.upload(
        &mut set,
        &mut scratch,
        || false,
        |rank, offset, chunk| {
            assert!(!metadata);
            leaves += 1;
            transferred += chunk.len() as u64;
            if expected.is_empty() {
                assert_eq!(rank, 0);
                assert_eq!(offset + chunk.len() as u64, limits[0]);
                assert_eq!(chunk, target.metadata());
                metadata = true;
                return Ok(());
            }
            let piece = expected
                .remove(&(rank, offset))
                .ok_or("unexpected rank interval")?;
            assert_eq!(chunk.len() as u64, piece.bytes);
            assert_eq!(partial.len() as u64, piece.in_leaf);
            if piece.in_leaf != 0 || piece.digest.is_none() {
                partial.extend_from_slice(chunk);
            }
            if let Some(digest) = piece.digest {
                let data = if partial.is_empty() { chunk } else { &partial };
                assert_eq!(tenta_execution_artifact::chunk_leaves(data), [digest]);
                partial.clear();
            }
            Ok(())
        },
    )
    .map_err(|e| e.to_string())?;
    assert!(metadata && expected.is_empty() && partial.is_empty());
    let tensors = &target.manifest().tensors;
    let payload: u64 = tensors.iter().map(|t| t.length).sum();
    assert_eq!(transferred, payload + target.metadata().len() as u64);
    let source_leaves = tensors.iter().map(|t| t.chunks.len()).sum::<usize>();
    assert!(leaves > source_leaves + 1);
    eprintln!(
        "writes={leaves} source_leaves={source_leaves} transferred={transferred} arenas={limits:?}"
    );
    let members = match set.origin() {
        tenta_execution_artifact::NemoChonkMetadata::Gguf(members) => members.len(),
        tenta_execution_artifact::NemoChonkMetadata::Release(release) => release.files().len(),
    };
    println!(
        "members={members} bytes={} tensors={} manifest_bytes={} manifest_sha256={}",
        set.identity().0,
        set.tensors().len(),
        bytes.len(),
        <[u8; 32]>::from(Sha256::digest(bytes))
            .map(|b| format!("{b:02x}"))
            .concat()
    );
    Ok(())
}

// Build an independent list of physical writes from bank dimensions and
// manifest leaves. One leaf can straddle two whole-expert shares.
struct Expected {
    bytes: u64,
    in_leaf: u64,
    digest: Option<[u8; 32]>,
}

fn placements(
    manifest: &tenta_execution_artifact::ExecutionManifest,
    ranks: usize,
) -> (Vec<u64>, std::collections::BTreeMap<(usize, u64), Expected>) {
    use tenta_execution_artifact::TREE_CHUNK_BYTES;
    let mut sizes = vec![0u64; ranks];
    let mut writes = std::collections::BTreeMap::new();
    for t in &manifest.tensors {
        let bank = t.dimensions.get(2) == Some(&512);
        for (r, size) in sizes.iter_mut().enumerate() {
            if !bank && r != 0 {
                continue;
            }
            let edge = |i: usize| {
                if bank {
                    (512 * i / ranks) as u64 * (t.length / 512)
                } else {
                    i as u64 * t.length
                }
            };
            let (start, end) = (edge(r), edge(r + 1));
            let base = size.next_multiple_of(256);
            let mut here = start;
            while here < end {
                let index = here / TREE_CHUNK_BYTES;
                let leaf_end = t.length.min((index + 1) * TREE_CHUNK_BYTES);
                let next = leaf_end.min(end);
                let expected = Expected {
                    bytes: next - here,
                    in_leaf: here % TREE_CHUNK_BYTES,
                    digest: (next == leaf_end).then(|| t.chunks[index as usize]),
                };
                assert!(
                    writes
                        .insert((r, base + (here - start)), expected)
                        .is_none()
                );
                here = next;
            }
            *size = base + (end - start);
        }
    }
    sizes[0] = sizes[0].next_multiple_of(256) + manifest.sections[0].length;
    (sizes, writes)
}
