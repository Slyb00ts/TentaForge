// =============================================================================
// File: whole.rs
// Description: Exercise complete GGUF reads and a second pass over retained files.
// Example: nemochonk-directory whole target first.gguf second.gguf
// =============================================================================

use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
};
use tenta_model_formats::{
    GgufByteOrder, GgufDocument, GgufLimits, GgufMetadata, GgufReadConstruction, GgufReadInput,
    GgufReadOutcome, validate_nemochonk_directory,
};

fn hex(bytes: [u8; 32]) -> String {
    bytes.map(|b| format!("{b:02x}")).concat()
}

// This is the experimental transcript only. No snapshot or worker binding is issued.
fn identity(members: &[(u64, [u8; 32])]) -> Result<(u64, [u8; 32]), String> {
    if !matches!(members.len(), 1 | 2) {
        return Err("unexpected number of members".into());
    }
    let mut sha = Sha256::new();
    sha.update(b"tentaforge-gguf-set/1");
    sha.update((members.len() as u32).to_be_bytes());
    let mut total = 0u64;
    for (i, (len, digest)) in members.iter().enumerate() {
        if *len == 0 || *digest == [0; 32] {
            return Err("empty set descriptor".into());
        }
        total = total.checked_add(*len).ok_or("set length overflow")?;
        sha.update((i as u32).to_be_bytes());
        sha.update(len.to_be_bytes());
        sha.update(digest);
    }
    Ok((
        total,
        if members.len() == 1 {
            members[0].1
        } else {
            sha.finalize().into()
        },
    ))
}

fn range(base: u64, len: u64, data: u64, relative: u64, size: u64) -> Result<(u64, u64), String> {
    let local = data.checked_add(relative).ok_or("local offset overflow")?;
    if data == 0 || size == 0 || local.checked_add(size).is_none_or(|end| end > len) {
        return Err("tensor outside member".into());
    }
    let global = base.checked_add(local).ok_or("global offset overflow")?;
    global.checked_add(size).ok_or("global end overflow")?;
    Ok((local, global))
}

fn verify(
    input: &mut impl Read,
    bytes: u64,
    expected: [u8; 32],
    buffer: &mut [u8],
) -> Result<(), String> {
    let mut digest = Sha256::new();
    let mut left = bytes;
    while left > 0 {
        let n = left.min(buffer.len() as u64) as usize;
        if n == 0 {
            return Err("empty transfer buffer".into());
        }
        input
            .read_exact(&mut buffer[..n])
            .map_err(|e| e.to_string())?;
        digest.update(&buffer[..n]);
        left -= n as u64;
    }
    let actual: [u8; 32] = digest.finalize().into();
    if actual != expected {
        return Err("tensor changed after first read".into());
    }
    Ok(())
}

pub(super) fn check(args: &[String]) -> Result<(), String> {
    let Some((role, paths)) = args.split_first() else {
        return Err("missing role".into());
    };
    if !matches!(
        (role.as_str(), paths.len()),
        ("target", 1 | 2) | ("vision" | "mtp", 1)
    ) {
        return Err("expected whole ROLE FILE [SECOND_SHARD]".into());
    }
    let mut files = Vec::new();
    let mut owners = Vec::new();
    for path in paths {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len();
        let reader = file.try_clone().map_err(|e| e.to_string())?;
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
        if owner.document().byte_order() != GgufByteOrder::Little {
            return Err("expected little-endian GGUF".into());
        }
        owners.push(owner);
        files.push(file);
    }
    let members = owners
        .iter()
        .map(|o| o.document() as &dyn GgufMetadata)
        .collect::<Vec<_>>();
    validate_nemochonk_directory(role, &members)?;
    let descriptors = owners
        .iter()
        .map(|o| (o.document().file_len(), o.document().sha256()))
        .collect::<Vec<_>>();
    let (length, digest) = identity(&descriptors)?;
    let mut directory = BTreeMap::new();
    let mut base = 0u64;
    let mut buffer = vec![0; 1 << 20];
    for (i, (owner, file)) in owners.iter().zip(&mut files).enumerate() {
        let doc = owner.document();
        if file.metadata().map_err(|e| e.to_string())?.len() != doc.file_len() {
            return Err("member length changed".into());
        }
        for (index, t) in doc.tensors().iter().enumerate() {
            let (local, global) = range(
                base,
                doc.file_len(),
                doc.data_offset(),
                t.relative_offset,
                t.byte_len,
            )?;
            let hash = doc.tensor_sha256(index).ok_or("missing tensor digest")?;
            file.seek(SeekFrom::Start(local))
                .map_err(|e| e.to_string())?;
            verify(file, t.byte_len, hash, &mut buffer)?;
            let record = format!(
                "{i}\t{local}\t{global}\t{}\t{}\t{}",
                t.byte_len,
                t.quantization.ggml_type(),
                hex(hash)
            );
            if directory.insert(&t.name, record).is_some() {
                return Err("duplicate tensor".into());
            }
        }
        base = base.checked_add(doc.file_len()).ok_or("set overflow")?;
    }
    for (file, (len, _)) in files.iter().zip(&descriptors) {
        if file.metadata().map_err(|e| e.to_string())?.len() != *len {
            return Err("member length changed".into());
        }
    }
    for (i, (len, hash)) in descriptors.into_iter().enumerate() {
        println!("member\t{i}\t{len}\t{}", hex(hash));
    }
    println!("source\t{role}\t{length}\t{}", hex(digest));
    for (name, row) in directory {
        println!("tensor\t{name}\t{row}");
    }
    Ok(())
}

#[test]
fn exact_member_boundary_and_overflow() {
    assert_eq!(range(80, 32, 12, 16, 4).unwrap(), (28, 108));
    for r in [
        range(80, 32, 12, 16, 5),
        range(0, 32, 0, 1, 1),
        range(0, u64::MAX, 4, u64::MAX, 1),
        range(u64::MAX - 4, 10, 4, 0, 1),
    ] {
        assert!(r.is_err());
    }
}
#[test]
fn second_read_can_neither_change_nor_end_early() {
    let mut buf = [0; 2];
    let hash = Sha256::digest(b"abc").into();
    verify(&mut &b"abc"[..], 3, hash, &mut buf).unwrap();
    assert!(verify(&mut &b"abd"[..], 3, hash, &mut buf).is_err());
    assert!(verify(&mut &b"ab"[..], 3, hash, &mut buf).is_err());
}
#[test]
fn ordered_identity_binds_both_handles() {
    let a = (17, [1; 32]);
    let b = (23, [2; 32]);
    assert_eq!(identity(&[a]).unwrap(), a);
    let pair = identity(&[a, b]).unwrap();
    assert_ne!(pair, identity(&[b, a]).unwrap());
    assert_ne!(pair, identity(&[a, (23, [3; 32])]).unwrap());
    assert_ne!(pair, identity(&[a, (24, [2; 32])]).unwrap());
    assert!(identity(&[a, (u64::MAX, [3; 32])]).is_err());
}
