// =============================================================================
// File: npz.rs
// Description: Original hostile ZIP/NPY source boundaries and literal independent archive fixtures.
// Example: cargo test -p tenta-model-formats --test npz
// =============================================================================

use tenta_model_formats::npy::NpyLimits;
use tenta_model_formats::npz::{Error, NpzBudget, NpzLimits, read_directory, read_npz};

fn budget() -> NpzBudget {
    NpzBudget::new(NpzLimits::default()).expect("policy")
}

fn crc(bytes: &[u8]) -> u32 {
    let mut n = !0_u32;
    for &b in bytes {
        n ^= u32::from(b);
        for _ in 0..8 {
            n = if n & 1 == 1 {
                (n >> 1) ^ 0xedb8_8320
            } else {
                n >> 1
            };
        }
    }
    !n
}
fn le16(out: &mut Vec<u8>, n: u16) {
    out.extend_from_slice(&n.to_le_bytes());
}
fn le32(out: &mut Vec<u8>, n: u32) {
    out.extend_from_slice(&n.to_le_bytes());
}
fn le64(out: &mut Vec<u8>, n: u64) {
    out.extend_from_slice(&n.to_le_bytes());
}
fn archive(items: &[(&[u8], &[u8])]) -> Vec<u8> {
    let mut result = Vec::new();
    let mut central = Vec::new();
    for (name, bytes) in items {
        let start = result.len() as u32;
        let crc = crc(bytes);
        let n = bytes.len() as u32;
        le32(&mut result, 0x0403_4b50);
        for x in [20, 0, 0, 0, 0] {
            le16(&mut result, x);
        }
        for x in [crc, n, n] {
            le32(&mut result, x);
        }
        le16(&mut result, name.len() as u16);
        le16(&mut result, 0);
        result.extend_from_slice(name);
        result.extend_from_slice(bytes);
        le32(&mut central, 0x0201_4b50);
        for x in [20, 20, 0, 0, 0, 0] {
            le16(&mut central, x);
        }
        for x in [crc, n, n] {
            le32(&mut central, x);
        }
        for x in [name.len() as u16, 0, 0, 0, 0] {
            le16(&mut central, x);
        }
        le32(&mut central, 0);
        le32(&mut central, start);
        central.extend_from_slice(name);
    }
    let offset = result.len() as u32;
    let size = central.len() as u32;
    result.extend_from_slice(&central);
    le32(&mut result, 0x0605_4b50);
    for x in [0, 0, items.len() as u16, items.len() as u16] {
        le16(&mut result, x);
    }
    le32(&mut result, size);
    le32(&mut result, offset);
    le16(&mut result, 0);
    result
}
fn put16(source: &mut [u8], at: usize, n: u16) {
    source
        .get_mut(at..at + 2)
        .expect("literal two-byte field")
        .copy_from_slice(&n.to_le_bytes());
}
fn put32(source: &mut [u8], at: usize, n: u32) {
    source
        .get_mut(at..at + 4)
        .expect("literal four-byte field")
        .copy_from_slice(&n.to_le_bytes());
}
fn central(source: &[u8]) -> usize {
    u32::from_le_bytes(
        source
            .get(source.len() - 6..source.len() - 2)
            .expect("literal directory field")
            .try_into()
            .expect("offset"),
    ) as usize
}

#[test]
fn exact_zip64_directory_and_cp437_non_npy_members_preserve_source() {
    let mut source = archive(&[(b"\x82.bin", b"opaque")]);
    let end = source.len() - 22;
    let directory = central(&source);
    let size = end - directory;
    let tail = source.split_off(end);
    le32(&mut source, 0x0606_4b50);
    le64(&mut source, 44);
    for n in [45, 45] {
        le16(&mut source, n);
    }
    for n in [0, 0] {
        le32(&mut source, n);
    }
    for n in [1, 1, size as u64, directory as u64] {
        le64(&mut source, n);
    }
    le32(&mut source, 0x0706_4b50);
    le32(&mut source, 0);
    le64(&mut source, end as u64);
    le32(&mut source, 1);
    source.extend_from_slice(&tail);
    let newend = source.len() - 22;
    for at in [8, 10] {
        put16(&mut source, newend + at, u16::MAX);
    }
    for at in [12, 16] {
        put32(&mut source, newend + at, u32::MAX);
    }
    let members =
        read_npz(&source, &mut budget(), NpyLimits::default(), None).expect("ZIP64 directory");
    assert_eq!(
        members
            .members()
            .first()
            .expect("actual first member")
            .entry()
            .name(),
        "é.bin"
    );
    assert_eq!(
        members
            .members()
            .first()
            .expect("actual first member")
            .source_bytes(),
        b"opaque"
    );
    assert!(
        members
            .members()
            .first()
            .expect("actual first member")
            .array()
            .is_none()
    );
    let empty = archive(&[]);
    assert!(
        read_directory(&empty, &mut budget())
            .expect("empty")
            .entries()
            .is_empty()
    );
}

#[test]
fn duplicate_substitution_path_crc_overlap_and_feature_controls_refuse() {
    for names in [
        (b"a".as_slice(), b"a".as_slice()),
        (b"a.npy".as_slice(), b"a".as_slice()),
    ] {
        assert_eq!(
            read_directory(&archive(&[(names.0, b"1"), (names.1, b"2")]), &mut budget())
                .unwrap_err(),
            Error::DuplicateKey
        );
    }
    for path in ["../a", "/a", "C:/a", "a\\b", "a/../b", "a//b"] {
        assert_eq!(
            read_directory(&archive(&[(path.as_bytes(), b"1")]), &mut budget()).unwrap_err(),
            Error::Name,
            "path={path}"
        );
    }
    let good = archive(&[(b"a", b"1")]);
    let at = central(&good);
    let mut substituted = good.clone();
    *substituted
        .get_mut(at + 46)
        .expect("actual substituted filename byte") = b'b';
    assert_eq!(
        read_directory(&substituted, &mut budget()).unwrap_err(),
        Error::Substitution
    );
    let mut corrupted = good.clone();
    *corrupted.get_mut(31).expect("actual hostile fixture byte") ^= 1;
    assert_eq!(
        read_npz(&corrupted, &mut budget(), NpyLimits::default(), None).unwrap_err(),
        Error::Crc
    );
    for (offset, value, expected) in [
        (8, 1, Error::Unsupported("encryption")),
        (10, 99, Error::Unsupported("compression method")),
        (34, 1, Error::Unsupported("multidisk")),
    ] {
        let mut image = good.clone();
        put16(&mut image, at + offset, value);
        assert_eq!(read_directory(&image, &mut budget()).unwrap_err(), expected);
    }
    let mut image = good.clone();
    let end = image.len() - 22;
    put16(&mut image, end + 4, 1);
    assert_eq!(
        read_directory(&image, &mut budget()).unwrap_err(),
        Error::Unsupported("multidisk")
    );
    for cut in 0..good.len() {
        assert!(
            read_directory(
                good.get(..cut).expect("actual truncation boundary"),
                &mut budget()
            )
            .is_err(),
            "cut={cut}"
        );
    }
    let mut overlap = archive(&[(b"a", b"1"), (b"b", b"2")]);
    let at = central(&overlap);
    let first_crc = crc(overlap.get(31..at).expect("actual overlap fixture extent"));
    for offset in [14, at + 16] {
        put32(&mut overlap, offset, first_crc);
    }
    for offset in [18, 22, at + 20, at + 24] {
        put32(&mut overlap, offset, (at - 31) as u32);
    }
    assert_eq!(
        read_directory(&overlap, &mut budget()).unwrap_err(),
        Error::Overlap
    );
}

#[test]
fn declared_archive_aggregate_and_inner_npy_budgets_fail_before_retention() {
    let source = archive(&[(b"a", b"12"), (b"b", b"34")]);
    for limits in [
        NpzLimits {
            entries: 1,
            ..NpzLimits::default()
        },
        NpzLimits {
            uncompressed_bytes: 3,
            ..NpzLimits::default()
        },
        NpzLimits {
            compressed_bytes: 3,
            ..NpzLimits::default()
        },
        NpzLimits {
            metadata_bytes: 32,
            name_bytes: 16,
            ..NpzLimits::default()
        },
    ] {
        assert!(read_directory(&source, &mut NpzBudget::new(limits).expect("policy")).is_err());
    }
    let source = include_bytes!("fixtures/npz-source/npz-numpy-stored.npz");
    let members = read_npz(source, &mut budget(), NpyLimits::default(), None).expect("positive");
    let first = *members
        .members()
        .first()
        .expect("actual first member")
        .array()
        .expect("array")
        .usage();
    for limits in [
        NpyLimits {
            header_bytes: first.header_bytes,
            ..NpyLimits::default()
        },
        NpyLimits {
            values: first.values,
            ..NpyLimits::default()
        },
        NpyLimits {
            token_bytes: first.token_bytes,
            string_bytes: first.token_bytes,
            ..NpyLimits::default()
        },
        NpyLimits {
            shape_elements: first.shape_elements,
            ..NpyLimits::default()
        },
    ] {
        assert!(matches!(
            read_npz(source, &mut budget(), limits, None),
            Err(Error::Npy(_))
        ));
    }
}

#[test]
fn signed_unsigned_descriptor_and_zip64_field_widths_are_exact() {
    for signed in [false, true] {
        let mut source = archive(&[(b"a", b"123")]);
        let directory = central(&source);
        let mut descriptor = Vec::new();
        if signed {
            le32(&mut descriptor, 0x0807_4b50);
        }
        le32(&mut descriptor, crc(b"123"));
        le32(&mut descriptor, 3);
        le32(&mut descriptor, 3);
        source.splice(directory..directory, descriptor.iter().copied());
        let newdir = directory + descriptor.len();
        let end = source.len() - 22;
        put32(&mut source, end + 16, newdir as u32);
        put16(&mut source, 6, 8);
        put16(&mut source, newdir + 8, 8);
        for at in [14, 18, 22] {
            put32(&mut source, at, 0);
        }
        let members = read_npz(&source, &mut budget(), NpyLimits::default(), None)
            .expect("32-bit descriptor");
        assert_eq!(
            members
                .members()
                .first()
                .expect("actual first member")
                .source_bytes(),
            b"123"
        );
        let mut wrong = source.clone();
        let crc_at = directory + if signed { 4 } else { 0 };
        *wrong.get_mut(crc_at).expect("actual hostile fixture byte") ^= 1;
        assert_eq!(
            read_directory(&wrong, &mut budget()).unwrap_err(),
            Error::Substitution
        );
    }
    let mut source = archive(&[(b"a", b"123")]);
    let mut local_extra = Vec::new();
    le16(&mut local_extra, 1);
    le16(&mut local_extra, 16);
    le64(&mut local_extra, 3);
    le64(&mut local_extra, 3);
    source.splice(31..31, local_extra.iter().copied());
    put16(&mut source, 4, 45);
    put16(&mut source, 28, 20);
    for at in [18, 22] {
        put32(&mut source, at, u32::MAX);
    }
    let directory = 34 + local_extra.len();
    let mut central_extra = Vec::new();
    le16(&mut central_extra, 1);
    le16(&mut central_extra, 24);
    le64(&mut central_extra, 3);
    le64(&mut central_extra, 3);
    le64(&mut central_extra, 0);
    source.splice(
        directory + 47..directory + 47,
        central_extra.iter().copied(),
    );
    put16(&mut source, directory + 4, 45);
    put16(&mut source, directory + 6, 45);
    put16(&mut source, directory + 30, 28);
    for at in [20, 24, 42] {
        put32(&mut source, directory + at, u32::MAX);
    }
    let end = source.len() - 22;
    put32(&mut source, end + 12, 75);
    put32(&mut source, end + 16, directory as u32);
    let members = read_npz(&source, &mut budget(), NpyLimits::default(), None)
        .expect("conditional central/local ZIP64 fields");
    assert_eq!(
        members
            .members()
            .first()
            .expect("actual first member")
            .source_bytes(),
        b"123"
    );
    let mut wrong = source.clone();
    *wrong
        .get_mut(directory + 47 + 4)
        .expect("actual hostile fixture byte") = 4;
    *wrong
        .get_mut(directory + 47 + 4 + 8)
        .expect("actual hostile fixture byte") = 4;
    assert_eq!(
        read_directory(&wrong, &mut budget()).unwrap_err(),
        Error::Substitution
    );
}
