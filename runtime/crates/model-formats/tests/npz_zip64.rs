// =============================================================================
// File: npz_zip64.rs
// Description: The local ZIP64 field Python 3.9's zipfile writes under force_zip64 (as mx.savez and np.savez do), hostile ZIP64 framing refused by name, and the archive-level uncompressed limit held at the directory.
// Example: cargo test -p tenta-model-formats --test npz_zip64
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

/// A ZIP64 extra field (tag 1) holding `values`.
fn zip64(values: &[u64]) -> Vec<u8> {
    let mut field = 1_u16.to_le_bytes().to_vec();
    field.extend_from_slice(&(8 * values.len() as u16).to_le_bytes());
    for value in values {
        field.extend_from_slice(&value.to_le_bytes());
    }
    field
}

/// One member, every field of both headers spelled out so a test can make them disagree.
#[derive(Clone)]
struct Member {
    name: &'static [u8],
    data: Vec<u8>,
    method: u16,
    flags: u16,
    crc: u32,
    /// The 32-bit `(compressed, uncompressed)` fields of the local header.
    local_sizes: (u32, u32),
    local_extra: Vec<u8>,
    /// The 32-bit `(compressed, uncompressed)` fields of the central record.
    central_sizes: (u32, u32),
    central_extra: Vec<u8>,
    /// The central record's 32-bit local-header offset, when not the real one.
    central_offset: Option<u32>,
    /// Bytes after the data (a data descriptor).
    trailer: Vec<u8>,
}

/// A stored member whose headers agree, with no extra field.
fn stored(name: &'static [u8], data: &[u8]) -> Member {
    let n = data.len() as u32;
    Member {
        name,
        data: data.to_vec(),
        method: 0,
        flags: 0,
        crc: crc(data),
        local_sizes: (n, n),
        local_extra: Vec::new(),
        central_sizes: (n, n),
        central_extra: Vec::new(),
        central_offset: None,
        trailer: Vec::new(),
    }
}

/// A deflated member of `compressed` bytes declaring `uncompressed` in both headers. The CRC is
/// never checked by `read_directory`, which these members are read with.
fn deflated(name: &'static [u8], compressed: &[u8], uncompressed: u32) -> Member {
    let n = compressed.len() as u32;
    Member {
        method: 8,
        local_sizes: (n, uncompressed),
        central_sizes: (n, uncompressed),
        ..stored(name, compressed)
    }
}

fn zip(members: &[Member]) -> Vec<u8> {
    let (mut out, mut central) = (Vec::new(), Vec::new());
    for member in members {
        let at = out.len() as u32;
        out.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        for field in [20, member.flags, member.method, 0, 0] {
            out.extend_from_slice(&field.to_le_bytes());
        }
        for field in [member.crc, member.local_sizes.0, member.local_sizes.1] {
            out.extend_from_slice(&field.to_le_bytes());
        }
        out.extend_from_slice(&(member.name.len() as u16).to_le_bytes());
        out.extend_from_slice(&(member.local_extra.len() as u16).to_le_bytes());
        out.extend_from_slice(member.name);
        out.extend_from_slice(&member.local_extra);
        out.extend_from_slice(&member.data);
        out.extend_from_slice(&member.trailer);
        central.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        for field in [45, 20, member.flags, member.method, 0, 0] {
            central.extend_from_slice(&field.to_le_bytes());
        }
        for field in [member.crc, member.central_sizes.0, member.central_sizes.1] {
            central.extend_from_slice(&field.to_le_bytes());
        }
        for field in [
            member.name.len() as u16,
            member.central_extra.len() as u16,
            0,
            0,
            0,
        ] {
            central.extend_from_slice(&field.to_le_bytes());
        }
        central.extend_from_slice(&0_u32.to_le_bytes());
        central.extend_from_slice(&member.central_offset.unwrap_or(at).to_le_bytes());
        central.extend_from_slice(member.name);
        central.extend_from_slice(&member.central_extra);
    }
    let (offset, size) = (out.len() as u32, central.len() as u32);
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    for field in [0, 0, members.len() as u16, members.len() as u16] {
        out.extend_from_slice(&field.to_le_bytes());
    }
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out
}

const PAYLOAD: &[u8] = b"an MLX member's bytes";

/// **Python 3.9's `force_zip64` local header is read** (TF-P02-079 MLX review, M-1): the real
/// 32-bit sizes and a 16-byte ZIP64 field repeating them, uncompressed first, for a stored member
/// and for a deflated one; the member's bytes are the bytes stored. (The members are not `.npy`, so
/// only the framing is read here; the MLX-written fixtures read NPY members through it.)
///
/// Mutation caught: refusing every redundant field again, or reading the repetition's two sizes
/// in the other order (a deflated member's two sizes differ).
#[test]
fn a_local_zip64_field_repeating_the_sizes_is_read() {
    let n = PAYLOAD.len() as u64;
    let mut plain = stored(b"a.bin", PAYLOAD);
    plain.local_extra = zip64(&[n, n]);
    let compressed = [1, 4, 0, 251, 255, 1, 2, 3, 4];
    let mut packed = stored(b"b.bin", &compressed);
    packed.method = 8;
    packed.crc = crc(&[1, 2, 3, 4]);
    packed.local_sizes = (9, 4);
    packed.central_sizes = (9, 4);
    packed.local_extra = zip64(&[4, 9]);
    let archive = zip(&[plain, packed]);
    let document =
        read_npz(&archive, &mut budget(), NpyLimits::default(), None).expect("Python 3.9 framing");
    let members = document.members();
    assert_eq!(members[0].source_bytes(), PAYLOAD);
    assert_eq!(members[1].source_bytes(), &[1, 2, 3, 4]);
}

/// **Hostile ZIP64 framing is refused by name**: a repetition that disagrees with the 32-bit
/// sizes it repeats (either size), local sizes and their repetition that disagree with the central
/// directory, a ZIP64 value that disagrees with the central directory, a duplicated ZIP64 field
/// (local or central), the ZIP64 marker with no field (local or central), a central offset that
/// overflows or lies past the file, a repetition beside a data descriptor, and a repetition of one
/// size only.
///
/// Mutation caught: admitting a repetition without comparing it, or comparing only one of its
/// two sizes; dropping the descriptor or the length condition.
#[test]
fn hostile_zip64_framing_is_refused_by_name() {
    let n = PAYLOAD.len() as u64;
    let base = stored(b"a.npy", PAYLOAD);
    let marker = u32::MAX;
    let cases: Vec<(&str, Member, Error)> = vec![
        (
            "repetition's uncompressed size differs from the local field",
            Member {
                local_extra: zip64(&[n + 1, n]),
                ..base.clone()
            },
            Error::Substitution,
        ),
        (
            "repetition's compressed size differs from the local field",
            Member {
                local_extra: zip64(&[n, n + 1]),
                ..base.clone()
            },
            Error::Substitution,
        ),
        (
            "local sizes and their repetition differ from the central directory",
            Member {
                local_sizes: (n as u32 - 1, n as u32 - 1),
                local_extra: zip64(&[n - 1, n - 1]),
                ..base.clone()
            },
            Error::Substitution,
        ),
        (
            "a ZIP64 local value differs from the central directory",
            Member {
                local_sizes: (marker, marker),
                local_extra: zip64(&[n + 1, n + 1]),
                ..base.clone()
            },
            Error::Substitution,
        ),
        (
            "two local ZIP64 fields",
            Member {
                local_extra: [zip64(&[n, n]), zip64(&[n, n])].concat(),
                ..base.clone()
            },
            Error::Substitution,
        ),
        (
            "two central ZIP64 fields",
            Member {
                central_sizes: (marker, n as u32),
                central_extra: [zip64(&[n]), zip64(&[n])].concat(),
                ..base.clone()
            },
            Error::Substitution,
        ),
        (
            "the local ZIP64 marker with no field",
            Member {
                local_sizes: (marker, n as u32),
                ..base.clone()
            },
            Error::Directory,
        ),
        (
            "the central ZIP64 marker with no field",
            Member {
                central_sizes: (marker, n as u32),
                ..base.clone()
            },
            Error::Directory,
        ),
        (
            "a central local-header offset that overflows",
            Member {
                central_offset: Some(marker),
                central_extra: zip64(&[u64::MAX - 1]),
                ..base.clone()
            },
            Error::Overflow,
        ),
        (
            "a central local-header offset past the file",
            Member {
                central_offset: Some(marker),
                central_extra: zip64(&[1 << 40]),
                ..base.clone()
            },
            Error::Truncated,
        ),
        (
            "a repetition beside a data descriptor",
            Member {
                flags: 8,
                local_extra: zip64(&[n, n]),
                trailer: [crc(PAYLOAD), n as u32, n as u32]
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
                ..base.clone()
            },
            Error::Unsupported("redundant local ZIP64 fields"),
        ),
        (
            "a repetition of one size",
            Member {
                local_extra: zip64(&[n]),
                ..base.clone()
            },
            Error::Unsupported("redundant local ZIP64 fields"),
        ),
        (
            "one ZIP64 marker beside a 16-byte field",
            Member {
                local_sizes: (n as u32, marker),
                local_extra: zip64(&[n, n]),
                ..base.clone()
            },
            Error::Unsupported("redundant local ZIP64 fields"),
        ),
        (
            "a 24-byte field: the two sizes and an offset",
            Member {
                local_extra: zip64(&[n, n, 0]),
                ..base.clone()
            },
            Error::Unsupported("redundant local ZIP64 fields"),
        ),
    ];
    for (case, member, expected) in cases {
        assert_eq!(
            read_directory(&zip(&[member]), &mut budget()).err(),
            Some(expected),
            "{case}"
        );
    }
}

/// A non-seekable archive carrying redundant ZIP64 sizes is refused by name.
#[test]
fn an_archive_written_to_a_stream_is_refused_by_name() {
    let n = PAYLOAD.len() as u64;
    let streamed = Member {
        flags: 8,
        local_sizes: (0, 0),
        local_extra: zip64(&[0, 0]),
        trailer: [
            &0x0807_4b50_u32.to_le_bytes()[..],
            &crc(PAYLOAD).to_le_bytes(),
            &n.to_le_bytes(),
            &n.to_le_bytes(),
        ]
        .concat(),
        ..stored(b"a.npy", PAYLOAD)
    };
    let mut archive = zip(&[streamed]);
    // the local CRC, which a stream writes only in the descriptor
    archive[14..18].fill(0);
    assert_eq!(
        read_directory(&archive, &mut budget()).err(),
        Some(Error::Unsupported("redundant local ZIP64 fields"))
    );
}

/// **The default archive limit is one GiB uncompressed, held at the directory** (TF-P02-079 MLX
/// review, mutations M7a and M7b): a member declaring exactly `2^30` bytes passes `read_directory`
/// under the default limits and one declaring `2^30 + 1` is refused there, before any member is
/// inflated; two members of `2^29 + 1` each, under the limit alone, are refused together.
///
/// Mutation caught: a larger default limit (M7a: the `2^30 + 1` member passes), and removing the
/// directory's total (M7b: `read_directory` admits every case; only inflating would refuse).
#[test]
fn the_default_uncompressed_limit_is_held_at_the_directory() {
    let empty_stream = [3, 0];
    assert!(
        read_directory(
            &zip(&[deflated(b"a.npy", &empty_stream, 1 << 30)]),
            &mut budget()
        )
        .is_ok()
    );
    for members in [
        vec![deflated(b"a.npy", &empty_stream, (1 << 30) + 1)],
        vec![
            deflated(b"a.npy", &empty_stream, (1 << 29) + 1),
            deflated(b"b.npy", &empty_stream, (1 << 29) + 1),
        ],
    ] {
        assert_eq!(
            read_directory(&zip(&members), &mut budget()).err(),
            Some(Error::Limit("uncompressed bytes"))
        );
    }
    assert!(
        read_directory(
            &zip(&[deflated(b"a.npy", &empty_stream, (1 << 29) + 1)]),
            &mut budget()
        )
        .is_ok()
    );
}
