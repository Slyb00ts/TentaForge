// =============================================================================
// File: digest_tests.rs
// Description: The codec's frozen image digests (ADR-0069 step 3): the SHA-256 of AMD's TFPXFER1 and TFSIAM01 headers and of whole images laid by the codec over representative layouts, frozen from main before the book moved, so any change to the bytes AMD writes fails here; and the clean miss of every superseded header (TFPXNV01, TFSINV01, TFPXFER1 version 1).
// Example: cargo test -p tenta-pool-runtime transfer::digest_tests
// =============================================================================

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use super::*;
use crate::device::Resolve;
use crate::place::{ArenaId, DeviceAddr, Loc};
use sha2::{Digest, Sha256};

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn card(kv_bytes: u64, state_bytes: u64, ring: u32) -> CardLayout {
    CardLayout {
        kv_bytes,
        state_bytes,
        key_block: 16_640,
        value_block: 16_640,
        layers: 16,
        ring,
    }
}

/// The layouts AMD writes: the dense engine on one card, the mixed engine on one card with a drafter
/// section, and the mixed engine on a pair.
fn layouts() -> [(&'static str, ImageLayout); 3] {
    [
        (
            "dense-one-card",
            ImageLayout {
                engine: ENGINE_DENSE,
                positions: 2_048,
                lanes: Vec::new(),
                cards: vec![CardLayout {
                    kv_bytes: 128 * 2 * 32 * 16_384,
                    state_bytes: 0,
                    key_block: 16_384,
                    value_block: 16_384,
                    layers: 32,
                    ring: 0,
                }],
            },
        ),
        (
            "mixed-one-card-drafter",
            ImageLayout {
                engine: ENGINE_MIXED,
                positions: 155_648,
                lanes: Vec::new(),
                cards: vec![card(
                    9_728 * 2 * 16 * 16_640,
                    81_395_712 + 41_943_040,
                    2_048,
                )],
            },
        ),
        (
            "mixed-pair",
            ImageLayout {
                engine: ENGINE_MIXED,
                positions: 4_096,
                lanes: Vec::new(),
                cards: vec![
                    card(256 * 16 * 16_640, 40_697_856, 0),
                    card(256 * 16 * 16_640, 40_697_856, 0),
                ],
            },
        ),
    ]
}

/// **AMD's `TFPXFER1` headers are their frozen bytes** (frozen 2026-11-22 from main `f0737083c`,
/// before the book moved into the crate): the dense engine on one card, the mixed engine with a
/// drafter section, the pair. A change to any word, its order or its width fails here.
#[test]
fn amds_prefix_headers_are_their_frozen_digests() {
    let frozen = [
        (
            "dense-one-card",
            "2934192cd5b65c6fb8447f40c0ab9fbb79ea1daaa722ad0557c843a8b338f667",
        ),
        (
            "mixed-one-card-drafter",
            "31a43908f94340d57ed76339be80dbac75bb5927ef2290f4725bd1b4cb7fb05c",
        ),
        (
            "mixed-pair",
            "f4d91de076aca1c3a79f2d52646982c7ebd0b9a2f625fd0b60dd134560711c49",
        ),
    ];
    for ((name, layout), (frozen_name, digest)) in layouts().iter().zip(frozen) {
        assert_eq!(*name, frozen_name);
        let header = layout.header();
        println!(
            "tfpxfer1 {name} bytes={} sha256={}",
            header.len(),
            hex(&header)
        );
        assert_eq!(hex(&header), digest, "{name}");
        assert_eq!(ImageLayout::parse_header(&header).as_ref(), Some(layout));
    }
}

/// Every arena a base and a block's bytes.
struct Linear(Vec<(u64, u64)>);

impl Resolve for Linear {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        let (base, bytes) = self.0[arena.0 as usize];
        vec![(
            DeviceAddr(base + u64::from(first) * bytes),
            u64::from(count) * bytes,
        )]
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        let Loc::Block {
            arena,
            block,
            offset,
        } = place
        else {
            return None;
        };
        let (base, bytes) = *self.0.get(arena.0 as usize)?;
        Some(DeviceAddr(base + u64::from(block) * bytes + offset))
    }
}

/// **A whole image the codec lays is its frozen bytes**: a two-layer mixed image of a fragmented
/// block list (runs crossing a gap), its key/value part filled from the device bytes each piece
/// names (a byte's value its device address mod 251) and its state part a fixed pattern, behind
/// the header, and a `TFSIAM01` seat image of a pair the same way. The pieces' order, the layout's
/// offsets and the header together are frozen.
#[test]
fn whole_images_are_their_frozen_digests() {
    let (key, value) = (256_usize, 512_usize);
    let device = Linear(vec![
        (0x1_0000, key as u64),
        (0x9_0000, key as u64),
        (0x5_0000, value as u64),
        (0xd_0000, value as u64),
    ]);
    let arenas = [(ArenaId(0), ArenaId(2)), (ArenaId(1), ArenaId(3))];
    let blocks = [3_u32, 4, 5, 9, 10, 40];
    let (pieces, kv) = image_pieces(&device, &arenas, &block_runs(&blocks), (key, value)).unwrap();
    let state = 1_000_usize;
    let layout = ImageLayout {
        engine: ENGINE_MIXED,
        positions: 16 * blocks.len() as u64,
        lanes: Vec::new(),
        cards: vec![CardLayout {
            kv_bytes: kv as u64,
            state_bytes: state as u64,
            key_block: key as u32,
            value_block: value as u32,
            layers: 2,
            ring: 0,
        }],
    };
    let mut image = layout.header();
    let at = image.len();
    image.resize(at + kv, 0);
    for piece in &pieces {
        let device_at = device.resolve(piece.place).unwrap().0;
        for byte in 0..piece.bytes {
            image[at + piece.image + byte] = ((device_at + byte as u64) % 251) as u8;
        }
    }
    image.extend((0..state).map(|index| (index % 7) as u8));
    assert_eq!(ImageLayout::parse(&image), Some(layout));
    println!(
        "tfpxfer1 whole bytes={} sha256={}",
        image.len(),
        hex(&image)
    );
    assert_eq!(
        hex(&image),
        "a01654df95b2bb8ce923ca9d54eec4a0c77b61fc5d1b77aefb4fc6943c445f1a"
    );
    let parts = [(kv as u64, state as u64), (kv as u64, 0)];
    let mut seat = seat_image_header(96, &parts).to_vec();
    seat.extend_from_slice(&image[at..]);
    seat.extend_from_slice(&image[at..at + kv]);
    assert_eq!(seat.len() as u64, seat_image_bytes(&parts));
    println!("tfsiam01 whole bytes={} sha256={}", seat.len(), hex(&seat));
    assert_eq!(
        hex(&seat),
        "eedbffc264bebaa315892eb8ffd57d2edb24a66b62677925bbb51ae2c8001158"
    );
}

/// **A stored image under a superseded header is a clean miss, named** (the coordinator's rule of
/// 2026-11-22): NVIDIA's `TFPXNV01` prefix header (64 bytes: magic, positions, key/value bytes,
/// state bytes, block positions, the E4M3 byte) and `TFSINV01` seat header, and a `TFPXFER1` of
/// version 1, parse as no image of this form ([`ImageLayout::parse_header`] and
/// [`seat_image_end`] answer `None`) and are each named by [`superseded_header`]; this form's own
/// headers and foreign bytes are named by nothing.
///
/// **Mutation.** Let `parse_header` skip the version word, or name this form's header superseded:
/// this fails.
#[test]
fn a_superseded_header_is_a_clean_miss_by_name() {
    // NVIDIA's prefix header as plugin/serving/transfer.rs writes it
    let mut nvidia = [0_u8; 64];
    nvidia[..8].copy_from_slice(b"TFPXNV01");
    nvidia[8..16].copy_from_slice(&2_048_u64.to_le_bytes());
    nvidia[16..24].copy_from_slice(&(1_u64 << 26).to_le_bytes());
    nvidia[24..32].copy_from_slice(&81_395_712_u64.to_le_bytes());
    nvidia[32..40].copy_from_slice(&16_u64.to_le_bytes());
    let mut image = nvidia.to_vec();
    image.resize(64 + 4096, 7);
    assert_eq!(ImageLayout::parse_header(&image), None);
    assert_eq!(ImageLayout::parse(&image), None);
    assert_eq!(superseded_header(&image), Some("TFPXNV01"));
    // NVIDIA's seat header
    let mut seat = [0_u8; 64];
    seat[..8].copy_from_slice(b"TFSINV01");
    seat[8..16].copy_from_slice(&96_u64.to_le_bytes());
    assert_eq!(seat_image_end(&seat), None);
    assert_eq!(superseded_header(&seat), Some("TFSINV01"));
    // TFPXFER1 version 1: this form's magic, another version
    let mut old = layouts()[1].1.header();
    old[8..12].copy_from_slice(&1_u32.to_le_bytes());
    assert_eq!(ImageLayout::parse_header(&old), None);
    assert_eq!(superseded_header(&old), Some("TFPXFER1-v1"));
    // this form and foreign bytes are named by nothing
    for (_, layout) in layouts() {
        assert_eq!(superseded_header(&layout.header()), None);
    }
    assert_eq!(superseded_header(&seat_image_header(96, &[(1, 2)])), None);
    assert_eq!(superseded_header(b"TFPX"), None, "short of a magic");
    assert_eq!(superseded_header(&[0_u8; 64]), None);
}
