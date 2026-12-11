// =============================================================================
// File: codec_tests.rs
// Description: Host tests of the transfer codec (ADR-0069 step 3, slice 3a-1): the image layout over a device's Resolve, the span cut and its cap, a card's part of the spans, and both headers' bytes; moved with the codec from AMD's kernels/transfer.rs, plugin/transfer_async.rs and plugin/transfer_image.rs, plus the slice's own.
// Example: cargo test -p tenta-pool-runtime transfer::
// =============================================================================

#![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]

use super::*;
use crate::device::Resolve;
use crate::place::{ArenaId, CopyOp, DeviceAddr, Loc};
use std::io;

/// **Every arena a base and a block's bytes**, a block at `base + block * bytes + offset`, card and
/// store ids alike (AMD's rule); a record of an arena at the same arithmetic, its slot the block.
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
        let (arena, index, offset) = match place {
            Loc::Block {
                arena,
                block,
                offset,
            } => (arena, block, offset),
            Loc::Record {
                arena,
                slot,
                offset,
            } => (arena, slot, offset),
            _ => return None,
        };
        let (base, bytes) = *self.0.get(arena.0 as usize)?;
        Some(DeviceAddr(base + u64::from(index) * bytes + offset))
    }
}

/// **A device of one flat arena** (base zero, one byte a slot): a record at `device` resolves to
/// `device`, so a test can lay a piece at an address it names.
fn flat() -> Linear {
    Linear(vec![(0, 1)])
}

/// The record of [`flat`] that resolves to `device`.
const fn at(device: u64) -> Loc {
    Loc::Record {
        arena: ArenaId(0),
        slot: 0,
        offset: device,
    }
}

/// Where `resolve` puts `place`.
fn address(resolve: &impl Resolve, place: Loc) -> u64 {
    resolve
        .resolve(place)
        .expect("a place the device resolves")
        .0
}

/// `layers` of `(key va, value va)` as a [`Linear`] device and its arena pairs (keys first).
fn linear(
    layers: &[(u64, u64)],
    (key, value): (usize, usize),
) -> (Linear, Vec<(ArenaId, ArenaId)>) {
    let count = layers.len() as u32;
    let mut arenas: Vec<(u64, u64)> = layers.iter().map(|(k, _)| (*k, key as u64)).collect();
    arenas.extend(layers.iter().map(|(_, v)| (*v, value as u64)));
    let pairs = (0..count)
        .map(|l| (ArenaId(l), ArenaId(count + l)))
        .collect();
    (Linear(arenas), pairs)
}

fn pieces_of(
    layers: &[(u64, u64)],
    blocks: &[u32],
    sizes: (usize, usize),
) -> Result<(Vec<ImagePiece>, usize), CodecError> {
    let (device, arenas) = linear(layers, sizes);
    image_pieces(&device, &arenas, &block_runs(blocks), sizes)
}

/// A span at `address` as the tests lay it: the region numbered by its old address, from offset
/// zero, so a host place `region + offset` is the old address arithmetic.
fn span_at(address: u64, bytes: usize) -> HostSpan {
    HostSpan {
        region: crate::place::HostRegionId(address),
        offset: 0,
        bytes,
    }
}

/// A span's place as one number: its region's old address plus its offset.
fn place_of(span: &HostSpan) -> u64 {
    span.region.0 + span.offset
}

/// A copy's host place (`region + offset`, [`span_at`]) and the address its card side resolves to
/// through `resolve`, by its direction: the host side a region, the card side a block or a record,
/// never an address.
fn ends(copy: &CopyOp, direction: CopyDirection, resolve: &impl Resolve) -> (u64, u64) {
    let (host, card) = match direction {
        CopyDirection::Out => (copy.dst, copy.src),
        CopyDirection::In => (copy.src, copy.dst),
    };
    let Loc::Region { region, offset } = host else {
        panic!("a codec copy's host side is a region: {copy:?}");
    };
    assert!(
        matches!(card, Loc::Block { .. } | Loc::Record { .. }),
        "a codec copy's card side is a block or a record: {copy:?}"
    );
    (region.0 + offset, address(resolve, card))
}

/// **Consecutive blocks coalesce, in order, and nothing else does.**
///
/// **Mutation.** Coalesce a block one below the run (`first - 1`) or sort the list: a row moves.
#[test]
fn consecutive_blocks_coalesce_in_order() {
    assert_eq!(block_runs(&[]), vec![]);
    assert_eq!(block_runs(&[7]), vec![(7, 1)]);
    assert_eq!(
        block_runs(&[3, 4, 5, 9, 10, 2]),
        vec![(3, 3), (9, 2), (2, 1)]
    );
    assert_eq!(block_runs(&[5, 4]), vec![(5, 1), (4, 1)]);
    assert_eq!(block_runs(&[u32::MAX, 0]), vec![(u32::MAX, 1), (0, 1)]);
}

/// **An image's offsets are the layout the copy program's plan wrote** (ADR-0054): layer `l`'s keys
/// of the list's block `i` at `l * (key + value) * blocks + i * key`, its values past the layer's
/// every key, whatever physical block it is, so an image exported from one handle imports into a
/// seat holding other blocks; the pieces cover the part.
///
/// **Mutation.** Offset the image by the physical block instead of the list place, or put values
/// before keys: this fails.
#[test]
fn a_piece_lies_where_the_layout_puts_its_list_place() {
    let (key, value) = (8_192, 16_384);
    let layers = [
        (0x1_0000_0000_u64, 0x2_0000_0000_u64),
        (0x3_0000_0000, 0x4_0000_0000),
    ];
    let list = [4_u32, 5, 9];
    let (pieces, bytes) = pieces_of(&layers, &list, (key, value)).unwrap();
    let (device, _) = linear(&layers, (key, value));
    assert_eq!(bytes, kv_image_bytes(2, 3, (key, value)).unwrap());
    assert!(pieces_cover(&pieces, bytes));
    let blocks = list.len();
    let layer_bytes = (key + value) * blocks;
    for (layer, (key_va, value_va)) in layers.iter().enumerate() {
        for (place, physical) in list.iter().enumerate() {
            for (va, block, stream) in [(*key_va, key, 0), (*value_va, value, key * blocks)] {
                let image = layer * layer_bytes + stream + place * block;
                let device_at = va + u64::from(*physical) * block as u64;
                let piece = pieces
                    .iter()
                    .find(|piece| piece.image <= image && image < piece.image + piece.bytes)
                    .unwrap();
                assert_eq!(
                    address(&device, piece.place) + (image - piece.image) as u64,
                    device_at
                );
            }
        }
    }
    // another list of the same length: the same image ranges
    let (other, again) = pieces_of(&layers, &[0, 1, 2], (key, value)).unwrap();
    assert_eq!(again, bytes);
    assert!(pieces_ordered(&other, bytes));
    assert_eq!(
        pieces_of(&layers, &[], (key, value)),
        Err(CodecError::Empty)
    );
    assert_eq!(pieces_of(&[], &[0], (key, value)), Err(CodecError::Empty));
    assert_eq!(pieces_of(&layers, &[0], (0, value)), Err(CodecError::Empty));
}

/// **A device that cuts a run into several pieces gives the same image** (NVIDIA's store at a
/// chunk edge): the pieces of a run follow one another in the image, every byte where the linear
/// device puts it; a run the device does not resolve to its bytes is refused, never laid short.
///
/// **Mutation.** Advance the image offset by the run instead of by each piece: this fails.
#[test]
fn a_run_a_device_cuts_is_laid_piece_after_piece() {
    struct Cut(Linear, u32);
    impl Resolve for Cut {
        fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
            let bytes = self.0.0[arena.0 as usize].1;
            (first..first + count)
                .step_by(self.1 as usize)
                .flat_map(|at| self.0.pieces(arena, at, self.1.min(first + count - at)))
                .map(|(device, length)| {
                    assert_eq!(length % bytes, 0);
                    (device, length)
                })
                .collect()
        }
        fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
            self.0.resolve(place)
        }
    }
    let sizes = (4_096, 2_048);
    let layers = [(0x10_0000_0000_u64, 0x20_0000_0000_u64); 3];
    let list: Vec<u32> = (100..140).chain(7..9).collect();
    let (whole, bytes) = pieces_of(&layers, &list, sizes).unwrap();
    let (linear_device, arenas) = linear(&layers, sizes);
    let cut = Cut(linear_device, 3);
    let (cut_pieces, cut_bytes) = image_pieces(&cut, &arenas, &block_runs(&list), sizes).unwrap();
    assert_eq!(cut_bytes, bytes);
    assert!(cut_pieces.len() > whole.len());
    assert!(pieces_cover(&cut_pieces, bytes));
    // byte by byte, the same device address; a cut piece names the block it starts in, at its
    // first byte
    for piece in &cut_pieces {
        let owner = whole
            .iter()
            .find(|each| each.image <= piece.image && piece.image < each.image + each.bytes)
            .unwrap();
        assert_eq!(
            address(&cut, piece.place),
            address(&cut, owner.place) + (piece.image - owner.image) as u64
        );
        assert!(piece.image + piece.bytes <= owner.image + owner.bytes);
        let Loc::Block { offset, .. } = piece.place else {
            panic!("a key or value piece names a block: {piece:?}");
        };
        assert_eq!(offset, 0, "a cut at a block's edge starts at its block");
    }
    struct Short;
    impl Resolve for Short {
        fn pieces(&self, _arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
            // one block short of the run, and nothing for an arena past the first
            vec![(
                DeviceAddr(u64::from(first) << 20),
                u64::from(count - 1) * 64,
            )]
        }
        fn resolve(&self, _place: Loc) -> Option<DeviceAddr> {
            None
        }
    }
    let one = [(ArenaId(0), ArenaId(1))];
    assert_eq!(
        image_pieces(&Short, &one, &[(0, 2)], (64, 64)),
        Err(CodecError::Unresolved)
    );
    assert_eq!(
        image_pieces(&Short, &one, &[(0, 1)], (64, 64)),
        Err(CodecError::Unresolved),
        "a run resolved to no byte"
    );
}

/// **A part's copies to host spans cut its pieces at every span's edge**: every byte a piece covers
/// is moved once, at the host address of its place in its span and the device address of its place
/// in its piece, in both directions; a gap between pieces (a page's padding) moves nothing, and an
/// empty span is passed over.
///
/// **Mutation.** Offset the host address by the piece instead of the span's start, or let a copy
/// run past a span's end: this fails.
#[test]
fn copies_to_host_spans_cut_the_pieces_at_every_span_edge() {
    let block = 16_640;
    let layers = [
        (0x1_0000_0000_u64, 0x2_0000_0000_u64),
        (0x3_0000_0000, 0x4_0000_0000),
    ];
    let list: Vec<u32> = (0..37).rev().collect();
    let (mut pieces, kv) = pieces_of(&layers, &list, (block, block)).unwrap();
    // the layers' arenas, and a flat records arena past them for the state part
    let (mut device, _) = linear(&layers, (block, block));
    device.0.push((0, 1));
    let state = ArenaId(device.0.len() as u32 - 1);
    let piece = |image, at: u64, bytes| ImagePiece {
        image,
        place: Loc::Record {
            arena: state,
            slot: 0,
            offset: at,
        },
        bytes,
    };
    // a state part with a gap past its window
    pieces.push(piece(kv, 0x5_0000_0000, 12_288));
    pieces.push(piece(kv + 16_384, 0x6_0000_0000, 4_096));
    let total = kv + 24_576;
    // uneven spans, one empty, at unrelated addresses
    let mut spans = Vec::new();
    let mut at = 0;
    for (index, length) in [4_096_usize, 0, 1 << 20, 3 * 4_096, 777 * 16]
        .iter()
        .enumerate()
    {
        spans.push(span_at(
            0x7000_0000_0000 + (index as u64) * (1 << 32),
            *length,
        ));
        at += length;
    }
    spans.push(span_at(0x7f00_0000_0000, total - at));
    let span_of = |image: usize| {
        let mut start = 0;
        for span in &spans {
            if image < start + span.bytes {
                return (place_of(span) + (image - start) as u64, start + span.bytes);
            }
            start += span.bytes;
        }
        panic!("an image byte past the spans");
    };
    let cut = copy_cut(1 << 30, None);
    // an export leaves no gap: the gapped pieces are refused, and the gaps filled are cut alike
    assert_eq!(
        span_copies(&pieces, &spans, CopyDirection::Out, cut),
        Err(CodecError::PiecesOutOfPlace)
    );
    let mut filled = pieces.clone();
    filled.insert(filled.len() - 1, piece(kv + 12_288, 0x8_0000_0000, 4_096));
    filled.push(piece(kv + 20_480, 0x9_0000_0000, 4_096));
    for (direction, pieces) in [(CopyDirection::Out, &filled), (CopyDirection::In, &pieces)] {
        let copies = span_copies(pieces, &spans, direction, cut).unwrap();
        let mut moved = vec![0_u8; total];
        for copy in &copies {
            let length = copy.bytes as usize;
            let (host, card) = ends(copy, direction, &device);
            let piece = pieces
                .iter()
                .find(|piece| {
                    let start = address(&device, piece.place);
                    start <= card && card < start + piece.bytes as u64
                })
                .unwrap();
            let image = piece.image + (card - address(&device, piece.place)) as usize;
            let (expected, span_end) = span_of(image);
            assert_eq!(
                host, expected,
                "the host address of the byte's place in its span"
            );
            assert!(image + length <= span_end, "a copy runs past its span");
            assert!(image + length <= piece.image + piece.bytes);
            for byte in &mut moved[image..image + length] {
                *byte += 1;
            }
        }
        for (image, count) in moved.iter().enumerate() {
            let covered = pieces
                .iter()
                .any(|piece| piece.image <= image && image < piece.image + piece.bytes);
            assert_eq!(*count, u8::from(covered), "image byte {image}");
        }
    }
    // spans short of the pieces, and pieces out of order, are refused
    assert_eq!(
        span_copies(&pieces, &spans[..2], CopyDirection::In, cut),
        Err(CodecError::PiecesOutOfPlace)
    );
    let mut reversed = pieces.clone();
    reversed.swap(0, 1);
    assert!(span_copies(&reversed, &spans, CopyDirection::In, cut).is_err());
}

/// **The span cut is the queue's most and its batch cap, the smaller**: no copy passes it, a long
/// piece is cut into whole cuts and a last remainder, the copies laid end to end are the piece, and
/// with no cap the cut is the queue's most alone (AMD's 1 GiB); a cut of no byte is refused.
///
/// **Mutation.** Cut at `copy_bytes_most` alone whatever the cap: this fails.
#[test]
fn the_span_cut_is_the_smaller_of_the_queues_most_and_its_batch_cap() {
    let most = 1_u64 << 30;
    assert_eq!(copy_cut(most, None), most);
    assert_eq!(copy_cut(most, Some(32 << 20)), 32 << 20);
    assert_eq!(copy_cut(most, Some(2 << 30)), most);
    let bytes = (2 << 30) + 12_288;
    let long = [ImagePiece {
        image: 0,
        place: at(0x5_0000_0000),
        bytes,
    }];
    let spans = [span_at(0x7200_0000_0000, bytes)];
    for (cap, expected) in [
        (None, vec![most, most, 12_288]),
        // 2 GiB + 12 KiB in 768 MiB cuts
        (
            Some(768 << 20),
            vec![768 << 20, 768 << 20, (512 << 20) + 12_288],
        ),
    ] {
        let copies = span_copies(&long, &spans, CopyDirection::Out, copy_cut(most, cap)).unwrap();
        let lengths: Vec<u64> = copies.iter().map(|copy| copy.bytes).collect();
        let cut = cap.unwrap_or(most);
        assert_eq!(lengths, expected);
        assert!(lengths.iter().all(|length| *length <= cut && *length > 0));
        assert_eq!(lengths.iter().sum::<u64>(), bytes as u64);
        let mut at = 0x5_0000_0000;
        for copy in &copies {
            let (host, device) = ends(copy, CopyDirection::Out, &flat());
            assert_eq!(device, at);
            assert_eq!(host - 0x7200_0000_0000, at - 0x5_0000_0000);
            at += copy.bytes;
        }
    }
    assert_eq!(
        span_copies(&long, &spans, CopyDirection::Out, 0),
        Err(CodecError::NoCut)
    );
}

/// **A part's pieces cut to a window's range keep every byte of it once**, each at the place of its
/// byte in its piece, laid from the range's first byte; what a job's copies touch is read through
/// the device's resolve, and a piece it does not resolve is refused.
///
/// **Mutation.** Offset a cut piece's place by the range's start instead of the piece's: this fails.
#[test]
fn pieces_cut_to_a_window_keep_its_bytes_once() {
    let piece = |image, device, bytes| ImagePiece {
        image,
        place: at(device),
        bytes,
    };
    let pieces = [
        piece(0, 0x1000, 100),
        piece(100, 0x9000, 300),
        piece(400, 0x20000, 50),
    ];
    let cut = clip_pieces(&pieces, (60, 420)).unwrap();
    assert_eq!(
        cut,
        vec![
            piece(0, 0x1000 + 60, 40),
            piece(40, 0x9000, 300),
            piece(340, 0x20000, 20)
        ]
    );
    assert!(
        pieces_cover(&cut, 360),
        "a window of a covered part is covered"
    );
    assert!(clip_pieces(&pieces, (450, 500)).unwrap().is_empty());
    // what a job's copies touch: adjacent pieces merged, at the places' addresses
    assert_eq!(
        piece_ranges(
            &flat(),
            &[
                piece(0, 0x1000, 16),
                piece(16, 0x1010, 16),
                piece(32, 0x9000, 8)
            ]
        ),
        Ok(vec![
            (DeviceAddr(0x1000), DeviceAddr(0x1020)),
            (DeviceAddr(0x9000), DeviceAddr(0x9008))
        ])
    );
    let elsewhere = ImagePiece {
        place: Loc::Record {
            arena: ArenaId(1),
            slot: 0,
            offset: 0,
        },
        ..piece(0, 0, 16)
    };
    assert_eq!(
        piece_ranges(&flat(), &[elsewhere]),
        Err(CodecError::Unresolved)
    );
}

/// **A card's part of an image is cut out of the whole image's spans at its own edges**: the parts'
/// spans laid end to end are each part's bytes once, at the host address of their place in the
/// image's spans; a window reaches a card's part only where they meet.
///
/// **Mutation.** Offset a cut span by the range's start instead of the span's: this fails.
#[test]
fn a_cards_part_is_cut_out_of_the_images_spans() {
    let spans = [
        span_at(0x1000_0000, 100),
        span_at(0x2000_0000, 4096),
        span_at(0x3000_0000, 50),
    ];
    let total = 4246;
    let ranges = card_ranges(64, &[3000, total - 64 - 3000]);
    assert_eq!(ranges, vec![(64, 3064), (3064, total)]);
    let mut seen = 0;
    for (start, end) in [(0, 64)].into_iter().chain(ranges.iter().copied()) {
        let cut = part_spans(&spans, start, end);
        assert_eq!(
            cut.iter().map(|span| span.bytes).sum::<usize>(),
            end - start
        );
        let mut at = start;
        for span in cut {
            // the host address of image byte `at`
            let mut base = 0;
            let owner = spans
                .iter()
                .find(|each| {
                    let inside = at >= base && at < base + each.bytes;
                    if !inside {
                        base += each.bytes;
                    }
                    inside
                })
                .unwrap();
            assert_eq!(place_of(&span), place_of(owner) + (at - base) as u64);
            at += span.bytes;
        }
        seen += end - start;
    }
    assert_eq!(seen, total);
    assert!(part_spans(&spans, 10, 10).is_empty());
    // a window of 4096 bytes from offset 0 (its spans the image's first 4096 bytes)
    let window = part_spans(&spans, 0, 4096);
    let (first, within) = device_window_part(&window, (0, 4096), ranges[0]).unwrap();
    assert_eq!(within, (0, 3000));
    assert_eq!(first, part_spans(&spans, 64, 3064));
    let (second, within) = device_window_part(&window, (0, 4096), ranges[1]).unwrap();
    assert_eq!(within, (0, 4096 - 3064));
    assert_eq!(second, part_spans(&spans, 3064, 4096));
    assert_eq!(device_window_part(&window, (0, 4096), (4096, 4200)), None);
    assert_eq!(window_cut((0, 100), (0, 4096)), Some((0, 100)));
    assert_eq!(window_cut((100, 9000), (4096, 4096)), Some((4096, 8192)));
    assert_eq!(window_cut((9000, 9100), (4096, 4096)), None);
    assert_eq!(window_cut((0, 4096), (4096, 4096)), None);
}

fn layout() -> ImageLayout {
    ImageLayout {
        engine: ENGINE_MIXED,
        positions: 2048,
        lanes: Vec::new(),
        cards: vec![
            CardLayout {
                kv_bytes: 64,
                state_bytes: 32,
                key_block: 8,
                value_block: 8,
                layers: 2,
                ring: 0,
            },
            CardLayout {
                kv_bytes: 64,
                state_bytes: 16,
                key_block: 8,
                value_block: 8,
                layers: 2,
                ring: 12,
            },
        ],
    }
}

fn image(layout: &ImageLayout) -> Vec<u8> {
    let mut out = layout.header();
    let body = layout.image_bytes().unwrap() as usize - out.len();
    out.extend((0..body).map(|at| at as u8));
    out
}

/// **A header parses back to the layout it was written from, and anything else is no image.**
///
/// **Mutation.** Skip the length test or the reserved-word test in `parse`: a row moves.
#[test]
fn a_header_parses_back_and_nothing_else_does() {
    let layout = layout();
    let bytes = image(&layout);
    assert_eq!(bytes.len(), 32 + 64 + 64 + 32 + 64 + 16);
    assert_eq!(ImageLayout::parse(&bytes), Some(layout.clone()));
    assert_eq!(
        ImageLayout::parse_header(&bytes[..layout.header_bytes()]),
        Some(layout.clone()),
        "the first window's header alone"
    );
    assert_eq!(ImageLayout::parse(&bytes[..bytes.len() - 1]), None);
    let mut longer = bytes.clone();
    longer.push(0);
    assert_eq!(ImageLayout::parse(&longer), None);
    let mut magic = bytes.clone();
    magic[0] ^= 1;
    assert_eq!(ImageLayout::parse(&magic), None);
    let mut reserved = bytes.clone();
    reserved[28] = 1;
    assert_eq!(ImageLayout::parse(&reserved), None);
    // Version 1 (no drafter word, no drafter section) is not read.
    let mut first_version = bytes.clone();
    first_version[8..12].copy_from_slice(&1_u32.to_le_bytes());
    assert_eq!(ImageLayout::parse(&first_version), None);
    // The drafter word is the image's: another count parses, is the same shape, and is not
    // equal; a count on a card with no state part is no image.
    let mut carried = bytes.clone();
    carried[32 + 28] = 4;
    let parsed = ImageLayout::parse(&carried).unwrap();
    assert_eq!(parsed.cards[0].ring, 4);
    assert!(parsed.same_shape(&layout) && parsed != layout);
    let mut stateless = layout.clone();
    stateless.cards[0].state_bytes = 0;
    stateless.cards[0].ring = 3;
    let mut header = stateless.header();
    header.resize(stateless.image_bytes().unwrap() as usize, 0);
    assert_eq!(ImageLayout::parse(&header), None);
    // Another layout of the same length is parsed — and is not equal to this model's.
    let mut other = layout.clone();
    other.cards[0].key_block = 16;
    other.cards[0].value_block = 0;
    let mut swapped = other.header();
    swapped.extend_from_slice(&bytes[layout.header_bytes()..]);
    assert_ne!(ImageLayout::parse(&swapped), Some(layout.clone()));
    assert!(!ImageLayout::parse(&swapped).unwrap().same_shape(&layout));
}

/// **A card's sections are where the header says.**
#[test]
fn sections_follow_the_header() {
    let layout = layout();
    let bytes = image(&layout);
    let sections = layout.sections(&bytes).unwrap();
    assert_eq!(sections.len(), 2);
    assert_eq!(sections[0].0.len(), 64);
    assert_eq!(sections[0].1.len(), 32);
    assert_eq!(sections[1].1.len(), 16);
    assert_eq!(sections[0].0[0], 0);
    assert_eq!(sections[1].0[0], (64 + 32) as u8);
    assert!(layout.sections(&bytes[1..]).is_none());
}

/// **The two headers are their bytes, the drafter ring word included** (the byte identity of slice
/// 3a-1, H7): a one-card `TFPXFER1` header of 64 bytes with a nonzero ring, word for word, parsed
/// back with its ring; a pair's carries a ring a card; a `TFSIAM01` header of 192 bytes.
///
/// **Mutation.** Write the ring before the layers, drop the reserved word, or put the seat header's
/// end at byte 8: this fails.
#[test]
fn both_headers_are_their_bytes_with_a_nonzero_ring() {
    let one = ImageLayout {
        engine: ENGINE_MIXED,
        positions: 0x0102_0304_0506_0708,
        lanes: Vec::new(),
        cards: vec![CardLayout {
            kv_bytes: 0x1111_2222_3333_4444,
            state_bytes: 0x5555_6666,
            key_block: 16_640,
            value_block: 33_280,
            layers: 16,
            ring: 2_048,
        }],
    };
    let mut expected = Vec::new();
    expected.extend_from_slice(b"TFPXFER1");
    for word in [2_u32, 2] {
        expected.extend_from_slice(&word.to_le_bytes());
    }
    expected.extend_from_slice(&0x0102_0304_0506_0708_u64.to_le_bytes());
    for word in [1_u32, 0] {
        expected.extend_from_slice(&word.to_le_bytes());
    }
    expected.extend_from_slice(&0x1111_2222_3333_4444_u64.to_le_bytes());
    expected.extend_from_slice(&0x5555_6666_u64.to_le_bytes());
    for word in [16_640_u32, 33_280, 16, 2_048] {
        expected.extend_from_slice(&word.to_le_bytes());
    }
    assert_eq!(one.header(), expected);
    assert_eq!(one.header_bytes(), 64);
    let parsed = ImageLayout::parse_header(&expected).unwrap();
    assert_eq!(parsed, one);
    assert_eq!(parsed.cards[0].ring, 2_048);
    let pair = layout();
    let header = pair.header();
    assert_eq!(header.len(), 96);
    assert_eq!(&header[32 + 32 + 28..96], &12_u32.to_le_bytes());
    assert_eq!(
        ImageLayout::parse_header(&header).unwrap().cards[1].ring,
        12
    );
    assert_eq!(MAGIC, b"TFPXFER1");
    assert_eq!((IMAGE_VERSION, ENGINE_DENSE, ENGINE_MIXED), (2, 1, 2));
    // the seat image's header
    let parts = [(0x10_0000_u64, 0x2000_u64), (0x30_0000, 0x4000)];
    let seat = seat_image_header(4_097, &parts);
    let mut expected = [0_u8; SEAT_IMAGE_HEADER_BYTES];
    expected[..8].copy_from_slice(b"TFSIAM01");
    expected[16..24].copy_from_slice(&4_097_u64.to_le_bytes());
    expected[24..32].copy_from_slice(&2_u64.to_le_bytes());
    expected[32..40].copy_from_slice(&0x10_0000_u64.to_le_bytes());
    expected[40..48].copy_from_slice(&0x2000_u64.to_le_bytes());
    expected[48..56].copy_from_slice(&0x30_0000_u64.to_le_bytes());
    expected[56..64].copy_from_slice(&0x4000_u64.to_le_bytes());
    assert_eq!(seat, expected);
    assert_eq!(
        seat_image_bytes(&parts),
        192 + 0x10_0000 + 0x2000 + 0x30_0000 + 0x4000
    );
    assert_eq!(seat_image_end(&seat), Some(4_097));
    assert_eq!(seat_image_end(&seat[..191]), None, "short of a header");
    assert_eq!(seat_image_parts(&seat), Some(parts.to_vec()));
    assert_eq!(seat_image_parts(&seat[..191]), None, "short of a header");
    let mut none = seat;
    none[24..32].copy_from_slice(&0_u64.to_le_bytes());
    assert_eq!(seat_image_parts(&none), None, "no card");
    let mut many = seat;
    many[24..32].copy_from_slice(&11_u64.to_le_bytes());
    assert_eq!(seat_image_parts(&many), None, "past the most cards");
    let mut other = seat;
    other[7] ^= 1;
    assert_eq!(seat_image_end(&other), None, "another magic");
    // the most cards a header names fill it to the last byte
    let ten = [(1_u64, 2_u64); SEAT_IMAGE_MOST_CARDS];
    let full = seat_image_header(9, &ten);
    assert_eq!(&full[176..184], &1_u64.to_le_bytes());
    assert_eq!(&full[184..192], &2_u64.to_le_bytes());
}

/// **A codec refusal is AMD's error**: the text and kind its codec answered.
#[test]
fn a_codec_refusal_keeps_amds_texts_and_kinds() {
    for (error, kind, text) in [
        (
            CodecError::Empty,
            io::ErrorKind::InvalidInput,
            "a transfer of no blocks, no layers or empty blocks",
        ),
        (
            CodecError::ImageTooLarge,
            io::ErrorKind::Other,
            "a transfer image larger than a size holds",
        ),
        (
            CodecError::SpansTooLong,
            io::ErrorKind::Other,
            "host spans longer than a size holds",
        ),
        (
            CodecError::PiecesOutOfPlace,
            io::ErrorKind::InvalidInput,
            "a transfer's pieces are out of order, past its host spans, or (an export) leave a gap",
        ),
        (
            CodecError::PiecePastSpans,
            io::ErrorKind::Other,
            "a piece past its host spans",
        ),
    ] {
        let io = io::Error::from(error);
        assert_eq!((io.kind(), io.to_string().as_str()), (kind, text));
    }
    assert_eq!(
        kv_image_bytes(usize::MAX, 2, (1, 1)),
        Err(CodecError::ImageTooLarge)
    );
}

/// **A copy's host side is its span's region at the span's own offset plus the byte's place in it**
/// (a segment that does not start at its region's first byte): the region and offset each copy
/// names, in both directions.
///
/// **Mutation.** Drop the span's own offset: this fails.
#[test]
fn a_copy_names_its_spans_region_at_the_spans_offset() {
    let pieces = [ImagePiece {
        image: 0,
        place: at(0x5_0000_0000),
        bytes: 8192,
    }];
    let spans = [
        HostSpan {
            region: crate::place::HostRegionId(3),
            offset: 4096,
            bytes: 100,
        },
        HostSpan {
            region: crate::place::HostRegionId(4),
            offset: 12_288,
            bytes: 8092,
        },
    ];
    for direction in [CopyDirection::Out, CopyDirection::In] {
        let copies = span_copies(&pieces, &spans, direction, 1 << 30).unwrap();
        let host: Vec<Loc> = copies
            .iter()
            .map(|copy| match direction {
                CopyDirection::Out => copy.dst,
                CopyDirection::In => copy.src,
            })
            .collect();
        assert_eq!(
            host,
            vec![
                Loc::Region {
                    region: crate::place::HostRegionId(3),
                    offset: 4096
                },
                Loc::Region {
                    region: crate::place::HostRegionId(4),
                    offset: 12_288
                }
            ]
        );
    }
}

/// **An image of a pool of ring lanes names its lanes, and images of the two layouts refuse each other** (ADR-0013
/// amendment of 2026-12-05, ring images): a header of one lane is the one it was (the word after the card count zero,
/// no lane record), a header of lanes round-trips with each lane's window, rows and head after the cards, a reader of
/// one lane takes no image of lanes (and the reverse, and a head moved by one block), and a header naming one lane is
/// no header.
///
/// **Mutation caught:** a lane record left out of the header or its length, the lanes left out of the comparison, a
/// one-lane header that writes a lane word, or a lane count of one admitted.
#[test]
fn an_image_of_ring_lanes_names_them_and_the_two_layouts_refuse_each_other() {
    let one = layout();
    let header = one.header();
    assert_eq!(header.len(), 32 + 2 * 32);
    assert_eq!(&header[28..32], &[0, 0, 0, 0]);
    let mut rings = layout();
    rings.lanes = vec![
        LaneLayout {
            window: 0,
            first_row: 0,
            rows: 1,
            head: 0,
        },
        LaneLayout {
            window: 1_024,
            first_row: 1,
            rows: 5,
            head: 64,
        },
    ];
    let ring_header = rings.header();
    assert_eq!(ring_header.len(), 32 + 2 * 32 + 2 * 16);
    assert_eq!(&ring_header[28..32], &2_u32.to_le_bytes());
    assert_eq!(ImageLayout::parse_header(&ring_header), Some(rings.clone()));
    assert_eq!(rings.header_bytes(), ring_header.len());
    assert_eq!(
        rings.image_bytes(),
        one.image_bytes().map(|bytes| bytes + 32)
    );
    let parsed = ImageLayout::parse_header(&ring_header).expect("a header");
    assert!(parsed.same_shape(&rings));
    assert!(!parsed.same_shape(&one));
    assert!(
        !ImageLayout::parse_header(&header)
            .expect("a header")
            .same_shape(&rings)
    );
    let mut moved = rings.clone();
    moved.lanes[1].head = 65;
    assert!(!parsed.same_shape(&moved));
    let mut lone = rings.clone();
    lone.lanes.truncate(1);
    assert_eq!(ImageLayout::parse_header(&lone.header()), None);
}

/// **A dense card's state part is its drafter's context, admitted beside a model that writes none** (ADR-0054 amendment of
/// 2026-12-11): a dense image of ring lanes whose card carries a drafter part of its whole positions is admitted by the
/// model's layout of no state part and is longer by the part; one of no drafter part is the model's own; a drafter part
/// of other positions, a target part of other bytes and a mixed engine's other state part are refused.
///
/// **Mutation caught:** the admission's state part compared (the drafter's image refused), its drafter positions left
/// unchecked, its target part left unchecked, or a mixed engine's state relaxed.
#[test]
fn a_dense_cards_drafter_part_is_admitted_beside_a_model_that_writes_none() {
    let mut model = layout();
    model.engine = ENGINE_DENSE;
    model.cards.truncate(1);
    model.cards[0].state_bytes = 0;
    model.lanes = vec![
        LaneLayout {
            window: 0,
            first_row: 0,
            rows: 1,
            head: 0,
        },
        LaneLayout {
            window: 1_024,
            first_row: 1,
            rows: 5,
            head: 64,
        },
    ];
    let mut carried = model.clone();
    carried.cards[0].state_bytes = 40;
    carried.cards[0].ring = 2048;
    let parsed = ImageLayout::parse_header(&carried.header()).expect("a header");
    assert!(parsed.admits(&model) && !parsed.same_shape(&model));
    assert_eq!(
        parsed.image_bytes(),
        model.image_bytes().map(|bytes| bytes + 40)
    );
    assert!(model.admits(&model));
    let mut short = carried.clone();
    short.cards[0].ring = 1024;
    assert!(!short.admits(&model));
    let mut other = carried.clone();
    other.cards[0].kv_bytes = 72;
    assert!(!other.admits(&model));
    let mixed = layout();
    let mut more = mixed.clone();
    more.cards[0].state_bytes = 40;
    assert!(!more.admits(&mixed));
}

/// **A mixed card's page is followed by a shared drafter's part of the image's positions, admitted beside a model that
/// writes the page alone** (ADR-0054 amendment of 2026-12-11, Qwen4's shared drafter on the mixed engine): an image whose
/// first card carries a part past its page, its drafter positions the image's, and whose second card carries none, is
/// admitted and longer by the part; a part with no drafter positions, positions of another length, a page shorter than
/// the model's and another target part are refused (drafter positions with no part are a page's own section, ADR-0053's,
/// which the card bounds).
///
/// **Mutation caught:** the mixed engine's state compared whole (the drafter's part refused), a part admitted with no or
/// other drafter positions, the page's own bytes left unchecked, or the target part left unchecked.
#[test]
fn a_mixed_cards_drafter_part_follows_its_page() {
    let mut model = layout();
    for card in &mut model.cards {
        card.ring = 0;
    }
    let mut carried = model.clone();
    carried.cards[0].state_bytes = 32 + 48;
    carried.cards[0].ring = 2048;
    let parsed = ImageLayout::parse_header(&carried.header()).expect("a header");
    assert!(parsed.admits(&model) && !parsed.same_shape(&model));
    assert_eq!(
        parsed.image_bytes(),
        model.image_bytes().map(|bytes| bytes + 48)
    );
    let mut unnamed = carried.clone();
    unnamed.cards[0].ring = 0;
    assert!(!unnamed.admits(&model));
    let mut short = carried.clone();
    short.cards[0].ring = 1024;
    assert!(!short.admits(&model));
    let mut page = carried.clone();
    page.cards[0].state_bytes = 16;
    assert!(!page.admits(&model));
    let mut other = carried.clone();
    other.cards[1].kv_bytes = 72;
    assert!(!other.admits(&model));
}
