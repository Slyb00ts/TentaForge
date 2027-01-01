// =============================================================================
// File: tiles.rs
// Description: The launches of a BF16 product over the tiles of the decode rows and what they refuse, and the text of its programs.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::bf16::tests::tiles
// =============================================================================

use super::*;
use crate::emitter::kernels::nemochonk::bf16::columns::*;
use crate::emitter::kernels::nemochonk::bf16::tiles::*;

const TOKENS: usize = 130;
const FORMS: [(Stored, Lift); 3] = [
    (Stored::Sums, Lift::Exponents),
    (Stored::Activated, Lift::Exponents),
    (Stored::Sums, Lift::Kept),
];

/// A launch whose buffers end with the last byte that it reads, 64 bytes before both and a tile and a line of room behind each step.
fn placed(shape: [u32; 2], quarter: bool) -> (TileShare, Tiles, Lines, [usize; 3]) {
    let [rows, columns] = shape.map(|n| n as usize);
    let width = if quarter { columns / 4 } else { columns };
    let across = width / 32 * 1024;
    let tiles = Tiles {
        at: 64,
        unit: across + 1024,
    };
    let lines = Lines {
        at: 64,
        stride: width + 64,
    };
    let sizes = [
        64 + (rows / 16 - 1) * tiles.unit + across,
        64 + 2 * ((TOKENS - 1) * lines.stride + width),
        4 * TOKENS * rows,
    ];
    let whole = matrix(shape);
    (TileShare { whole, quarter }, tiles, lines, sizes)
}

#[test]
fn a_launch_over_tiles_reads_to_its_last_byte_and_no_further() {
    let quarters = [[3072, 1536], [3072, 4096], [3072, 12_288]].map(|shape| (shape, true));
    for (shape, quarter) in SHAPES
        .map(|shape| (shape, false))
        .into_iter()
        .chain(quarters)
    {
        let (own, tiles, lines, sizes) = placed(shape, quarter);
        let launch = own
            .launch(TOKENS, tiles, lines, sizes, Stored::Sums)
            .unwrap();
        let [rows, columns] = shape;
        let width = if quarter { columns / 4 } else { columns };
        let [.., part] = nano_bf16_words(matrix(shape), 1).unwrap();
        let strides = [tiles.unit, lines.stride].map(|n| n as u32);
        assert_eq!(launch.words[..4], [rows, width, TOKENS as u32, part]);
        assert_eq!(launch.words[4..], strides);
        for (view, size) in launch.views.iter().zip(sizes) {
            assert_eq!(view[0] + view[1], size);
        }
        if !quarter {
            let bytes = [2 * rows * columns, 2 * TOKENS as u32 * columns].map(|n| n as usize);
            let sizes = [bytes[0], bytes[1], sizes[2]];
            let grid = nano_bf16_grid(matrix(shape), TOKENS, sizes, Stored::Sums);
            assert_eq!(launch.grid, grid.unwrap());
        }
        for i in 0..3 {
            let mut short = sizes;
            short[i] -= 1;
            assert!(
                own.launch(TOKENS, tiles, lines, short, Stored::Sums)
                    .is_none()
            );
        }
    }
}

#[test]
fn a_launch_over_tiles_refuses_what_it_cannot_read() {
    let most = [usize::MAX; 3];
    let (own, tiles, lines, _) = placed([3072, 1536], true);
    let launch = |own: TileShare, tiles, lines, tokens| {
        own.launch(tokens, tiles, lines, most, Stored::Sums)
            .is_some()
    };
    assert!(launch(own, tiles, lines, TOKENS));
    assert!(!launch(own, tiles, lines, 0) && !launch(own, tiles, lines, 1 << 31));
    let across = 12 * 1024;
    for unit in [0, 1024, across - 1024, across + 16, across + 512, 1 << 33] {
        assert!(
            !launch(own, Tiles { unit, ..tiles }, lines, TOKENS),
            "{unit}"
        );
    }
    assert!(launch(
        own,
        Tiles {
            unit: across,
            ..tiles
        },
        lines,
        TOKENS
    ));
    for at in [1, 2, 8, 24, usize::MAX - 15] {
        assert!(!launch(own, Tiles { at, ..tiles }, lines, TOKENS), "{at}");
        assert!(!launch(own, tiles, Lines { at, ..lines }, TOKENS), "{at}");
    }
    for stride in [0, 376, 385, 388, 1 << 33, usize::MAX] {
        assert!(
            !launch(own, tiles, Lines { stride, ..lines }, TOKENS),
            "{stride}"
        );
    }
    assert!(launch(
        own,
        tiles,
        Lines {
            stride: 384,
            ..lines
        },
        TOKENS
    ));
    assert!(
        own.launch(TOKENS, tiles, lines, most, Stored::Activated)
            .is_none()
    );
    // a matrix that no product takes, and quarters that are no whole turns
    for shape in [[3080, 1536], [3072, 1552], [0, 1536], [3072, 640]] {
        for quarter in [false, true] {
            let own = TileShare {
                whole: matrix(shape),
                quarter,
            };
            let (tiles, lines) = (
                Tiles {
                    at: 0,
                    unit: 1 << 20,
                },
                Lines {
                    at: 0,
                    stride: 1 << 14,
                },
            );
            assert!(!launch(own, tiles, lines, TOKENS), "{shape:?}");
        }
    }
    let narrow = TileShare {
        whole: matrix([3072, 768]),
        quarter: true,
    };
    let wide = Tiles {
        at: 0,
        unit: 1 << 20,
    };
    assert!(!launch(narrow, wide, lines, TOKENS));
}

/// A program of the tiles is that of the file's order but for the copies of the weights: the same loads and products, parts and stores.
#[test]
fn the_tiles_differ_from_the_order_of_the_file_in_their_copies_alone() {
    for target in Target::ALL {
        for (stored, lift) in FORMS {
            let file = nano_bf16_product(target, stored, lift).unwrap();
            let kernel = nano_bf16_tiles(target, stored, lift).unwrap();
            let [bounds, of_file] = [&kernel, &file].map(|kernel| &kernel.descriptor.bounds);
            assert_eq!(bounds.exact_block, of_file.exact_block);
            assert_eq!(bounds.static_shared_bytes, of_file.static_shared_bytes);
            assert_eq!(bounds.max_local_bytes, 0);
            let parts = |kernel: &PtxKernel| {
                let (start, turns) = kernel.image.text().split_once("next_turn:").unwrap();
                let (turn, end) = turns.split_once("bra next_turn;").unwrap();
                [start, turn, end].map(str::to_owned)
            };
            let (own, other) = (parts(&kernel), parts(&file));
            // the operations in their order, without registers, copies and the steps of their addresses
            let steps = |turn: &str| -> Vec<String> {
                let lines = turn.lines().map(str::trim);
                let lines =
                    lines.filter(|line| !line.contains("cp.async.c") && !line.contains("add.u64"));
                let names = lines.filter_map(|line| line.split_whitespace().next());
                names.map(str::to_owned).collect()
            };
            assert!(steps(&own[1]).len() > 128);
            for part in 1..3 {
                assert_eq!(steps(&own[part]), steps(&other[part]));
            }
            let count = |op: &str| [&own[0], &own[1], &own[2]].map(|part| part.matches(op).count());
            assert_eq!(count("cp.async.ca.shared.global"), [8, 16, 0]);
            assert_eq!(count("cp.async.cg.shared.global"), [8, 16, 0]);
        }
        for (stored, lift) in [
            (Stored::Sums, Lift::None),
            (Stored::Activated, Lift::None),
            (Stored::Activated, Lift::Kept),
        ] {
            assert!(nano_bf16_tiles(target, stored, lift).is_err());
        }
    }
}
