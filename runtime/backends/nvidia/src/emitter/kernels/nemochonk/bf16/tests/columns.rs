// =============================================================================
// File: columns.rs
// Description: The launches of a quarter of a BF16 sum and what they refuse, and the text of its programs.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::bf16::tests::columns
// =============================================================================

use super::*;
use crate::emitter::kernels::nemochonk::bf16::columns::*;

/// The matrices whose columns a group divides, with the part of each.
const DIVIDED: [([u32; 2], u32); 3] = [
    ([3072, 1536], 64),
    ([3072, 4096], 128),
    ([3072, 12_288], 128),
];
const TOKENS: usize = 130;

/// A quarter, its lines and its buffers, where a card stores whole steps of 256 columns and 64 bytes lie before them.
fn placed(
    [rows, columns]: [u32; 2],
    cards: u32,
    quarter: u32,
) -> (Quarter, [Lines; 2], [usize; 3]) {
    let held = (columns / cards) as usize;
    let stride = held.next_multiple_of(256);
    let own = Quarter {
        whole: matrix([rows, columns]),
        cards,
        from: quarter * (columns / 4),
    };
    let bytes = |count: usize| 64 + 2 * ((count - 1) * stride + held);
    let buffers = [
        bytes(rows as usize),
        bytes(TOKENS),
        4 * TOKENS * rows as usize,
    ];
    (own, [Lines { at: 64, stride }; 2], buffers)
}

/// Every quarter reads its own columns behind those that its card holds before it, with the part of the whole matrix.
#[test]
fn a_quarter_reads_its_own_columns() {
    for (shape, part) in DIVIDED {
        let [rows, columns] = shape;
        for cards in [2, 4] {
            for quarter in 0..4 {
                let (own, lines, buffers) = placed(shape, cards, quarter);
                let launch = own.launch(TOKENS, lines, buffers).unwrap();
                let (width, stride) = (columns / 4, lines[0].stride);
                let words = [
                    rows,
                    width,
                    TOKENS as u32,
                    part,
                    stride as u32,
                    stride as u32,
                ];
                assert_eq!(launch.words, words);
                let before = (quarter % (4 / cards) * width) as usize;
                let view =
                    |count: usize| [64 + 2 * before, 2 * ((count - 1) * stride + width as usize)];
                assert_eq!(launch.views, [view(rows as usize), view(TOKENS)]);
                let [stripe, lines, stripes] = launch.grid.grid;
                assert_eq!(lines * ROWS_A_BLOCK, rows);
                assert!((stripe * stripes * TOKENS_A_BLOCK) as usize >= TOKENS);
            }
        }
    }
}

/// Everything that the decision names is refused, each alone beside a launch that holds.
#[test]
fn a_quarter_outside_its_range_is_refused() {
    for (shape, part) in DIVIDED {
        let columns = shape[1];
        for (cards, quarter) in [(2, 0), (2, 1), (2, 3), (4, 0), (4, 1), (4, 3)] {
            let (own, lines, buffers) = placed(shape, cards, quarter);
            let takes =
                |own: Quarter, tokens, lines, buffers| own.launch(tokens, lines, buffers).is_some();
            assert!(takes(own, TOKENS, lines, buffers));
            for cards in [0, 1, 3, 5, 8, u32::MAX] {
                assert!(!takes(Quarter { cards, ..own }, TOKENS, lines, buffers));
            }
            // no start of a quarter, a start of a part among them
            for from in [
                1,
                64,
                part,
                columns / 8,
                columns / 4 + part,
                columns,
                u32::MAX,
            ] {
                assert!(
                    !takes(Quarter { from, ..own }, TOKENS, lines, buffers),
                    "{from}"
                );
            }
            // no whole turns in a quarter, no whole quarters, no matrix of the model
            for columns in [768, 1152, columns + 64, columns + 128, 0, 12_800] {
                let whole = matrix([shape[0], columns]);
                let own = Quarter {
                    whole,
                    from: 0,
                    ..own
                };
                let most = [usize::MAX; 3];
                assert!(!takes(
                    own,
                    TOKENS,
                    [Lines {
                        at: 0,
                        stride: 12_800
                    }; 2],
                    most
                ));
            }
            for tokens in [0, TOKENS + 1, i32::MAX as usize + 1, usize::MAX] {
                assert!(!takes(own, tokens, lines, buffers));
            }
            let held = (columns / cards) as usize;
            for which in 0..2 {
                let with = |at: usize, stride: usize| {
                    let mut lines = lines;
                    lines[which] = Lines { at, stride };
                    takes(own, TOKENS, lines, buffers)
                };
                let Lines { at, stride } = lines[which];
                assert!(with(at - 16, stride) && with(0, stride) && with(at, held));
                // the whole width for the stride, and one that ends before the columns of the card
                assert!(!with(at, columns as usize) && !with(0, columns as usize));
                assert!(!with(at, held - 8) && !with(at, columns as usize / 8) && !with(at, 0));
                // addresses and strides that are no reads of the program
                assert!([1, 2, 8, 15].iter().all(|by| !with(at - by, stride)));
                assert!((1..8).all(|by| !with(0, stride - by)));
                for at in [usize::MAX, usize::MAX - 15, usize::MAX / 2 + 1] {
                    assert!(!with(at, stride));
                }
                for stride in [usize::MAX, usize::MAX - 7, usize::MAX / 2 + 1, 1 << 40] {
                    assert!(!with(at, stride));
                }
                // the last quarter of a card ends with its buffer, and the next read would pass it
                let last = (quarter + 1).is_multiple_of(4 / cards);
                assert_eq!(with(at + 16, stride), !last);
            }
            for which in 0..3 {
                let mut short = buffers;
                short[which] -= if which == 2 || (quarter + 1).is_multiple_of(4 / cards) {
                    1
                } else {
                    columns as usize / 2 + 1
                };
                assert!(!takes(own, TOKENS, lines, short), "{which}");
            }
        }
    }
    // a stride past 32 bits is refused although its bytes would fit
    let (own, mut lines, _) = placed(DIVIDED[0].0, 4, 0);
    lines[1].stride = 1 << 33;
    assert!(own.launch(2, lines, [usize::MAX; 3]).is_none());

    let good = [[16, 16 + 4096]; 4];
    assert!(nano_bf16_quarters_grid(1024, good, 4096).is_some());
    for sums in [0, 1022, 1023, 1028, usize::MAX, usize::MAX / 4 + 1, 1 << 31] {
        assert!(
            nano_bf16_quarters_grid(sums, good, 4096).is_none(),
            "{sums}"
        );
    }
    assert!(nano_bf16_quarters_grid(1024, good, 4095).is_none());
    for which in 0..4 {
        for bad in [
            [16, 4111],
            [8, 1 << 20],
            [17, 1 << 20],
            [usize::MAX - 15, usize::MAX],
        ] {
            let mut quarters = good;
            quarters[which] = bad;
            assert!(nano_bf16_quarters_grid(1024, quarters, 4096).is_none());
        }
    }
}

/// A line without the numbers of its registers.
fn unnumbered(text: &str) -> String {
    let mut out = String::new();
    let mut register = false;
    for c in text.chars() {
        register = c == '%' || register && c.is_ascii_alphanumeric();
        if !(register && c.is_ascii_digit()) {
            out.push(c);
        }
    }
    out
}

/// The turns of a quarter are those of a whole sum, line by line. What it stores keeps the scale, which the owner takes off once behind three
/// additions.
#[test]
fn a_quarter_has_the_turns_of_a_whole_sum() {
    for target in Target::ALL {
        let [whole, quarter] = [Lift::Exponents, Lift::Kept]
            .map(|lift| nano_bf16_product(target, Stored::Sums, lift).unwrap());
        let turns = |kernel: &PtxKernel| {
            let (_, turns) = kernel.image.text().split_once("next_turn:").unwrap();
            let (turns, end) = turns.split_once("bra next_turn;").unwrap();
            (unnumbered(turns), end.to_owned())
        };
        let ([own, end], [other, back]) =
            (<[String; 2]>::from(turns(&quarter)), turns(&whole).into());
        assert!(own == other && own.contains("mma.sync"));
        assert_eq!(back.matches("0f30000000").count(), 64);
        assert_eq!(
            (
                end.matches("0f30000000").count(),
                end.matches("mul.rn").count()
            ),
            (0, 0)
        );
        assert!(nano_bf16_product(target, Stored::Activated, Lift::Kept).is_err());

        let kernel = nano_bf16_quarters(target).unwrap();
        let text = kernel.image.text();
        let last = text.rfind("add.rn.f32").unwrap();
        assert!(text.find("mul.rn.f32").unwrap() > last);
        let count = |op: &str| text.matches(op).count();
        assert_eq!(
            [count("add.rn.f32"), count("mul.rn.f32"), count("ld.global")],
            [12, 4, 4]
        );
    }
}
