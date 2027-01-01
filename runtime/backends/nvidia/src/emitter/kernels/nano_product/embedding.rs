// =============================================================================
// File: embedding.rs
// Description: The first streams of a Nano pass: the embeddings of its tokens, whose numbers the card reads itself, and the rows of its pictures.
// Example: let kernel = nano_embedding(Target::Sm121a, 14)?;
// =============================================================================

use super::{column, direct_load, direct_weight, q4_values, q6_values};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Values of an embedding.
const WIDTH: usize = 3072;
/// Bytes of a row's entry in the table of sources: where the word lies that holds its token, or a picture's row.
pub const TOKEN_SOURCE: usize = 8;
/// The bit of a source that says what lies there: with it a picture's row, its values in half precision, and without it the
/// word of a token.
pub const PLACED_ROW: u64 = 1;

/// The bytes of a block of the matrix, the values it holds and the bytes of its lane table.
fn encoding(ggml: u32) -> Option<[usize; 3]> {
    match ggml {
        8 => Some([34, 32, 0]),
        12 => Some([144, 256, 4224]),
        14 => Some([210, 256, 0]),
        30 => Some([64, 32, 0]),
        _ => None,
    }
}

/// Whether the embedding has a program for a matrix of this type.
#[must_use]
pub fn nano_embedding_reads(ggml: u32) -> bool {
    encoding(ggml).is_some()
}

/// The launch over `rows` rows of a pass. The bytes are those of a row of the matrix, of the table of sources, of the
/// output and of the lane table, which only Q4_K has.
#[must_use]
pub fn nano_embedding_grid(ggml: u32, rows: usize, bytes: [usize; 4]) -> Option<LaunchConfig> {
    let [block, values, table] = encoding(ggml)?;
    let blocks = WIDTH / values;
    let exact = [blocks * block, rows * TOKEN_SOURCE, rows * 4 * WIDTH, table];
    (rows > 0 && bytes == exact).then_some(LaunchConfig {
        grid: [blocks as u32, u32::try_from(rows).ok()?, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Decode the embedding of every row's token into `[rows, 3072]` FP32, with the arithmetic of the products. Bind the
/// matrix, the table of sources, a [`TOKEN_SOURCE`] a row, the output, for Q4_K its lane table, and then the tokens of the
/// matrix. A number past them reads the last one, so that a pick which is no token stays inside the matrix. A row whose
/// source has [`PLACED_ROW`] takes the values that lie there instead.
/// # Errors
/// Invalid type, PTX or target.
pub fn nano_embedding(target: Target, ggml: u32) -> Result<PtxKernel, EmitError> {
    let [block, values, table] =
        encoding(ggml).ok_or(EmitError::BadOperand("invalid Nano embedding type"))?;
    let mut k = KernelBuilder::new(target, &format!("nano_embedding_{ggml}"))?;
    k.exact_block([32, 1, 1])?;
    for name in ["weights", "sources", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    if table > 0 {
        k.param("table", ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    let [w, source, y] = {
        let mut of = |name: &str| k.ld_param(name);
        [of("weights")?, of("sources")?, of("out")?]
    };
    let last = k.ld_param("tokens")?;
    let [lane, row, token, at, column_of] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("mov.u32 {at}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {column_of}, {at}, {values}, {lane};"));
    k.line(format!("mad.wide.u32 {y}, {row}, {}, {y};", 4 * WIDTH));
    k.line(format!("mad.wide.u32 {y}, {column_of}, 4, {y};"));
    k.line(format!(
        "mad.wide.u32 {source}, {row}, {TOKEN_SOURCE}, {source};"
    ));
    k.line(format!("ld.global.u64 {source}, [{source}];"));
    let (placed, is_placed) = (k.reg(RegClass::B64), k.reg(RegClass::Pred));
    k.line(format!("and.b64 {placed}, {source}, {PLACED_ROW};"));
    k.line(format!("setp.ne.u64 {is_placed}, {placed}, 0;"));
    k.line(format!("@{is_placed} bra.uni placed_row;"));
    k.line(format!("ld.global.u32 {token}, [{source}];"));
    k.line(format!("sub.u32 {last}, {last}, 1;"));
    k.line(format!("min.u32 {token}, {token}, {last};"));
    let stride = WIDTH / values * block;
    k.line(format!("mad.wide.u32 {w}, {token}, {stride}, {w};"));
    k.line(format!("mad.wide.u32 {w}, {at}, {block}, {w};"));
    match ggml {
        8 | 30 => {
            let at = column(&mut k, ggml, w, lane);
            let raw = direct_load(&mut k, ggml, w, at, 0);
            let value = direct_weight(&mut k, ggml, lane, raw);
            k.line(format!("st.global.f32 [{y}], {value};"));
        }
        12 => q4_values(&mut k, w, lane, |k, offset, value| {
            k.line(format!("st.global.f32 [{y}+{offset}], {value};"));
        }),
        _ => q6_values(&mut k, w, lane, |k, offset, value| {
            k.line(format!("st.global.f32 [{y}+{offset}], {value};"));
        }),
    }
    k.line("ret;");
    k.label("placed_row")?;
    let (half, value) = (k.reg(RegClass::B16), k.reg(RegClass::F32));
    k.line(format!("sub.u64 {source}, {source}, {PLACED_ROW};"));
    k.line(format!("mad.wide.u32 {source}, {column_of}, 2, {source};"));
    for group in 0..values / 32 {
        k.line(format!("ld.global.b16 {half}, [{source}+{}];", 64 * group));
        k.line(format!("cvt.f32.f16 {value}, {half};"));
        k.line(format!("st.global.f32 [{y}+{}], {value};", 128 * group));
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_takes_whole_rows_of_its_own_encoding() {
        for (ggml, row, table) in [(8, 3264, 0), (12, 1728, 4224), (14, 2520, 0), (30, 6144, 0)] {
            let sizes = |rows: usize| [row, 8 * rows, 12_288 * rows, table];
            for rows in [1, 32, 2048] {
                let launch = nano_embedding_grid(ggml, rows, sizes(rows)).unwrap();
                let blocks = if matches!(ggml, 8 | 30) { 96 } else { 12 };
                assert_eq!(
                    (launch.grid, launch.block),
                    ([blocks, rows as u32, 1], [32, 1, 1])
                );
                for i in 0..4 {
                    let mut wrong = sizes(rows);
                    wrong[i] += 1;
                    assert!(nano_embedding_grid(ggml, rows, wrong).is_none());
                }
            }
            assert!(nano_embedding_grid(ggml, 0, sizes(0)).is_none());
        }
        assert!(nano_embedding_grid(39, 1, [1632, 8, 12_288, 0]).is_none());
        assert!(nano_embedding(Target::Sm86, 39).is_err());
    }

    /// A picture's row is the halves that lie at its source, and the rows of tokens beside it keep the bits that they have
    /// without it.
    #[test]
    fn a_placed_row_is_the_halves_that_lie_there() {
        use crate::emitter::kernels::interpreter::{Memory, run};
        const TOKENS: usize = 3;
        for ggml in [8, 12, 14, 30] {
            let [block, values, table] = encoding(ggml).unwrap();
            let stride = WIDTH / values * block;
            let noise = |n: usize| ((n * 2_654_435_761) >> 13) as u8 & 0x3f;
            let half = |row: usize, column: usize| {
                let value = ((row * WIDTH + column) * 7919 % 4001) as f32 / 8192.0 - 0.25;
                tenta_quant::f32_to_fp16(value)
            };
            let launch = |placed: bool| {
                let mut memory = Memory::default();
                let matrix = memory.add((0..TOKENS * stride).map(noise).collect());
                let table_at = memory.add((0..table.max(8)).map(noise).collect());
                let words = [2_u32, 0, 9].map(u32::to_le_bytes);
                let words = memory.add(words.as_flattened().to_vec());
                let halves = (0..2 * WIDTH).flat_map(|n| half(n / WIDTH, n % WIDTH).to_le_bytes());
                let halves = memory.add(halves.collect());
                let picture = |row: u64| (halves + row * 2 * WIDTH as u64) | PLACED_ROW;
                let mut sources = vec![words, words + 4, words + 8];
                if placed {
                    sources.insert(1, picture(1));
                    sources.push(picture(0));
                }
                let rows = sources.len();
                let sources = sources.iter().flat_map(|at| at.to_le_bytes());
                let sources = memory.add(sources.collect());
                let out = memory.add(vec![0; rows * 4 * WIDTH]);
                let grid =
                    nano_embedding_grid(ggml, rows, [stride, 8 * rows, rows * 4 * WIDTH, table]);
                let mut args = vec![matrix, sources, out];
                args.extend((table > 0).then_some(table_at));
                args.push(TOKENS as u64);
                let kernel = nano_embedding(Target::Sm86, ggml).unwrap();
                run(&kernel, &grid.unwrap(), &args, &mut memory);
                let out = memory.bytes(out).chunks(4 * WIDTH).map(<[u8]>::to_vec);
                out.collect::<Vec<_>>()
            };
            let (text, mixed) = (launch(false), launch(true));
            let given = |row: usize| -> Vec<u8> {
                let value = |column| tenta_quant::fp16_to_f32(half(row, column));
                (0..WIDTH)
                    .flat_map(|column| value(column).to_le_bytes())
                    .collect()
            };
            assert!(text.iter().all(|row| row.iter().any(|&byte| byte != 0)));
            assert!(
                text[0] == text[2] && text[0] != text[1],
                "a number past the matrix"
            );
            let [first, picture, second, third, last] = &mixed[..] else {
                panic!("five rows")
            };
            assert!(
                [first, second, third].into_iter().eq(&text),
                "encoding {ggml}"
            );
            assert!(*picture == given(1) && *last == given(0), "encoding {ggml}");
        }
    }

    /// Rows of the matrix of [`every_word`].
    const WORD_ROWS: usize = (1_usize << 16).div_ceil(WIDTH);

    /// A BF16 matrix that holds every word of 16 bits.
    fn every_word() -> Vec<u8> {
        let words = (0..WORD_ROWS * WIDTH).map(|at| (at as u16).to_le_bytes());
        words.collect::<Vec<_>>().concat()
    }

    /// The tokens of a pass over it: its last row, its first, one past its end and then any.
    fn tokens(rows: usize) -> Vec<u32> {
        let of = |row| match row {
            0 => WORD_ROWS as u32 - 1,
            1 => 0,
            2 => u32::MAX,
            _ => ((row - 2) % WORD_ROWS) as u32,
        };
        (0..rows).map(of).collect()
    }

    /// The bits of the stored words above sixteen zeros.
    fn widened(tokens: &[u32]) -> Vec<u8> {
        let row = |&token: &u32| {
            let first = (token as usize).min(WORD_ROWS - 1) * WIDTH;
            (first..first + WIDTH).map(|at| u32::from(at as u16) << 16)
        };
        tokens
            .iter()
            .flat_map(row)
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    /// Every stored word of a BF16 matrix comes out with its own bits, numbers or not.
    #[test]
    fn a_raw_row_is_its_stored_words() {
        use crate::emitter::kernels::interpreter::{Memory, run};
        for target in [Target::Sm86, Target::Sm121a] {
            let rows = WORD_ROWS + 3;
            let tokens = tokens(rows);
            let mut memory = Memory::default();
            let matrix = memory.add(every_word());
            let ids = memory.add(tokens.iter().flat_map(|id| id.to_le_bytes()).collect());
            let sources = (0..rows as u64).flat_map(|row| (ids + 4 * row).to_le_bytes());
            let sources = memory.add(sources.collect());
            let out = memory.add(vec![0xa5; rows * 4 * WIDTH]);
            let bytes = [2 * WIDTH, TOKEN_SOURCE * rows, rows * 4 * WIDTH, 0];
            let grid = nano_embedding_grid(30, rows, bytes).unwrap();
            let kernel = nano_embedding(target, 30).unwrap();
            let args = [matrix, sources, out, WORD_ROWS as u64];
            run(&kernel, &grid, &args, &mut memory);
            assert!(memory.bytes(out) == widened(&tokens), "{target:?}");
        }
    }

    /// The same on a card, in passes of 1 to 33 rows and of a prompt's, which write nothing beside their rows.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    #[ignore = "opens card 0"]
    fn a_raw_row_is_its_stored_words_on_a_card() {
        use crate::driver::{Arg, Driver, ModuleMap};
        const GUARD: usize = 256;
        let card = Driver::load().unwrap().open(0).unwrap();
        let kernel = nano_embedding(crate::engine::target_of(&card).unwrap(), 30).unwrap();
        let modules = ModuleMap::new();
        let kernel = modules
            .load(&card, &kernel.descriptor, &kernel.image)
            .unwrap();
        let place = |bytes: &[u8]| {
            let buffer = card.alloc(bytes.len()).unwrap();
            buffer.write(bytes).unwrap();
            buffer
        };
        let matrix = place(&every_word());
        for rows in (1..=33).chain([256, 2048]) {
            let tokens = tokens(rows);
            let ids = place(
                &tokens
                    .iter()
                    .flat_map(|id| id.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            let at = ids.view(0, 4 * rows).unwrap().address();
            let sources = (0..rows as u64).flat_map(|row| (at + 4 * row).to_le_bytes());
            let sources = place(&sources.collect::<Vec<_>>());
            let bytes = rows * 4 * WIDTH;
            let all = place(&vec![0xa5; bytes + 2 * GUARD]);
            let out = all.view(GUARD, bytes).unwrap();
            let grid = [2 * WIDTH, TOKEN_SOURCE * rows, bytes, 0];
            let grid = nano_embedding_grid(30, rows, grid).unwrap();
            let args = [Arg::Ptr(&matrix), Arg::Ptr(&sources), Arg::View(&out)];
            let args = args.into_iter().chain([Arg::U32(WORD_ROWS as u32)]);
            kernel
                .launch(&grid, &args.collect::<Vec<_>>(), None)
                .unwrap();
            let mut found = vec![0; bytes + 2 * GUARD];
            all.read(&mut found).unwrap();
            let guard = [0xa5; GUARD];
            let expected = [&guard[..], &widened(&tokens), &guard].concat();
            assert!(found == expected, "{rows} rows");
        }
    }

    #[test]
    fn a_token_past_the_matrix_reads_its_last_row() {
        for target in [Target::Sm86, Target::Sm121a] {
            for ggml in [8, 12, 14, 30] {
                let kernel = nano_embedding(target, ggml).unwrap();
                let names: Vec<_> = kernel
                    .descriptor
                    .args
                    .iter()
                    .map(|a| a.name.as_str())
                    .collect();
                let table = if ggml == 12 { Some("table") } else { None };
                let expected = ["weights", "sources", "out"].into_iter().chain(table);
                assert!(names.into_iter().eq(expected.chain(["tokens"])));
                let ptx = kernel.image.text();
                let clamp = ptx.find("min.u32").unwrap();
                assert!(ptx.find("ld.global.u32").unwrap() < clamp);
                // a picture's row leaves before anything reads its source as a token's word
                assert!(
                    ptx.find("bra.uni placed_row").unwrap() < ptx.find("ld.global.u32").unwrap()
                );
                assert_eq!(ptx.matches("min.u32").count(), 1);
            }
        }
    }
}
