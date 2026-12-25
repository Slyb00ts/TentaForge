// =============================================================================
// File: tests.rs
// Description: The vision tower's places and packets without a card: matrices the products read as one lie as one, and the
//              packets of every kind of picture stay inside their buffers.
// Example: cargo test -p tenta-backend-amd --lib kernels::nemochonk::tower
// =============================================================================

use super::*;
use crate::discovery::Device;

const SHAPE: NanoTowerShape = NanoTowerShape {
    hidden: STREAM_WIDTH,
    heads: STREAM_WIDTH / HEAD_WIDTH,
    wide: 6144,
    blocks: 3,
    patch: 588,
    padded: 768,
    side: 110,
    output: ROW_WIDTH,
    epsilon: 1e-5,
    theta: 1e4,
};

/// Q, K and V lie as one matrix of three times the rows, a branch's two sides as one of twice, every block as far behind the
/// one before it, and no weight over another.
#[test]
fn matrices_that_a_product_reads_as_one_lie_as_one() {
    let layout = Layout::of(&SHAPE);
    let place = |name: &str| {
        let own = layout.named.iter().find(|own| own.0 == name);
        own.unwrap_or_else(|| panic!("no {name}")).1
    };
    let (first, stride) = layout.blocks;
    for block in 0..SHAPE.blocks {
        let far = block * stride;
        let own = |part: &str| place(&format!("v.blk.{block}.{part}.weight"));
        let whole = layout.block;
        for (joined, parts) in [
            (whole.project, vec!["attn_q", "attn_k", "attn_v"]),
            (whole.output, vec!["attn_out"]),
            (whole.branch, vec!["ffn_up", "ffn_gate"]),
            (whole.down, vec!["ffn_down"]),
        ] {
            let mut at = joined.at + far;
            for part in &parts {
                assert_eq!(own(part).at, at, "{part} of block {block}");
                assert_eq!(own(part).rows * parts.len(), joined.rows, "{part}");
                at += own(part).bytes();
            }
            assert_eq!(at, joined.at + far + joined.bytes());
        }
        assert_eq!(own("ln1").at, first + far);
        assert_eq!(own("ln1").at, whole.attention_gain + far);
        assert_eq!(own("ln2").at, whole.feed_gain + far);
    }
    let mut end = 0;
    for (name, own) in &layout.named {
        assert!(own.at >= end && own.at.is_multiple_of(PART_ALIGN), "{name}");
        end = own.at + own.bytes();
    }
    assert!(layout.turns >= end);
    assert_eq!(layout.bytes, layout.turns + SHAPE.turns().len());
    assert_eq!(weight_bytes(&SHAPE), layout.held());
}

/// The packets of pictures of every kind of side: as many parts as the engine says, every address inside one of the four
/// buffers, no more records than their tables hold, and as many patches as each program is told of.
#[test]
fn a_pictures_packets_stay_inside_their_buffers() {
    let layout = Layout::of(&SHAPE);
    let held = Held::of(&SHAPE);
    let [window, tables] = held.device();
    // buffers as far from each other as an address that leaves one shows, where no pair of an argument block's counts lies
    const FIRST: u64 = 0x71;
    let bases = [0, 1, 2, 3].map(|own| (FIRST + own) << 40);
    let sizes = [layout.held(), window, tables, held.host()];
    for grid in [
        [2, 2],
        [2, 110],
        [110, 2],
        [6, 12],
        [46, 46],
        [84, 62],
        [64, 32],
        [110, 110],
    ] {
        let script = Script::of(&SHAPE, &layout, bases, grid).expect("a script");
        assert_eq!(script.parts.len(), SHAPE.blocks + 2);
        assert!(script.exact.len() <= EXACT_BYTES, "{grid:?}");
        assert!(script.runs.len() <= RUNS * RUN_BYTES, "{grid:?}");
        assert!(script.parts.iter().flatten().count() < 4096, "{grid:?}");
        let patches = grid[0] * grid[1];
        for (kernel, groups, block) in script.parts.iter().flatten() {
            assert!(*groups > 0, "{grid:?} {kernel:?}");
            assert_eq!(block.len(), usize::from(kernel.kernarg_bytes()));
            for word in block.as_chunks::<8>().0 {
                let word = u64::from_le_bytes(*word);
                let Some(own) = (word >> 40).checked_sub(FIRST).filter(|own| *own < 4) else {
                    continue;
                };
                let own = own as usize;
                assert!(
                    word - bases[own] < sizes[own],
                    "{grid:?} {kernel:?} leaves buffer {own}"
                );
            }
        }
        let count = |kernel: NanoTowerKernel| {
            let own = script.parts.iter().flatten().filter(|own| own.0 == kernel);
            own.map(|own| own.1 as usize).sum::<usize>()
        };
        let tiles: usize = slices(patches).map(|(_, rows)| rows.div_ceil(TILE)).sum();
        assert_eq!(tiles, patches.div_ceil(TILE));
        assert_eq!(
            count(NanoTowerKernel::Turn),
            SHAPE.blocks * SHAPE.heads * tiles
        );
        assert_eq!(
            count(NanoTowerKernel::Attend),
            SHAPE.blocks * SHAPE.heads * tiles
        );
        assert_eq!(count(NanoTowerKernel::NormRows), 2 * tiles);
        assert_eq!(count(NanoTowerKernel::Norm), 2 * SHAPE.blocks * tiles);
        assert_eq!(count(NanoTowerKernel::Merge), MERGE_GROUPS * patches / CELL);
        assert_eq!(count(NanoTowerKernel::Lines), patches / CELL);
    }
}

/// The parts of a window lie behind one another for the largest picture, and what the last products write behind the
/// panels fits there.
#[test]
fn a_windows_parts_do_not_overlap() {
    let patches = SHAPE.most_patches();
    let own = Window::of(&SHAPE, patches);
    let rows = patches.next_multiple_of(TILE);
    assert!(own.planes >= own.stream + rows * STREAM_LINE);
    assert!(own.attended >= own.planes + (3 * own.plane).max(rows * STREAM_LINE));
    assert!(own.planes + patches / CELL * ROW_WIDTH * 4 <= own.attended);
    assert!(own.sums >= own.attended + rows * SHAPE.padded * 4);
    assert!(own.sums >= own.attended + rows * code_bytes(STREAM_WIDTH));
    assert!(own.codes >= own.sums + SLICE_ROWS * 2 * SHAPE.wide * 4);
    assert!(own.bytes >= own.codes + SLICE_ROWS * code_bytes(SHAPE.wide));
}

/// The operands of the probe of `kernel-forge`'s wave interpreter and what the card answered: a line a lane, the words in
/// hexadecimal, [`GIVEN`] of the one and [`ANSWER`] of the other.
const RECORDED: &str = include_str!("../../../../fixtures/nano_tower_instructions.txt");
const GIVEN: usize = 20;
const ANSWER: usize = 24;

/// The list of the probe alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Probe;

impl RunnerProgram for Probe {
    const CODE_BYTES: u64 = Self::MODULE_BYTES;
    const MODULE_BYTES: u64 = 64 * 1024;
    const KERNARG_SLOT: usize = 128;
    fn all() -> &'static [Self] {
        &[Self]
    }
    fn index(self) -> usize {
        0
    }
    fn threads(self) -> u16 {
        NanoTowerKernel::Probe.threads()
    }
    fn kernarg_bytes(self) -> u16 {
        NanoTowerKernel::Probe.kernarg_bytes()
    }
    fn group_segment(self) -> u32 {
        0
    }
    fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        NanoTowerKernel::Probe.build(emitter)
    }
}

/// **The card answers the recorded words**, to which `kernel-forge`'s interpreter of the tower's programs is held
/// (`kernels::nano_tower::instructions`). The lines it prints are the fixture's.
#[test]
#[ignore = "opens /dev/kfd: one R9700, under the card's lock"]
fn the_card_answers_the_words_the_interpreter_is_held_to() {
    let word = |text: &str| u32::from_str_radix(text, 16).expect("a word");
    let recorded: Vec<Vec<u32>> = RECORDED
        .lines()
        .map(|line| line.split_whitespace().map(word).collect())
        .collect();
    let lanes = recorded.len();
    let bytes = |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let context = NativeContext::open(Device::First).expect("a card");
    let mut runner = WhisperRunner::<Probe>::open(&context).expect("its queue");
    let room = |bytes: usize| {
        let bytes = bytes.next_multiple_of(PAGE_BYTES as usize) as u64;
        MemoryBuffer::allocate(&context, bytes, MemoryKind::HostData).expect("a buffer")
    };
    let (mut given, mut answer) = (room(lanes * GIVEN * 4), room(lanes * ANSWER * 4));
    for (lane, words) in recorded.iter().enumerate() {
        given
            .write(lane * GIVEN * 4, &bytes(&words[..GIVEN]))
            .expect("its operands");
    }
    answer.zero().expect("no answer before");
    let mut block = [0; 64];
    block[..8].copy_from_slice(&given.va().to_le_bytes());
    block[8..16].copy_from_slice(&answer.va().to_le_bytes());
    runner
        .push(Probe, lanes as u32 / 32, &block)
        .expect("one dispatch");
    runner.flush().expect("its end");
    let mut raw = vec![0; lanes * ANSWER * 4];
    answer.read(0, &mut raw).expect("the answer");
    let own: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect();
    let line = |words: &[u32]| -> String {
        let words: Vec<String> = words.iter().map(|word| format!("{word:08x}")).collect();
        words.join(" ")
    };
    for (words, own) in recorded.iter().zip(own.chunks(ANSWER)) {
        println!("lane {} {}", line(&words[..GIVEN]), line(own));
    }
    for (lane, (words, own)) in recorded.iter().zip(own.chunks(ANSWER)).enumerate() {
        assert_eq!(line(&words[GIVEN..]), line(own), "lane {lane}");
    }
}
