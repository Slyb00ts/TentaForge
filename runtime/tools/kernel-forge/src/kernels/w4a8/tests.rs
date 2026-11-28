// =============================================================================
// File: tests.rs
// Description: The W4A8 gfx1201 programs run on the wave interpreter against `tenta-w4a8`'s definition: the quantizer over hostile and random blocks, the SiLU over the golden values and every edge, the down program over every golden product case, the gate-and-up and down pair over the golden experts and random experts of several slots and row counts (a row alone and in passes of any width), and the combine against the amendment's §8.1-8.2.
// Example: cargo test -p tenta-kernel-forge w4a8
// =============================================================================

//! **What the interpreter proves and what it does not.** The interpreter runs the programs'
//! instructions with the host's IEEE binary32 arithmetic (subnormals kept), the integer dot product
//! exactly, and the IEEE division idiom by its correctly rounded result; so a program that passes
//! here computes the definition's values in the definition's order with the right registers,
//! addresses, lanes, pieces and passes. The card's own arithmetic (the division idiom, `v_ldexp_f32`
//! at a subnormal, a NaN's bits) is the card tests' to prove (`tenta-backend-amd`,
//! `kernels::w4a8_device_tests`).

use super::super::wave::Grid;
use super::*;
use tenta_w4a8::{definition, fixture, pack_plane, plane_bytes};

/// A flat memory the interpreter addresses from zero: the kernel arguments at 0, then regions.
struct Memory {
    bytes: Vec<u8>,
}

impl Memory {
    fn new() -> Memory {
        Memory {
            bytes: vec![0; 1024],
        }
    }

    /// `data` in a region of its own (256-aligned, with 256 bytes of slack after it), its address.
    fn put(&mut self, data: &[u8]) -> u64 {
        let at = self.bytes.len().next_multiple_of(256);
        self.bytes.resize(at + data.len() + 256, 0);
        self.bytes[at..at + data.len()].copy_from_slice(data);
        at as u64
    }

    fn zeros(&mut self, len: usize) -> u64 {
        self.put(&vec![0; len])
    }
}

fn le_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn le_u32(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(memory: &[u8], at: u64, count: usize) -> Vec<f32> {
    let at = at as usize;
    memory[at..at + 4 * count]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn codes_bytes(codes: &[i8]) -> Vec<u8> {
    codes.iter().map(|c| *c as u8).collect()
}

/// The kernel arguments: `(offset, bytes)` pairs into the first 64 bytes.
fn kernarg(memory: &mut [u8], words: &[(usize, &[u8])]) {
    memory[..WMMA_KERNARG_BYTES].fill(0);
    for (at, data) in words {
        memory[*at..*at + data.len()].copy_from_slice(data);
    }
}

fn magic(divisor: u32) -> u32 {
    u32::MAX / divisor
}

/// Runs the quantizer on `values` (rows contiguous): its codes and scales.
fn quantize_on_interpreter(values: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let blocks = values.len() / 32;
    let mut memory = Memory::new();
    let input = memory.put(&le_f32(values));
    let codes = memory.zeros(values.len());
    let scales = memory.zeros(blocks * 4);
    kernarg(
        &mut memory.bytes,
        &[
            (0, &input.to_le_bytes()),
            (8, &codes.to_le_bytes()),
            (16, &scales.to_le_bytes()),
            (24, &(blocks as u32).to_le_bytes()),
        ],
    );
    let mut grid = Grid::new(memory.bytes);
    grid.dispatch(
        &quantize(),
        ELEMENT_THREADS,
        blocks.div_ceil(ELEMENT_THREADS) as u32,
        0,
    );
    let at = codes as usize;
    (
        grid.memory[at..at + values.len()]
            .iter()
            .map(|b| *b as i8)
            .collect(),
        read_f32(&grid.memory, scales, blocks),
    )
}

/// A SplitMix64 stream of test inputs.
fn stream(seed: u64) -> fixture::SplitMix64 {
    fixture::SplitMix64(seed)
}

/// Blocks the definition names: NaN, infinities, zeros, `2^-100` and its neighbours, subnormals,
/// ties of the rounding, the largest finite value.
fn hostile_values() -> Vec<f32> {
    let mut s = stream(0x5eed_0001);
    let mut blocks: Vec<[f32; 32]> = Vec::new();
    let random = |scale: f32, s: &mut fixture::SplitMix64| -> [f32; 32] {
        std::array::from_fn(|_| s.unit_signed() * scale)
    };
    for scale in [1.0, 1e-30, 1e30, 3.4e38, 1e-38] {
        blocks.push(random(scale, &mut s));
    }
    for special in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0xffc0_0001),
    ] {
        let mut b = random(1.0, &mut s);
        b[(s.next_word() % 32) as usize] = special;
        blocks.push(b);
    }
    blocks.push([0.0; 32]);
    blocks.push([-0.0; 32]);
    for bits in [
        0x0d80_0000_u32,
        0x0d7f_ffff,
        0x0d80_0001,
        0x0000_0001,
        0x007f_ffff,
    ] {
        let mut b = [0.0_f32; 32];
        b[3] = f32::from_bits(bits);
        b[17] = -f32::from_bits(bits) / 2.0;
        blocks.push(b);
    }
    // ties: v = m · (k + 1/2) / 127
    let mut ties = [0.0_f32; 32];
    for (k, v) in ties.iter_mut().enumerate() {
        *v = (k as f32 - 16.0 + 0.5) * 2.0 / 127.0;
    }
    ties[0] = 2.0;
    blocks.push(ties);
    blocks.push([f32::MAX; 32]);
    blocks.into_iter().flatten().collect()
}

#[test]
fn the_quantizer_answers_the_definition() {
    let mut values = hostile_values();
    for case in fixture::cases(fixture::V1) {
        if let Some(q) = case.quantized() {
            values.extend(&q.values);
        }
    }
    let mut s = stream(7);
    values.extend((0..32 * 300).map(|_| s.unit_signed() * 3.0));
    let (codes, scales) = quantize_on_interpreter(&values);
    let (want_codes, want_scales) = definition::q8b32_vec(&values).unwrap();
    for block in 0..values.len() / 32 {
        assert_eq!(
            (&codes[32 * block..32 * block + 32], scales[block].to_bits()),
            (
                &want_codes[32 * block..32 * block + 32],
                want_scales[block].to_bits()
            ),
            "block {block}"
        );
    }
}

fn silu_on_interpreter(values: &[f32]) -> Vec<f32> {
    let mut memory = Memory::new();
    let input = memory.put(&le_f32(values));
    let output = memory.zeros(values.len() * 4);
    kernarg(
        &mut memory.bytes,
        &[
            (0, &output.to_le_bytes()),
            (8, &input.to_le_bytes()),
            (16, &(values.len() as u32).to_le_bytes()),
        ],
    );
    let mut grid = Grid::new(memory.bytes);
    grid.dispatch(
        &silu_values(),
        ELEMENT_THREADS,
        values.len().div_ceil(ELEMENT_THREADS) as u32,
        0,
    );
    read_f32(&grid.memory, output, values.len())
}

#[test]
fn the_silu_answers_the_definition() {
    let mut values = Vec::new();
    for case in fixture::cases(fixture::V1) {
        if let Some((g, _)) = case.silu() {
            values.extend(g);
        }
    }
    for edge in [
        0.0_f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0xffc0_0001),
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MAX,
        f32::MIN,
        // t = 128 and t = -32 and their neighbours
        128.0 / f32::from_bits(0xbfb8_aa3b),
        -32.0 / f32::from_bits(0xbfb8_aa3b),
        2f32.powi(-30),
        -2f32.powi(-30),
    ] {
        for step in -3_i32..=3 {
            values.push(f32::from_bits(edge.to_bits().wrapping_add_signed(step)));
        }
    }
    let mut word = 0x0000_1234_u32;
    while let Some(next) = word.checked_add(0x0001_3579) {
        values.push(f32::from_bits(next));
        word = next;
    }
    let got = silu_on_interpreter(&values);
    for (g, out) in values.iter().zip(&got) {
        assert_eq!(
            out.to_bits(),
            definition::silu(*g).to_bits(),
            "silu({:#010x})",
            g.to_bits()
        );
    }
}

/// A canonical plane: one E2M1 code a byte, one E8M0 byte a block.
type CanonicalPlane = (Vec<u8>, Vec<u8>);

/// One expert slot of a run: its unit (both planes packed) and its rows' activation indices.
struct Slot {
    gate_up: (Vec<u8>, Vec<u8>),
    down: (Vec<u8>, Vec<u8>),
    rows: Vec<usize>,
}

/// The gate-and-up and down programs over `slots`, the activations `x` (row `r`'s `Q8B32(x)`):
/// every pair's `a` codes and scales and its `y`, in pair order.
fn experts_on_interpreter(
    h: usize,
    i: usize,
    slots: &[Slot],
    x: &[(Vec<i8>, Vec<f32>)],
) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    experts_on(h, i, slots, x, false)
}

/// [`experts_on_interpreter`] on the vector programs or the matrix-unit ones.
fn experts_on(
    h: usize,
    i: usize,
    slots: &[Slot],
    x: &[(Vec<i8>, Vec<f32>)],
    wmma: bool,
) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    experts_tiled(h, i, slots, x, if wmma { 4 } else { 0 })
}

/// [`experts_on`] by token tiles: 0 the vector programs, 4 the prefill matrix programs, 1 the
/// one-tile matrix programs.
fn experts_tiled(
    h: usize,
    i: usize,
    slots: &[Slot],
    x: &[(Vec<i8>, Vec<f32>)],
    tiles: usize,
) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let wmma = tiles > 0;
    let mut memory = Memory::new();
    let gate_up_bytes = plane_bytes(2 * i, h).unwrap();
    let down_bytes = plane_bytes(h, i).unwrap();
    let mut table = Vec::new();
    let mut rows = Vec::new();
    // the pairs each slot's rows are: dense for the vector programs, a slot's first a multiple of
    // 64 for the matrix ones (the operand layout's tiles)
    let mut pairs_of: Vec<Vec<usize>> = Vec::new();
    for slot in slots {
        let mut unit = vec![0_u8; gate_up_bytes + down_bytes];
        pack_plane(
            &slot.gate_up.0,
            &slot.gate_up.1,
            2 * i,
            h,
            &mut unit[..gate_up_bytes],
        )
        .unwrap();
        pack_plane(&slot.down.0, &slot.down.1, h, i, &mut unit[gate_up_bytes..]).unwrap();
        let address = memory.put(&unit);
        let first = rows.len();
        table.extend(address.to_le_bytes());
        table.extend((first as u32).to_le_bytes());
        table.extend((slot.rows.len() as u32).to_le_bytes());
        rows.extend(slot.rows.iter().map(|r| *r as u32));
        pairs_of.push((first..first + slot.rows.len()).collect());
        if wmma {
            rows.resize(rows.len().next_multiple_of(16 * tiles), 0);
        }
    }
    let pairs = rows.len().next_multiple_of(TILE_PAIRS);
    rows.resize(pairs + ROWS_PER_PASS, 0);
    let table_at = memory.put(&table);
    let rows_at = memory.put(&le_u32(&rows));
    let xq: Vec<u8> = x.iter().flat_map(|(q, _)| codes_bytes(q)).collect();
    let xd: Vec<f32> = x.iter().flat_map(|(_, d)| d.iter().copied()).collect();
    let xq_at = memory.put(&xq);
    let xd_at = memory.put(&le_f32(&xd));
    let xt_at = memory.zeros(pairs * h);
    let dt_at = memory.zeros(pairs * h / 8);
    let aq_at = memory.zeros(pairs * i);
    let ad_at = memory.zeros(pairs * i / 8);
    let y_at = memory.zeros(pairs * h * 4);
    let groups = (i / 32) as u32;
    let passes = slots
        .iter()
        .map(|slot| slot.rows.len().div_ceil(16 * tiles.max(1)))
        .max()
        .unwrap_or(1) as u32;
    let (gate_up_program, down_program) = if tiles == 1 {
        (gate_up_wmma16(), down_wmma16())
    } else {
        (gate_up_wmma(), down_wmma())
    };
    let mut grid = Grid::new(memory.bytes);
    grid.stale = 0xdead_beef;
    if wmma {
        let blocks = (h / 32) as u32;
        let threads = pairs as u32 * blocks;
        kernarg(
            &mut grid.memory,
            &[
                (0x00, &rows_at.to_le_bytes()),
                (0x08, &xq_at.to_le_bytes()),
                (0x10, &xd_at.to_le_bytes()),
                (0x18, &xt_at.to_le_bytes()),
                (0x20, &dt_at.to_le_bytes()),
                (0x28, &(h as u32).to_le_bytes()),
                (0x2c, &blocks.to_le_bytes()),
                (0x30, &magic(blocks).to_le_bytes()),
                (0x34, &threads.to_le_bytes()),
            ],
        );
        grid.dispatch(
            &tile_x(),
            ELEMENT_THREADS,
            threads.div_ceil(ELEMENT_THREADS as u32),
            0,
        );
        let both = groups * passes;
        kernarg(
            &mut grid.memory,
            &[
                (0x00, &table_at.to_le_bytes()),
                (0x10, &xt_at.to_le_bytes()),
                (0x18, &dt_at.to_le_bytes()),
                (0x20, &aq_at.to_le_bytes()),
                (0x28, &ad_at.to_le_bytes()),
                (0x30, &(h as u32).to_le_bytes()),
                (0x34, &(i as u32).to_le_bytes()),
                (0x38, &groups.to_le_bytes()),
                (0x3c, &magic(groups).to_le_bytes()),
                (0x40, &both.to_le_bytes()),
                (0x44, &magic(both).to_le_bytes()),
            ],
        );
        grid.dispatch(
            &gate_up_program,
            GATE_UP_WMMA_THREADS,
            slots.len() as u32 * both,
            0,
        );
        let row_blocks = h.div_ceil(128) as u32;
        let both = row_blocks * passes;
        kernarg(
            &mut grid.memory,
            &[
                (0x00, &table_at.to_le_bytes()),
                (0x08, &(gate_up_bytes as u64).to_le_bytes()),
                (0x10, &aq_at.to_le_bytes()),
                (0x18, &ad_at.to_le_bytes()),
                (0x20, &y_at.to_le_bytes()),
                (0x30, &(h as u32).to_le_bytes()),
                (0x34, &(i as u32).to_le_bytes()),
                (0x38, &row_blocks.to_le_bytes()),
                (0x3c, &magic(row_blocks).to_le_bytes()),
                (0x40, &both.to_le_bytes()),
                (0x44, &magic(both).to_le_bytes()),
            ],
        );
        grid.dispatch(
            &down_program,
            DOWN_WMMA_THREADS,
            slots.len() as u32 * both,
            0,
        );
    } else {
        kernarg(
            &mut grid.memory,
            &[
                (0x00, &table_at.to_le_bytes()),
                (0x08, &rows_at.to_le_bytes()),
                (0x10, &xq_at.to_le_bytes()),
                (0x18, &xd_at.to_le_bytes()),
                (0x20, &aq_at.to_le_bytes()),
                (0x28, &ad_at.to_le_bytes()),
                (0x30, &(h as u32).to_le_bytes()),
                (0x34, &(i as u32).to_le_bytes()),
                (0x38, &groups.to_le_bytes()),
                (0x3c, &magic(groups).to_le_bytes()),
            ],
        );
        grid.dispatch(&gate_up(), PRODUCT_THREADS, slots.len() as u32 * groups, 0);
        let row_blocks = h.div_ceil(32) as u32;
        kernarg(
            &mut grid.memory,
            &[
                (0x00, &table_at.to_le_bytes()),
                (0x08, &(gate_up_bytes as u64).to_le_bytes()),
                (0x10, &aq_at.to_le_bytes()),
                (0x18, &ad_at.to_le_bytes()),
                (0x20, &y_at.to_le_bytes()),
                (0x30, &(h as u32).to_le_bytes()),
                (0x34, &(i as u32).to_le_bytes()),
                (0x38, &row_blocks.to_le_bytes()),
                (0x3c, &magic(row_blocks).to_le_bytes()),
            ],
        );
        grid.dispatch(&down(), PRODUCT_THREADS, slots.len() as u32 * row_blocks, 0);
    }
    let codes: Vec<i8> = grid.memory[aq_at as usize..aq_at as usize + pairs * i]
        .iter()
        .map(|b| *b as i8)
        .collect();
    let scales = read_f32(&grid.memory, ad_at, pairs * i / 32);
    let y = read_f32(&grid.memory, y_at, pairs * h);
    // every slot row's answer in table order, `a` read back from the layout it was written in
    let blocks = i / 32;
    let (mut out_codes, mut out_scales, mut out_y) = (Vec::new(), Vec::new(), Vec::new());
    for pair in pairs_of.into_iter().flatten() {
        for b in 0..blocks {
            if wmma {
                let (t, n) = (pair / 64, pair % 64);
                let (tt, row) = (n / 16, n % 16);
                for k in 0..32 {
                    let (step, half, byte) = (k / 16, (k % 16) / 8, k % 8);
                    out_codes.push(
                        codes[((t * blocks + b) * 32 + 16 * half + row) * 64
                            + 16 * tt
                            + 8 * step
                            + byte],
                    );
                }
                out_scales.push(scales[((t * blocks + b) * 16 + row) * 4 + tt]);
            } else {
                out_codes.extend(&codes[pair * i + 32 * b..pair * i + 32 * b + 32]);
                out_scales.push(scales[pair * blocks + b]);
            }
        }
        out_y.extend(&y[pair * h..(pair + 1) * h]);
    }
    (out_codes, out_scales, out_y)
}

/// The definition's `a` (as `Q8B32`) and `y` of one row.
fn expert_definition(
    i: usize,
    gate_up: &(Vec<u8>, Vec<u8>),
    down: &(Vec<u8>, Vec<u8>),
    x: &(Vec<i8>, Vec<f32>),
) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let h = x.0.len();
    let gu = definition::product(&gate_up.0, &gate_up.1, 2 * i, &x.0, &x.1).unwrap();
    let a: Vec<f32> = gu[..i]
        .iter()
        .zip(&gu[i..])
        .map(|(g, u)| definition::gated(*g, *u))
        .collect();
    let (qa, da) = definition::q8b32_vec(&a).unwrap();
    let y = definition::product(&down.0, &down.1, h, &qa, &da).unwrap();
    (qa, da, y)
}

/// A random expert: codes uniform, scales in `121..=128` (and, where `hostile`, every E8M0 byte but
/// 255 somewhere).
fn random_planes(
    h: usize,
    i: usize,
    s: &mut fixture::SplitMix64,
    hostile: bool,
) -> (CanonicalPlane, CanonicalPlane) {
    let mut plane = |rows: usize, columns: usize| {
        let codes = (0..rows * columns)
            .map(|_| (s.next_word() >> 60) as u8)
            .collect();
        let e8m0 = (0..rows * columns / 32)
            .map(|at| {
                if hostile {
                    (at % 255) as u8
                } else {
                    121 + (s.next_word() >> 61) as u8
                }
            })
            .collect();
        (codes, e8m0)
    };
    (plane(2 * i, h), plane(h, i))
}

fn check_experts(h: usize, i: usize, slots: &[Slot], x: &[(Vec<i8>, Vec<f32>)], what: &str) {
    check_experts_on(h, i, slots, x, what, false);
}

fn check_experts_on(
    h: usize,
    i: usize,
    slots: &[Slot],
    x: &[(Vec<i8>, Vec<f32>)],
    what: &str,
    wmma: bool,
) {
    let (aq, ad, y) = experts_on(h, i, slots, x, wmma);
    let mut pair = 0;
    for (s, slot) in slots.iter().enumerate() {
        for row in &slot.rows {
            let (qa, da, want) = expert_definition(i, &slot.gate_up, &slot.down, &x[*row]);
            assert_eq!(
                &aq[pair * i..(pair + 1) * i],
                &qa[..],
                "{what}: slot {s} pair {pair} a codes"
            );
            assert_eq!(
                bits(&ad[pair * i / 32..(pair + 1) * i / 32]),
                bits(&da),
                "{what}: slot {s} pair {pair} a scales"
            );
            assert_eq!(
                bits(&y[pair * h..(pair + 1) * h]),
                bits(&want),
                "{what}: slot {s} pair {pair} y"
            );
            pair += 1;
        }
    }
}

#[test]
fn the_golden_experts_answer_their_lines() {
    for case in fixture::cases(fixture::V1) {
        let Some(e) = case.expert() else {
            continue;
        };
        if e.hidden > 256 {
            continue; // the Flash-Next generated case runs below, at full size
        }
        let slot = Slot {
            gate_up: e.gate_up.clone(),
            down: e.down.clone(),
            rows: (0..e.x.len()).collect(),
        };
        let (_, _, y) = experts_on_interpreter(e.hidden, e.intermediate, &[slot], &e.x);
        assert_eq!(bits(&y), bits(&e.y), "golden expert {}", case.name());
    }
}

#[test]
fn the_flash_next_golden_expert_answers_its_digest() {
    let case = fixture::cases(fixture::V1)
        .into_iter()
        .find(|c| c.kind() == "generated")
        .unwrap();
    let e = case
        .expert()
        .expect("the generated case reads and is the definition's");
    let slot = Slot {
        gate_up: e.gate_up.clone(),
        down: e.down.clone(),
        rows: (0..e.x.len()).collect(),
    };
    let (_, _, y) = experts_on_interpreter(e.hidden, e.intermediate, &[slot], &e.x);
    assert_eq!(fixture::fnv64(&y), fixture::fnv64(&e.y));
    assert_eq!(bits(&y), bits(&e.y));
}

/// Several slots in one dispatch, each with its own row count (one, two, a whole pass, a pass and
/// one), rows named out of order and shared between slots; and every row alone.
#[test]
fn random_experts_of_several_slots_answer_the_definition_alone_and_together() {
    let (h, i) = (128, 64);
    let mut s = stream(0x00f3_a000);
    let x: Vec<(Vec<i8>, Vec<f32>)> = (0..20)
        .map(|r| {
            let scale = [1.0, 1e-3, 40.0, 1e-35][r % 4];
            let v: Vec<f32> = (0..h).map(|_| s.unit_signed() * scale).collect();
            definition::q8b32_vec(&v).unwrap()
        })
        .collect();
    let counts = [1_usize, 2, 16, 17, 3];
    let slots: Vec<Slot> = counts
        .iter()
        .enumerate()
        .map(|(k, count)| {
            let (gate_up, down) = random_planes(h, i, &mut s, k == 4);
            let rows = (0..*count).map(|r| (r * 7 + k * 3) % x.len()).collect();
            Slot {
                gate_up,
                down,
                rows,
            }
        })
        .collect();
    check_experts(h, i, &slots, &x, "together");
    for (k, slot) in slots.iter().enumerate() {
        for row in &slot.rows {
            let alone = Slot {
                gate_up: slot.gate_up.clone(),
                down: slot.down.clone(),
                rows: vec![*row],
            };
            check_experts(h, i, &[alone], &x, &format!("slot {k} row {row} alone"));
        }
    }
}

/// Every golden product case of both fixtures through the down program as a plain product.
#[test]
fn the_down_program_answers_every_golden_product() {
    for fixture_text in [fixture::V1, fixture::V2] {
        for case in fixture::cases(fixture_text) {
            let Some(p) = case.product() else {
                continue;
            };
            let mut memory = Memory::new();
            let mut plane = vec![0_u8; plane_bytes(p.rows, p.columns).unwrap()];
            pack_plane(&p.codes, &p.e8m0, p.rows, p.columns, &mut plane).unwrap();
            let plane_at = memory.put(&plane);
            let mut table = Vec::new();
            table.extend(plane_at.to_le_bytes());
            table.extend(0_u32.to_le_bytes());
            table.extend((p.acts.len() as u32).to_le_bytes());
            let table_at = memory.put(&table);
            let q: Vec<u8> = p.acts.iter().flat_map(|(q, _, _)| codes_bytes(q)).collect();
            let d: Vec<f32> = p
                .acts
                .iter()
                .flat_map(|(_, d, _)| d.iter().copied())
                .collect();
            let q_at = memory.put(&q);
            let d_at = memory.put(&le_f32(&d));
            let y_at = memory.zeros(p.acts.len() * p.rows * 4);
            let row_blocks = p.rows.div_ceil(32) as u32;
            kernarg(
                &mut memory.bytes,
                &[
                    (0x00, &table_at.to_le_bytes()),
                    (0x10, &q_at.to_le_bytes()),
                    (0x18, &d_at.to_le_bytes()),
                    (0x20, &y_at.to_le_bytes()),
                    (0x30, &(p.rows as u32).to_le_bytes()),
                    (0x34, &(p.columns as u32).to_le_bytes()),
                    (0x38, &row_blocks.to_le_bytes()),
                    (0x3c, &magic(row_blocks).to_le_bytes()),
                ],
            );
            let mut grid = Grid::new(memory.bytes);
            grid.dispatch(&down(), PRODUCT_THREADS, row_blocks, 0);
            let y = read_f32(&grid.memory, y_at, p.acts.len() * p.rows);
            for (n, (_, _, want)) in p.acts.iter().enumerate() {
                assert_eq!(
                    bits(&y[n * p.rows..(n + 1) * p.rows]),
                    bits(want),
                    "product {} activation {n}",
                    case.name()
                );
            }
        }
    }
}

/// §8.1-8.2 on the host: `A` over the given pairs in order, then the shared term.
fn combine_definition(
    y: &[f32],
    h: usize,
    pairs: &[usize],
    weights: &[f32],
    shared: Option<(f32, &[f32])>,
) -> Vec<f32> {
    (0..h)
        .map(|c| {
            let mut a = 0.0_f32;
            for (p, w) in pairs.iter().zip(weights) {
                a += w * y[p * h + c];
            }
            if let Some((g, row)) = shared {
                a += g * row[c];
            }
            definition::canonical(a)
        })
        .collect()
}

#[test]
fn the_combine_answers_the_amendment() {
    let h = 320;
    let mut s = stream(0xc0b1_0e00);
    let pairs_total = 40;
    let mut y: Vec<f32> = (0..pairs_total * h)
        .map(|_| s.unit_signed() * 8.0)
        .collect();
    y[5 * h + 7] = f32::NAN;
    y[6 * h + 9] = f32::INFINITY;
    y[7 * h + 9] = f32::NEG_INFINITY;
    let rows = 4;
    let counts = [10_usize, 1, 15, 0];
    let mut routes = vec![0_u32; rows * 16];
    let mut weights = vec![0.0_f32; rows * 16];
    let shared: Vec<f32> = (0..rows * h).map(|_| s.unit_signed()).collect();
    let mut expected = Vec::new();
    for r in 0..rows {
        routes[r * 16] = counts[r] as u32;
        weights[r * 16] = s.unit_signed() + 1.0;
        let pairs: Vec<usize> = (0..counts[r])
            .map(|k| (r * 11 + k * 3) % pairs_total)
            .collect();
        let w: Vec<f32> = (0..counts[r]).map(|_| s.unit_signed().abs()).collect();
        for k in 0..counts[r] {
            routes[r * 16 + 1 + k] = pairs[k] as u32;
            weights[r * 16 + 1 + k] = w[k];
        }
        expected.extend(combine_definition(
            &y,
            h,
            &pairs,
            &w,
            Some((weights[r * 16], &shared[r * h..(r + 1) * h])),
        ));
    }
    let mut memory = Memory::new();
    let y_at = memory.put(&le_f32(&y));
    let routes_at = memory.put(&le_u32(&routes));
    let weights_at = memory.put(&le_f32(&weights));
    let shared_at = memory.put(&le_f32(&shared));
    let out_at = memory.zeros(rows * h * 4);
    let column_groups = h.div_ceil(ELEMENT_THREADS) as u32;
    kernarg(
        &mut memory.bytes,
        &[
            (0x00, &out_at.to_le_bytes()),
            (0x08, &y_at.to_le_bytes()),
            (0x10, &routes_at.to_le_bytes()),
            (0x18, &weights_at.to_le_bytes()),
            (0x20, &shared_at.to_le_bytes()),
            (0x28, &(h as u32).to_le_bytes()),
            (0x2c, &column_groups.to_le_bytes()),
            (0x30, &magic(column_groups).to_le_bytes()),
        ],
    );
    let mut grid = Grid::new(memory.bytes);
    grid.dispatch(&combine(), ELEMENT_THREADS, rows as u32 * column_groups, 0);
    let got = read_f32(&grid.memory, out_at, rows * h);
    assert_eq!(bits(&got), bits(&expected));
}

/// Every program fits the emitter's code object (32 KiB) with room to spare, and names no vector
/// register past what its module declares (checked by `--check` against `object.rs`).
#[test]
fn every_program_is_small_enough_for_one_code_object() {
    for (name, text) in [
        ("quantize", quantize()),
        ("gate_up", gate_up()),
        ("down", down()),
        ("silu", silu_values()),
        ("combine", combine()),
        ("gate_up_wmma", gate_up_wmma()),
        ("down_wmma", down_wmma()),
        ("gate_up_wmma16", gate_up_wmma16()),
        ("down_wmma16", down_wmma16()),
        ("tile_x", tile_x()),
    ] {
        let instructions = text
            .lines()
            .filter(|l| {
                let t = l.trim();
                !t.is_empty() && !t.starts_with("//") && !t.ends_with(':') && !t.starts_with('.')
            })
            .count();
        // at most twelve bytes an instruction
        assert!(
            instructions * 12 < 32_768,
            "{name}: {instructions} instructions"
        );
    }
}

/// **The matrix-unit programs answer the vector programs' bits** (the kernel chosen by row count,
/// admitted by this equality): the same slots of 1, 2, 16, 17, 33 and 3 rows, an E8M0 byte of every
/// value in one unit, through both pairs of programs, every `a` and `y` the definition's.
#[test]
fn the_matrix_unit_programs_answer_the_definition_at_every_row_count() {
    let (h, i) = (160, 64);
    let mut s = stream(0x00f3_a0f0);
    let x: Vec<(Vec<i8>, Vec<f32>)> = (0..40)
        .map(|r| {
            let scale = [1.0, 1e-3, 40.0, 1e-35][r % 4];
            let v: Vec<f32> = (0..h).map(|_| s.unit_signed() * scale).collect();
            definition::q8b32_vec(&v).unwrap()
        })
        .collect();
    let counts = [1_usize, 2, 16, 17, 33, 3];
    let slots: Vec<Slot> = counts
        .iter()
        .enumerate()
        .map(|(k, count)| {
            let (gate_up, down) = random_planes(h, i, &mut s, k == 2);
            let rows = (0..*count).map(|r| (r * 7 + k * 3) % x.len()).collect();
            Slot {
                gate_up,
                down,
                rows,
            }
        })
        .collect();
    check_experts_on(h, i, &slots, &x, "matrix unit", true);
    let vector = experts_on(h, i, &slots, &x, false);
    let matrix = experts_on(h, i, &slots, &x, true);
    let one_tile = experts_tiled(h, i, &slots, &x, 1);
    assert_eq!(bits(&vector.2), bits(&matrix.2));
    assert_eq!(
        bits(&vector.2),
        bits(&one_tile.2),
        "the one-tile matrix programs"
    );
    assert_eq!(vector.0, one_tile.0, "the one-tile matrix programs' a");
}

#[test]
fn the_matrix_unit_programs_answer_the_golden_experts() {
    for case in fixture::cases(fixture::V1) {
        let Some(e) = case.expert() else {
            continue;
        };
        let slot = Slot {
            gate_up: e.gate_up.clone(),
            down: e.down.clone(),
            rows: (0..e.x.len()).collect(),
        };
        let (_, _, y) = experts_on(e.hidden, e.intermediate, &[slot], &e.x, true);
        assert_eq!(
            bits(&y),
            bits(&e.y),
            "golden expert {} on the matrix unit",
            case.name()
        );
    }
}
