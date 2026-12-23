// =============================================================================
// File: tests.rs
// Description: The route program of a Nano decode row as text, and on a card against the host's route and packets.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::route
// =============================================================================

use super::*;

#[test]
fn the_program_builds_and_joins_its_lanes() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        let kernel = nano_route(target).unwrap();
        let bounds = kernel.descriptor.bounds;
        assert_eq!(bounds.max_local_bytes, 0);
        assert_eq!(bounds.static_shared_bytes, 2768);
        assert_eq!(kernel.image.text().matches("bar.sync 0;").count(), 2);
        assert_eq!(kernel.image.text().matches("bar.red.and.pred").count(), 1);
        // Eight loads of a warp's own keys, then forty of the best ten of every warp.
        assert_eq!(kernel.image.text().matches("ld.shared.v4.u32").count(), 48);
    }
    assert_eq!(
        [ROUTE_PACKET, ROUTE_SCORES, ROUTE_GATES, ROUTE_BIAS],
        [3392, 5120, 80, 2048]
    );
}

/// The launches do not depend on the picks, so they are those that a host's choice of any ten experts gets.
#[test]
fn the_launches_are_those_of_any_choice() {
    let target = Target::Sm121a;
    let [up, down] = [4096 * 24, 768 * 128].map(|blocks| 34 * blocks * u64::from(EXPERTS));
    let (strides, launches) =
        nano_expert_launches([((target, 8), up), ((target, 8), down)]).unwrap();
    assert_eq!(strides, [up, down].map(|bytes| bytes / 512));
    let ids = [511, 3, 77, 200, 0, 9, 450, 31, 32, 256];
    let mut packet = [0; ROUTE_PACKET];
    let (above, below) = packet.split_at_mut(DOWN_AT as usize);
    let activated = 40 * INNER as usize;
    let host = [
        pack_experts((target, 8), LATENT, up, &ids, &[0.; 768], activated, above),
        down_descriptors((target, 8), down, &ids, activated, 30_720, below),
    ];
    assert_eq!(host.map(Option::unwrap), launches);
    assert!(nano_expert_launches([((target, 8), up + 1), ((target, 8), down)]).is_none());
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::*;
    use crate::driver::{Arg, Driver, ModuleMap};
    use tenta_schedule::nemochonk::expert_route;

    const ROWS: usize = 400;

    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn row(&mut self, count: usize, range: f32) -> Vec<f32> {
            let mut value = || (self.next() >> 40) as f32 / (1 << 23) as f32 - 1.;
            (0..count).map(|_| range * value()).collect()
        }
    }

    fn bytes(row: &[f32]) -> Vec<u8> {
        row.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Scores that spread as a router's do, that tie, that pass the exponential's bounds, and a bias that decides.
    fn case(index: usize, noise: &mut Noise) -> [Vec<f32>; 2] {
        let range = [4., 12., 0.5, 200., 1e-3][index % 5];
        let mut scores = noise.row(512, range);
        let mut bias = noise.row(512, [0., 0.05, 1., 3.][index % 4]);
        match index % 7 {
            1 => scores.iter_mut().for_each(|v| *v = v.round()),
            2 => scores.fill(0.),
            3 => scores.fill(-1000.),
            4 => bias.iter_mut().for_each(|v| *v = -0.),
            5 => scores.iter_mut().step_by(3).for_each(|v| *v = f32::MAX),
            _ => {}
        }
        [scores, bias]
    }

    /// Words that one launch of [`probabilities`] takes, and the lanes of one block.
    const WORDS: u32 = 1 << 24;
    const LANES: u32 = 256;

    /// The probability of each of [`WORDS`] scores, `step` binary32 words apart from `first` on.
    fn probabilities(target: Target) -> PtxKernel {
        let mut k = KernelBuilder::new(target, "nano_probabilities").unwrap();
        k.exact_block([LANES, 1, 1]).unwrap();
        k.param("out", ArgKind::Ptr).unwrap();
        k.param("first", ArgKind::U32).unwrap();
        k.param("step", ArgKind::U32).unwrap();
        let [out, first, step] = ["out", "first", "step"].map(|name| k.ld_param(name).unwrap());
        let [lane, block, word] = std::array::from_fn(|_| k.reg(RegClass::B32));
        k.line(format!("mov.u32 {lane}, %tid.x;"));
        k.line(format!("mov.u32 {block}, %ctaid.x;"));
        k.line(format!("mad.lo.u32 {lane}, {block}, {LANES}, {lane};"));
        k.line(format!("mad.lo.u32 {word}, {lane}, {step}, {first};"));
        let x = k.reg(RegClass::F32);
        k.line(format!("mov.b32 {x}, {word};"));
        let p = emit_sigmoid(&mut k, x);
        k.line(format!("mad.wide.u32 {out}, {lane}, 4, {out};"));
        k.line(format!("st.global.f32 [{out}], {p};"));
        k.line("ret;");
        k.finish().unwrap()
    }

    /// Every score from 2^-26 to 128 in magnitude has the probability of the host's library, which decides the picks. Below
    /// and past them, where it is one half, zero or one, one word in 251 is held.
    #[test]
    #[ignore = "opens card 0"]
    fn every_score_has_the_probability_of_the_host() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let kernel = probabilities(crate::engine::target_of(&card).unwrap());
        let modules = ModuleMap::new();
        let program = modules
            .load(&card, &kernel.descriptor, &kernel.image)
            .unwrap();
        let out = card.alloc(4 * WORDS as usize).unwrap();
        let grid = LaunchConfig {
            grid: [WORDS / LANES, 1, 1],
            block: [LANES, 1, 1],
            dynamic_shared_bytes: 0,
        };
        let mut found = vec![0; 4 * WORDS as usize];
        let threads = std::thread::available_parallelism().unwrap().get();
        let [low, high, end] = [2f32.powi(-26), 128., f32::INFINITY].map(f32::to_bits);
        for (magnitudes, step) in [(0..low, 251), (low..high, 1), (high..end, 251)] {
            for first in magnitudes.clone().step_by((WORDS * step) as usize) {
                let count = (magnitudes.end - first).div_ceil(step).min(WORDS) as usize;
                for sign in [0, 1 << 31] {
                    let first = first | sign;
                    let args = [Arg::Ptr(&out), Arg::U32(first), Arg::U32(step)];
                    program.launch(&grid, &args, None).unwrap();
                    out.read(&mut found).unwrap();
                    let words = &found.as_chunks::<4>().0[..count];
                    let share = count.div_ceil(threads);
                    std::thread::scope(|scope| {
                        for (part, words) in words.chunks(share).enumerate() {
                            scope.spawn(move || {
                                for (i, word) in words.iter().enumerate() {
                                    let lane = (part * share + i) as u32;
                                    let x = f32::from_bits(first + lane * step);
                                    let expected = (1.0 + (-x).exp()).recip();
                                    let found = f32::from_le_bytes(*word);
                                    assert_eq!(found.to_bits(), expected.to_bits(), "{x:e}");
                                }
                            });
                        }
                    });
                }
            }
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_row_is_routed_to_the_bits_of_the_host() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let kernel = nano_route(target).unwrap();
        let route = modules
            .load(&card, &kernel.descriptor, &kernel.image)
            .unwrap();
        let [scores, bias, packet, gates] =
            [ROUTE_SCORES, ROUTE_BIAS, ROUTE_PACKET, ROUTE_GATES].map(|n| card.alloc(n).unwrap());
        let (up, down) = (1_671_168_u64, 1_720_320_u64);
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        let run = |x: &[f32], b: &[f32], latent: &[f32]| {
            scores.write(&bytes(&[x, latent].concat())).unwrap();
            bias.write(&bytes(b)).unwrap();
            let args = [
                Arg::Ptr(&scores),
                Arg::Ptr(&bias),
                Arg::Ptr(&packet),
                Arg::Ptr(&gates),
                Arg::U64(up),
                Arg::U64(down),
            ];
            route.launch(&ROUTE_GRID, &args, None).unwrap();
            let mut found = [vec![0; ROUTE_PACKET], vec![0; ROUTE_GATES]];
            packet.read(&mut found[0]).unwrap();
            gates.read(&mut found[1]).unwrap();
            found
        };
        for index in 0..ROWS {
            let [x, b] = case(index, &mut noise);
            let latent = noise.row(768, 3.);
            let (ids, weights) = expert_route(&x, &b).unwrap();
            let mut expected = vec![0; ROUTE_PACKET];
            let (head, tail) = expected.split_at_mut(DOWN_AT as usize);
            let activated = 40 * INNER as usize;
            for (at, (packed, stride)) in [(&mut *head, up), (&mut *tail, down)]
                .into_iter()
                .enumerate()
            {
                for (gate, &id) in ids.iter().enumerate() {
                    let words = &mut packed[16 * gate..][..16];
                    words[..8].copy_from_slice(&(stride * id as u64).to_le_bytes());
                    let input = 160 + at * gate * 4 * INNER as usize;
                    let output = gate * [4 * INNER as usize, 4 * 768][at];
                    words[8..12].copy_from_slice(&(input as u32).to_le_bytes());
                    words[12..].copy_from_slice(&(output as u32).to_le_bytes());
                }
            }
            head[160..].copy_from_slice(&bytes(&latent));
            let [found, gates] = run(&x, &b, &latent);
            assert!(found == expected, "packet of row {index}");
            let places = (0..10).map(|gate| NANO_LOCAL_ROW + gate);
            let words = weights.iter().map(|w| w.to_bits()).chain(places);
            let expected: Vec<u8> = words.flat_map(u32::to_le_bytes).collect();
            assert!(gates == expected, "gates of row {index}: {weights:?}");

            // The packets are those of the host for a bank of `Q8_0`, whose expert has other bytes.
            let bank = 34 * 4096 * 24 * 512_u64;
            let mut host = vec![0; ROUTE_PACKET];
            let (above, below) = host.split_at_mut(DOWN_AT as usize);
            pack_experts((target, 8), 768, bank, &ids, &latent, activated, above).unwrap();
            down_descriptors((target, 8), bank, &ids, activated, 30_720, below).unwrap();
            for (at, (own, other)) in host.chunks(4).zip(found.chunks(4)).enumerate() {
                let strided = at % 4 < 2 && (at < 40 || at >= DOWN_AT as usize / 4);
                assert!(strided || own == other, "word {at} of row {index}");
            }
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for at in [0, 31, 511, 512, 1023, 1024, 1279, 1280, 1791] {
                let mut row = noise.row(1792, 2.);
                row[at] = bad;
                let [_, gates] = run(&row[..512], &row[1280..], &row[512..1280]);
                let weights = gates[..40].as_chunks::<4>().0;
                assert!(weights.iter().all(|w| f32::from_le_bytes(*w).is_nan()));
            }
        }
    }
}
