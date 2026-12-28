// =============================================================================
// File: tests.rs
// Description: The route program of a Nano decode row as text, and on a card against the host's route and packets.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::route
// =============================================================================

use super::*;

#[test]
fn the_program_builds_and_joins_its_lanes() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        for codes in [None, Some(Int8Codes::Sixteen)] {
            for jobs in [Jobs::Own, Jobs::OwnTurned, Jobs::Shared] {
                let kernel = nano_route(target, jobs, codes).unwrap();
                let bounds = kernel.descriptor.bounds;
                assert_eq!(bounds.max_local_bytes, 0);
                assert_eq!(bounds.static_shared_bytes, 2768);
                let text = kernel.image.text();
                assert_eq!(text.matches("bar.sync 0;").count(), 2);
                assert_eq!(text.matches("bar.red.and.pred").count(), 1);
                // Eight loads of a warp's own keys, then forty of the best ten of every warp.
                assert_eq!(text.matches("ld.shared.v4.u32").count(), 48);
            }
        }
        let text = nano_route(target, Jobs::Picks, None).unwrap();
        assert!(!text.image.text().contains("packet"));
        assert!(nano_route(target, Jobs::Picks, Some(Int8Codes::Eight)).is_err());
    }
    assert_eq!([ROUTE_SCORES, ROUTE_GATES, ROUTE_BIAS], [5120, 80, 2048]);
    assert_eq!([false, true].map(route_packet), [[3392, 160], [3552, 320]]);
}

/// What the host writes for the jobs of a pass, whose experts come row by row, and the launches over it: the up
/// descriptors, the latent rows and the down descriptors.
fn host_packet(
    target: Target,
    [up, down]: [u64; 2],
    ids: &[[usize; 10]],
    latents: &[u8],
) -> (Vec<u8>, [LaunchConfig; 2]) {
    let jobs = ids.as_flattened();
    let rows: Vec<_> = jobs
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i / 10))
        .collect();
    let lines: Vec<_> = jobs.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let mut packet = vec![0; route_packet(false)[0] * ids.len()];
    let (above, below) = packet.split_at_mut(DOWN_AT as usize * ids.len());
    let (heads, body) = above.split_at_mut(16 * jobs.len());
    body.copy_from_slice(latents);
    let activated = jobs.len() * 4 * INNER as usize;
    let bank = (target, 8);
    let shape = (LATENT, INNER);
    let up = block_descriptors(bank, shape, up, &rows, latents.len(), activated, heads);
    let shape = (INNER, LATENT);
    let found = jobs.len() * 4 * LATENT as usize;
    let down = block_descriptors(bank, shape, down, &lines, activated, found, below);
    (packet, [up.unwrap(), down.unwrap()])
}

/// The launches do not depend on the picks, so they are those that a host's choice of any ten experts a row gets.
#[test]
fn the_launches_are_those_of_any_choice() {
    let target = Target::Sm121a;
    let [up, down] = [4096 * 24, 768 * 128].map(|blocks| 34 * blocks * u64::from(EXPERTS));
    let banks = [((target, 8), up), ((target, 8), down)];
    for rows in 1..=8 {
        let (strides, launches) = nano_expert_launches(banks, false, rows).unwrap();
        assert_eq!(strides, [up, down].map(|bytes| bytes / 512));
        let ids = vec![[511, 3, 77, 200, 0, 9, 450, 31, 32, 256]; rows];
        let latents = vec![0; 4 * 768 * rows];
        let (_, host) = host_packet(target, [up, down], &ids, &latents);
        assert_eq!(host, launches);
    }
    assert!(nano_expert_launches([((target, 8), up + 1), ((target, 8), down)], false, 1).is_none());
    // over a turned bank a pick is three blocks of a tile
    let down = 1_671_168 * u64::from(EXPERTS);
    let banks = [((target, 8), up), ((target, 39), down)];
    let (strides, launches) = nano_expert_launches(banks, true, 2).unwrap();
    assert_eq!((strides[1], launches[1].grid), (1_671_168, [3, 20, 1]));
    assert!(nano_expert_launches([banks[0], ((target, 8), down)], true, 2).is_none());
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::*;
    use crate::driver::{Arg, Driver, ModuleMap};
    use crate::emitter::kernels::nemochonk::int8::{int8_rows, int8_rows_grid};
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
    fn every_row_of_a_pass_is_routed_to_the_bits_of_the_host() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let load = |kernel: Result<PtxKernel, EmitError>| {
            let kernel = kernel.unwrap();
            let loaded = modules.load(&card, &kernel.descriptor, &kernel.image);
            loaded.unwrap()
        };
        let sixteen = Int8Codes::Sixteen;
        let route = load(nano_route(target, Jobs::Own, None));
        let turned = load(nano_route(target, Jobs::OwnTurned, None));
        // over codes, with tiles of its own and with none, and the program that is held to the shared definition of a code
        let coded =
            [Jobs::Own, Jobs::Shared].map(|jobs| load(nano_route(target, jobs, Some(sixteen))));
        let coder = load(int8_rows(target, sixteen));
        let bias = card.alloc(ROUTE_BIAS).unwrap();
        let (up, down) = (1_671_168_u64, 1_720_320_u64);
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        // The scores of every row lie before the latent rows.
        let run = |x: &[Vec<f32>], b: &[f32], latents: &[Vec<f32>]| {
            let n = x.len();
            let [scores, packet, gates] = [ROUTE_SCORES, route_packet(false)[0], ROUTE_GATES]
                .map(|bytes| card.alloc(n * bytes).unwrap());
            scores
                .write(&bytes(&[x.concat(), latents.concat()].concat()))
                .unwrap();
            bias.write(&bytes(b)).unwrap();
            let args = [
                Arg::Ptr(&scores),
                Arg::Ptr(&bias),
                Arg::Ptr(&packet),
                Arg::Ptr(&gates),
                Arg::U64(up),
                Arg::U64(down),
            ];
            route.launch(&route_grid(n as u32), &args, None).unwrap();
            let mut found = [vec![0; packet.len()], vec![0; gates.len()]];
            packet.read(&mut found[0]).unwrap();
            gates.read(&mut found[1]).unwrap();
            // over a turned bank the down descriptors are tiles of one token, and all else is the same
            {
                let packet = card.alloc(n * route_packet(true)[0]).unwrap();
                let mut args = args;
                args[2] = Arg::Ptr(&packet);
                turned.launch(&route_grid(n as u32), &args, None).unwrap();
                let [mut own, mut heads] = [vec![0; packet.len()], vec![0; gates.len()]];
                packet.read(&mut own).unwrap();
                gates.read(&mut heads).unwrap();
                let below = n * DOWN_AT as usize;
                assert!(own[..below] == found[0][..below] && heads == found[1]);
                let plain = found[0][below..].as_chunks::<16>().0.iter();
                for (job, (tile, plain)) in own[below..].chunks(32).zip(plain).enumerate() {
                    let words = |bytes: &[u8]| -> Vec<u32> {
                        let words = bytes.as_chunks::<4>().0.iter();
                        words.map(|word| u32::from_le_bytes(*word)).collect()
                    };
                    let row = (n * 320 + job * 16384) as u32;
                    let stated = [words(plain)[0], 1, job as u32, 0, row, row, row, row];
                    assert_eq!(words(tile), stated, "tile of pick {job}");
                }
            }
            let wide = n * shared::SHARED_PACKET;
            let row = sixteen.row_bytes(768);
            let mut rows = vec![0; n * row];
            let [codes, raised] = [rows.len(), 4 * n].map(|n| card.alloc(n).unwrap());
            let plane = scores.view(n * 2048, n * 3072).unwrap();
            let args_of_rows = [
                Arg::View(&plane),
                Arg::Ptr(&codes),
                Arg::Ptr(&raised),
                Arg::U32(768),
            ];
            let grid = int8_rows_grid([768, n as u32]).unwrap();
            codes.fill(0x7f).unwrap();
            coder.launch(&grid, &args_of_rows, None).unwrap();
            codes.read(&mut rows).unwrap();
            let words = |bytes: &[u8]| -> Vec<u32> {
                let words = bytes.as_chunks::<4>().0.iter();
                words.map(|word| u32::from_le_bytes(*word)).collect()
            };
            for (route, own) in coded.iter().zip([true, false]) {
                let packet = card.alloc(wide).unwrap();
                packet.fill(0x7f).unwrap();
                let mut args = args;
                args[2] = Arg::Ptr(&packet);
                route.launch(&route_grid(n as u32), &args, None).unwrap();
                let [mut tiles, mut heads] = [vec![0; wide], vec![0; gates.len()]];
                packet.read(&mut tiles).unwrap();
                gates.read(&mut heads).unwrap();
                let at = n * 320;
                assert!(tiles[at..][..rows.len()] == rows, "coded rows");
                let below = shared::shared_down(n);
                assert!(tiles[at + rows.len()..below].iter().all(|&b| b == 0x7f));
                let [plain, mine] = [&found[1], &heads].map(|heads| words(heads));
                let picks = found[0][..n * 160].as_chunks::<16>().0.iter();
                let picks = picks.map(|d| u64::from_le_bytes(*d.first_chunk().unwrap()) / up);
                for (job, expert) in picks.enumerate() {
                    let place = 20 * (job / 10) + 10 + job % 10;
                    let named = if own { plain[place] } else { expert as u32 };
                    assert_eq!(mine[place], named, "place of pick {job}");
                    assert_eq!(mine[place - 10], plain[place - 10], "weight of pick {job}");
                    let tile = |at: usize| words(&tiles[at + 32 * job..][..32]);
                    let (job, one) = (job as u32, own.then_some(1));
                    let latent = at as u32 + job / 10 * row as u32;
                    let line = at as u32 + job * sixteen.row_bytes(4096) as u32;
                    for (at, bank, row) in [(0, up, latent), (below, down, line)] {
                        let bank = (expert * bank) as u32;
                        let stated = one.map(|one| vec![bank, one, job, 0, row, row, row, row]);
                        assert_eq!(tile(at), stated.unwrap_or(vec![0x7f7f_7f7f; 8]));
                    }
                }
            }
            found
        };
        for index in 0..ROWS {
            let rows = index % 8 + 1;
            // The rows of a pass share the layer's correction.
            let [_, b] = case(index, &mut noise);
            let x: Vec<_> = (0..rows)
                .map(|row| case(index + row, &mut noise)[0].clone())
                .collect();
            let latents: Vec<_> = (0..rows).map(|_| noise.row(768, 3.)).collect();
            let routed = x.iter().map(|x| expert_route(x, &b).unwrap());
            let (ids, weights): (Vec<_>, Vec<_>) = routed.unzip();
            let banks = [up, down].map(|stride| stride * 512);
            // The strides are not those of a bank of `Q8_0`, whose descriptors the host writes here.
            let bank = 34 * 4096 * 24 * 512_u64;
            let (mut expected, _) = host_packet(target, [bank; 2], &ids, &bytes(&latents.concat()));
            let at = rows * DOWN_AT as usize;
            for (job, &id) in ids.as_flattened().iter().enumerate() {
                for (from, bank) in [0, at].into_iter().zip(banks) {
                    let offset = bank / 512 * id as u64;
                    expected[from + 16 * job..][..8].copy_from_slice(&offset.to_le_bytes());
                }
            }
            let [found, gates] = run(&x, &b, &latents);
            assert!(found == expected, "packet of pass {index}");
            let expected: Vec<u8> = weights
                .iter()
                .enumerate()
                .flat_map(|(row, weights)| {
                    let places = (0..10).map(move |gate| NANO_LOCAL_ROW + 10 * row as u32 + gate);
                    weights.iter().map(|w| w.to_bits()).chain(places)
                })
                .flat_map(u32::to_le_bytes)
                .collect();
            assert!(gates == expected, "gates of pass {index}: {weights:?}");
        }
        // A row with a value that is no number has no weights, and the rows beside it keep theirs.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for at in [0, 31, 511, 512, 1023, 1024, 1279] {
                let mut x: Vec<_> = (0..3).map(|_| noise.row(512, 2.)).collect();
                let mut latents: Vec<_> = (0..3).map(|_| noise.row(768, 2.)).collect();
                let b = noise.row(512, 2.);
                let [_, whole] = run(&x, &b, &latents);
                if at < 512 {
                    x[1][at] = bad;
                } else {
                    latents[1][at - 512] = bad;
                }
                let [_, gates] = run(&x, &b, &latents);
                assert!(gates[..80] == whole[..80] && gates[160..] == whole[160..]);
                let weights = gates[80..120].as_chunks::<4>().0;
                assert!(weights.iter().all(|w| f32::from_le_bytes(*w).is_nan()));
            }
            for at in [0, 511] {
                let mut b = noise.row(512, 2.);
                b[at] = bad;
                let [_, gates] = run(&[noise.row(512, 2.)], &b, &[noise.row(768, 2.)]);
                let weights = gates[..40].as_chunks::<4>().0;
                assert!(weights.iter().all(|w| f32::from_le_bytes(*w).is_nan()));
            }
        }
    }
}
