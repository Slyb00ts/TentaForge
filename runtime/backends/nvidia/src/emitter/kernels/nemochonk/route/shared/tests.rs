// =============================================================================
// File: tests.rs
// Description: The program that cuts a pass's picks into shared tiles, as text and on a card against the host's cut.
// Example: cargo test -p tenta-backend-nvidia --features nvidia route::shared
// =============================================================================

use super::*;

#[test]
fn the_program_builds_and_joins_its_lanes() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        let kernel = nano_expert_tiles(target).unwrap();
        let bounds = kernel.descriptor.bounds;
        assert_eq!(bounds.max_local_bytes, 0);
        assert_eq!(bounds.static_shared_bytes, 4160);
        assert_eq!(kernel.image.text().matches("bar.sync 0;").count(), 4);
    }
    assert_eq!(
        [SHARED_PACKET, shared_down(1), shared_down(32)],
        [3712, 3392, 108_544]
    );
}

#[test]
fn a_pass_launches_a_tile_for_every_pick() {
    let [up, down] = [4096 * 24, 768 * 128].map(|blocks| 17 * blocks * u64::from(EXPERTS));
    let banks = [(39, up), (39, down)];
    for rows in 1..=SHARED_ROWS {
        let (strides, launches) = nano_shared_launches(banks, rows).unwrap();
        assert_eq!(strides, [up, down].map(|bytes| bytes / 512));
        let tiles = 10 * rows as u32;
        assert_eq!(
            launches.map(|launch| launch.grid),
            [[128, tiles, 1], [24, tiles, 1]]
        );
    }
    for (banks, rows) in [
        (banks, 0),
        (banks, SHARED_ROWS + 1),
        ([(39, up + 1), (39, down)], 2),
        ([(39, up), (12, down)], 2),
    ] {
        assert!(nano_shared_launches(banks, rows).is_none());
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::*;
    use crate::driver::{Arg, DeviceBuffer, Driver, ModuleMap};
    use crate::emitter::kernels::nano_prefill::experts::expert_tiles;
    use crate::emitter::kernels::nano_product::{
        nano_product, nano_up, product_grid, product_table,
    };

    /// The tiles of both banks and the place of every pick, as the host cuts them.
    fn cut(picks: &[[u32; 10]], strides: [u32; 2]) -> ([Vec<[u32; 8]>; 2], Vec<[u32; 10]>) {
        let rows = picks.len() as u32;
        let mut places = vec![[0; 10]; picks.len()];
        let mut tiles = [Vec::new(), Vec::new()];
        let mut line = 0;
        for expert in 0..512 {
            let named: Vec<_> = (0..picks.len())
                .filter_map(|row| Some((row, picks[row].iter().position(|&e| e == expert)?)))
                .collect();
            for (at, &(row, gate)) in named.iter().enumerate() {
                places[row][gate] = NANO_LOCAL_ROW + line + at as u32;
            }
            for share in named.chunks(4) {
                let token = |i: usize| i.min(share.len() - 1);
                let latent = |i: usize| rows * 320 + 3072 * share[token(i)].0 as u32;
                let lit = |i: usize| rows * 320 + 16384 * (line + token(i) as u32);
                let inputs = [std::array::from_fn(latent), std::array::from_fn(lit)];
                for ((tiles, stride), [a, b, c, d]) in tiles.iter_mut().zip(strides).zip(inputs) {
                    tiles.push([expert * stride, share.len() as u32, line, 0, a, b, c, d]);
                }
                line += share.len() as u32;
            }
        }
        (tiles, places)
    }

    /// Reproducible words.
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// Eight matrices of `rows` by `columns` in blocks under ordinary factors.
        fn matrices(&mut self, ggml: u32, [columns, rows]: [usize; 2]) -> Vec<u8> {
            let [width, size] = match ggml {
                39 => [32, 17],
                18 => [256, 98],
                21 => [256, 110],
                16 => [256, 66],
                17 => [256, 74],
                19 => [256, 50],
                _ => [256, 82],
            };
            let mut bytes: Vec<u8> = (0..8 * rows * columns / width * size)
                .map(|_| (self.next() >> 32) as u8)
                .collect();
            for block in bytes.chunks_exact_mut(size) {
                let any = (self.next() >> 32) as u16;
                if ggml == 39 {
                    block[0] = 118 + (any % 6) as u8;
                } else {
                    block[..2].copy_from_slice(&(0x2000 | any & 0x83ff).to_le_bytes());
                }
            }
            bytes
        }
    }

    /// The whole road of a pass behind its choice: the cutter, the up tiles and the down tiles with the launches of
    /// [`nano_shared_launches`], for every number of rows, from every row on, against a launch of the one-row programs a
    /// pick.
    #[test]
    #[ignore = "opens card 0"]
    fn a_pass_has_the_lines_of_its_picks_one_by_one() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let load = |kernel: PtxKernel| {
            let loaded = modules.load(&card, &kernel.descriptor, &kernel.image);
            loaded.unwrap()
        };
        let cutter = load(nano_expert_tiles(target).unwrap());
        let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        let [latent, inner] = [LATENT, INNER].map(|n| n as usize);
        let bytes = |x: &[f32]| x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let words = |bytes: &[u8]| -> Vec<u32> {
            let words = bytes.as_chunks::<4>().0.iter();
            words.map(|word| u32::from_le_bytes(*word)).collect()
        };
        // from passes that share most of their experts to passes that share few
        let picks: Vec<[u32; 10]> = (0..SHARED_ROWS)
            .map(|row| {
                let most = [12, 24, 512][row % 3];
                let mut own = Vec::new();
                while own.len() < 10 {
                    let expert = (noise.next() >> 32) as u32 % most;
                    if !own.contains(&expert) {
                        own.push(expert);
                    }
                }
                own.try_into().unwrap()
            })
            .collect();
        let x: Vec<f32> = (0..SHARED_ROWS * latent)
            .map(|_| (noise.next() >> 32) as f32 / 2f32.powi(31) - 1.)
            .collect();
        let read = |buffer: &DeviceBuffer| {
            let mut bytes = vec![0; buffer.len()];
            buffer.read(&mut bytes).unwrap();
            bytes
        };
        for types in [
            [39, 39],
            [21, 21],
            [18, 18],
            [16, 16],
            [17, 17],
            [22, 22],
            [19, 19],
            [39, 21],
            [16, 39],
        ] {
            let shapes = [[latent, inner], [inner, latent]];
            let banks: Vec<_> = types
                .into_iter()
                .zip(shapes)
                .map(|(ggml, shape)| {
                    let eight = noise.matrices(ggml, shape);
                    let bank = card.alloc(64 * eight.len()).unwrap();
                    for i in 0..64 {
                        let at = bank.view(i * eight.len(), eight.len()).unwrap();
                        at.write(&eight).unwrap();
                    }
                    let table = (ggml != 39).then(|| {
                        let table = product_table(&registry, ggml).unwrap();
                        let buffer = card.alloc(table.len()).unwrap();
                        buffer.write(&table).unwrap();
                        buffer
                    });
                    (bank, table)
                })
                .collect();
            // one launch of the one-row programs a pick
            let inputs = card.alloc(4 * x.len()).unwrap();
            inputs.write(&bytes(&x)).unwrap();
            let [mid, last] = [inner, latent].map(|rows| card.alloc(4 * rows).unwrap());
            let singles = [
                nano_up(target, types[0], false),
                nano_product(target, types[1]),
            ];
            let singles = singles.map(|kernel| load(kernel.unwrap()));
            let single = |bank: usize, expert: u32, from: u64, to: &DeviceBuffer| {
                let ([columns, rows], (weights, table)) = (shapes[bank], &banks[bank]);
                let matrix = weights.len() / EXPERTS as usize;
                let [columns, rows] = [columns, rows].map(|n| n as u32);
                let grid = product_grid(types[bank], columns, rows, matrix as u64).unwrap();
                let mut args = vec![
                    Arg::U64(weights.address() + matrix as u64 * u64::from(expert)),
                    Arg::U64(from),
                    Arg::U64(to.address()),
                    Arg::U32(columns),
                ];
                args.extend(table.as_ref().map(Arg::Ptr));
                singles[bank].launch(&grid, &args, None).unwrap();
            };
            let alone: Vec<Vec<Vec<u8>>> = picks
                .iter()
                .zip((0u64..).map(|row| inputs.address() + 4 * row * latent as u64))
                .map(|(own, from)| {
                    let line = |&expert: &u32| {
                        single(0, expert, from, &mid);
                        single(1, expert, mid.address(), &last);
                        read(&last)
                    };
                    own.iter().map(line).collect()
                })
                .collect();
            // the passes
            let programs = [
                expert_tiles(target, types[0], LATENT, true),
                expert_tiles(target, types[1], INNER, false),
            ];
            let programs = programs.map(|kernel| load(kernel.unwrap()));
            let shape = [0, 1].map(|bank| (types[bank], banks[bank].0.len() as u64));
            for rows in 1..=SHARED_ROWS {
                let first = (7 * rows) % (SHARED_ROWS + 1 - rows);
                let (strides, launches) = nano_shared_launches(shape, rows).unwrap();
                let end = rows * SHARED_PACKET;
                let activated = rows * 10 * 4 * inner;
                let packet = card.alloc(end + activated + 4096).unwrap();
                packet.fill(0x7f).unwrap();
                let latents = packet.view(rows * LATENT_AT as usize, 4 * rows * latent);
                let own = &x[first * latent..][..rows * latent];
                latents.unwrap().write(&bytes(own)).unwrap();
                let heads: Vec<u8> = picks[first..first + rows]
                    .iter()
                    .flat_map(|own| [7; 10].iter().chain(own).copied().collect::<Vec<u32>>())
                    .flat_map(u32::to_le_bytes)
                    .collect();
                let gates = card.alloc(rows * ROUTE_GATES).unwrap();
                gates.write(&heads).unwrap();
                let args = [
                    Arg::Ptr(&packet),
                    Arg::Ptr(&gates),
                    Arg::U32(strides[0] as u32),
                    Arg::U32(strides[1] as u32),
                    Arg::U32(rows as u32),
                ];
                cutter.launch(&shared_grid(), &args, None).unwrap();
                let out = card.alloc(rows * 10 * 4 * latent + 4096).unwrap();
                out.fill(0x7f).unwrap();
                let views = [
                    (packet.address(), packet.address() + end as u64),
                    (packet.address() + shared_down(rows) as u64, out.address()),
                ];
                for (bank, (from, to)) in views.into_iter().enumerate() {
                    let (weights, table) = &banks[bank];
                    let mut args = vec![
                        Arg::Ptr(weights),
                        Arg::U64(from),
                        Arg::U64(to),
                        Arg::U32(shapes[bank][1] as u32),
                    ];
                    args.extend(table.as_ref().map(Arg::Ptr));
                    programs[bank].launch(&launches[bank], &args, None).unwrap();
                }
                let case = format!("types {types:?}, {rows} rows from {first}");
                let [packet, out, gates] = [&packet, &out, &gates].map(read);
                for (name, behind) in [
                    ("activated", &packet[end + activated..]),
                    ("results", &out[rows * 10 * 4 * latent..]),
                ] {
                    assert!(behind.iter().all(|&b| b == 0x7f), "{case}: behind {name}");
                }
                for (row, head) in words(&gates).as_chunks::<20>().0.iter().enumerate() {
                    for (gate, place) in head[10..].iter().enumerate() {
                        let at = (place - NANO_LOCAL_ROW) as usize * 4 * latent;
                        let same = out[at..][..4 * latent] == alone[first + row][gate];
                        assert!(same, "{case}: row {row} gate {gate}");
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_pass_is_cut_as_the_host_cuts_it() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let kernel = nano_expert_tiles(crate::engine::target_of(&card).unwrap()).unwrap();
        let modules = ModuleMap::new();
        let program = modules
            .load(&card, &kernel.descriptor, &kernel.image)
            .unwrap();
        let strides = [1_671_168, 1_720_320];
        let mut noise = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |most: u64| {
            noise ^= noise << 13;
            noise ^= noise >> 7;
            noise ^= noise << 17;
            (noise >> 20) % most
        };
        for index in 0..400 {
            let rows = index % SHARED_ROWS + 1;
            // From experts that every row picks to experts that no other row does.
            let most = [10, 12, 40, 512][index / 32 % 4];
            let picks: Vec<[u32; 10]> = (0..rows)
                .map(|_| {
                    let mut own = Vec::new();
                    while own.len() < 10 {
                        let expert = (511 - next(most)) as u32;
                        if !own.contains(&expert) {
                            own.push(expert);
                        }
                    }
                    own.try_into().unwrap()
                })
                .collect();
            let (tiles, places) = cut(&picks, strides);
            let heads: Vec<u8> = picks
                .iter()
                .flat_map(|own| [7; 10].iter().chain(own).copied().collect::<Vec<u32>>())
                .flat_map(u32::to_le_bytes)
                .collect();
            let gates = card.alloc(rows * ROUTE_GATES).unwrap();
            gates.write(&heads).unwrap();
            let packet = card.alloc(rows * SHARED_PACKET).unwrap();
            packet.fill(0xff).unwrap();
            let args = [
                Arg::Ptr(&packet),
                Arg::Ptr(&gates),
                Arg::U32(strides[0]),
                Arg::U32(strides[1]),
                Arg::U32(rows as u32),
            ];
            program.launch(&shared_grid(), &args, None).unwrap();
            let words = |bytes: &[u8]| -> Vec<u32> {
                let words = bytes.as_chunks::<4>().0.iter();
                words.map(|word| u32::from_le_bytes(*word)).collect()
            };
            let mut found = vec![0; packet.len()];
            packet.read(&mut found).unwrap();
            for (tiles, at) in tiles.iter().zip([0, shared_down(rows)]) {
                let found = words(&found[at..][..rows * 320]);
                let (own, empty) = found.as_chunks::<8>().0.split_at(tiles.len());
                assert!(own == tiles, "tiles of pass {index}");
                assert!(empty.iter().all(|tile| tile[1] == 0));
            }
            let mut heads = vec![0; gates.len()];
            gates.read(&mut heads).unwrap();
            for (head, places) in words(&heads).as_chunks::<20>().0.iter().zip(&places) {
                assert_eq!(head[..10], [7; 10]);
                assert_eq!(head[10..], *places, "places of pass {index}");
            }
        }
    }
}
