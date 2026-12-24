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
    use crate::driver::{Arg, Driver, ModuleMap};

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
