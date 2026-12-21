// =============================================================================
// File: nemochonk-placement.rs
// Description: Replay Nano target tensor sizes and independent sparse winners.
// Example: cargo run --example nemochonk-placement -- /path/to/TF-P02-142/raw
// =============================================================================

use std::{collections::BTreeMap, fs, path::Path};
use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_FP16};
use tenta_device::plugin::repr::{PrecisionRoleRepr, precision_role};
use tenta_tensor_parallel::nemochonk::{
    expert_dispatch, expert_ranges, remaining_bytes, seat_state, selected_positions, sparse_backing,
};
use tenta_tensor_parallel::partition::{GRID_BLOCK_POSITIONS, block_slice};

fn main() {
    let dir = std::env::args_os().nth(1).expect("fixture root");
    let root = Path::new(&dir);
    let trace = fs::read_to_string(root.join("whole/routes.tsv")).unwrap();
    let routes: Vec<[usize; 10]> = trace
        .lines()
        .skip(1)
        .map(|row| {
            row.split('\t')
                .nth(2)
                .unwrap()
                .split(',')
                .map(|x| x.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        })
        .collect();
    assert_eq!(routes.len(), 112);
    for ranks in 1..=64 {
        let jobs = expert_dispatch(&routes, ranks).unwrap();
        let mut restored = vec![usize::MAX; 1120];
        let cuts = expert_ranges(4096, 408, 855638016, ranks).unwrap();
        for (cut, batch) in cuts.iter().zip(jobs) {
            for job in batch {
                let offset = cut.start + job.local_expert as u64 * 4096 * 408;
                assert!(cut.contains(&offset));
                restored[job.destination] = (offset / (4096 * 408)) as usize;
            }
        }
        assert!(restored.iter().eq(routes.iter().flatten()));
    }
    println!(
        "external routes={} jobs={} ranks=1..64",
        routes.len(),
        routes.len() * 10
    );
    let bytes = fs::read(root.join("nemochonk/index.bin")).unwrap();
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    let skip = 4 + 512 + 8192 * 128;
    let (scores, ids) = words[skip..].split_at(8192);
    let mut expected = ids
        .iter()
        .map(|&x| u32::from_le_bytes(x) as usize)
        .collect::<Vec<_>>();
    assert_eq!(expected.len(), 2048);
    expected.sort_unstable();
    for ranks in [1, 2, 3, 4, 8, 64] {
        let mut compact = vec![vec![]; ranks];
        for (i, &word) in scores.iter().enumerate() {
            compact[block_slice(i / GRID_BLOCK_POSITIONS, ranks)].push(f32::from_le_bytes(word));
        }
        let views = compact.iter().map(Vec::as_slice).collect::<Vec<_>>();
        assert_eq!(selected_positions(&views, 7415).unwrap(), expected);
        println!("index ranks={ranks} matched={}", expected.len());
    }
    for ranks in [1, 2, 3, 4] {
        for length in [1024, 8192, 131072, 1048576] {
            for (rank, state) in seat_state(length, ranks).unwrap().iter().enumerate() {
                println!(
                    "logical ranks={ranks} length={length} rank={rank} heads={:?} matrix={} history={} kv={} index={}",
                    state.heads,
                    state.matrix_elements,
                    state.history_elements,
                    state.key_elements + state.value_elements,
                    state.index_elements
                );
            }
        }
    }
    let pair = |encoding| {
        [precision_role::KV_CACHE_KEY, precision_role::KV_CACHE_VALUE].map(|role| {
            PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, encoding, [0; 4])
        })
    };
    let target = pair(PLAN_FP8_E4M3);
    let mtp = pair(PLAN_FP16);
    for ranks in 1..=6 {
        for window in [1024, 8192, 131072, 1048576] {
            for granule in [4096, 2097152] {
                let plan = sparse_backing(
                    window,
                    0,
                    &vec![granule; ranks],
                    (&target, &target),
                    Some((&mtp, &mtp)),
                )
                .unwrap();
                for (rank, (main, draft)) in plan.into_iter().enumerate() {
                    let bytes = u64::MAX - draft.debit(main.debit(u64::MAX).unwrap()).unwrap();
                    assert_eq!(draft.debit(main.debit(bytes).unwrap()).unwrap(), 0);
                    assert!(draft.debit(main.debit(bytes - 1).unwrap()).is_err());
                    println!(
                        "cache ranks={ranks} rank={rank} positions={window} granule={granule} target={main:?} mtp={draft:?} bytes={bytes}"
                    );
                }
            }
        }
    }
    for case in ["weights", "q3", "split", "mxfp4"] {
        let input = fs::read_to_string(root.join(format!("whole/{case}.tsv"))).unwrap();
        let mut fixed = 0u64;
        let mut layers = BTreeMap::new();
        let mut names = std::collections::BTreeSet::new();
        for line in input.lines() {
            let fields: Vec<_> = line.split('\t').collect();
            let name = fields[0];
            assert!(names.insert(name));
            let rows = fields[3].parse::<u64>().unwrap();
            let stride = fields[5].parse::<u64>().unwrap();
            let bytes = rows.checked_mul(stride).unwrap();
            if name.ends_with("_exps.weight") {
                let (layer, slot) = if let Some(id) = name.strip_suffix(".ffn_up_exps.weight") {
                    (id, 0)
                } else {
                    (name.strip_suffix(".ffn_down_exps.weight").unwrap(), 1)
                };
                layers.entry(layer).or_insert([(0, 0); 2])[slot] = (stride, bytes);
            } else {
                fixed = fixed.checked_add(bytes).unwrap();
            }
        }
        assert_eq!(names.len(), 1048);
        let matrices = layers.into_values().collect::<Vec<_>>();
        for ranks in [1, 2, 3, 4, 8] {
            let free = vec![u64::MAX; ranks];
            let common = vec![fixed; ranks];
            let sizes = remaining_bytes(&free, &common, &matrices)
                .unwrap()
                .into_iter()
                .map(|x| u64::MAX - x)
                .collect::<Vec<_>>();
            assert_eq!(
                remaining_bytes(&sizes, &common, &matrices).unwrap(),
                vec![0; ranks]
            );
            println!("{case} ranks={ranks} replicated={fixed} payload={sizes:?}");
        }
    }
}
