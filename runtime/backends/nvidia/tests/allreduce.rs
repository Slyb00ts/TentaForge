// =============================================================================
// File: allreduce.rs
// Description: All-reduce of f32 partials across cards through peer-to-peer loads and stores, in
//              the two algorithms of ADR-0049 (one-shot, two-shot), on 2 and 4 cards of the group
//              0, 1, 3, 4. The kernel adds in the balanced rank tree (`rank_tree_adds`), and every
//              rank must hold the same bits as the CPU reference `partition::all_reduce`. Ignored by
//              default (GPU processes on several cards); run with `--ignored --test-threads=1`.
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::fmt::Write;
use std::sync::Arc;
use std::time::Instant;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function};
use tenta_tensor_parallel::exchange::two_shot_slices;
use tenta_tensor_parallel::partition::{
    ExchangeAlgorithm, TreeOperand, all_reduce, rank_tree_adds,
};

const GROUP: [u32; 4] = [0, 1, 3, 4];

/// The PTX of one rank's kernel. One-shot: every thread sums its element over all ranks' inputs in
/// the rank tree and stores it to this rank's output. Two-shot: the rank owns the element range
/// `[start, end)`, sums it the same way and stores the result into every rank's output.
fn kernel(ranks: usize, two_shot: bool) -> String {
    let adds = rank_tree_adds(ranks).expect("a group of 2..=8");
    let mut ptx = String::from(".version 7.8\n.target sm_86\n.address_size 64\n\n");
    let name = if two_shot {
        "reduce_two_shot"
    } else {
        "reduce_one_shot"
    };
    writeln!(ptx, ".visible .entry {name}(").unwrap();
    for rank in 0..ranks {
        writeln!(ptx, "    .param .u64 out{rank},").unwrap();
    }
    for rank in 0..ranks {
        writeln!(ptx, "    .param .u64 in{rank},").unwrap();
    }
    ptx.push_str("    .param .u32 start,\n    .param .u32 end\n)\n{\n");
    writeln!(
        ptx,
        "    .reg .pred %p;\n    .reg .b32 %r<8>;\n    .reg .b64 %rd<{}>;\n    .reg .f32 %f<{}>;",
        4 * ranks + 4,
        2 * ranks + 2
    )
    .unwrap();
    for rank in 0..ranks {
        writeln!(ptx, "    ld.param.u64 %rd{}, [out{rank}];", rank).unwrap();
        writeln!(ptx, "    ld.param.u64 %rd{}, [in{rank}];", ranks + rank).unwrap();
    }
    ptx.push_str(
        "    ld.param.u32 %r1, [start];\n    ld.param.u32 %r2, [end];\n    mov.u32 %r3, %ctaid.x;\n    mov.u32 %r4, %ntid.x;\n    mov.u32 %r5, %tid.x;\n    mad.lo.s32 %r6, %r3, %r4, %r5;\n    add.s32 %r7, %r6, %r1;\n    setp.ge.u32 %p, %r7, %r2;\n    @%p bra done;\n    mul.wide.u32 %rd{OFF}, %r7, 4;\n",
    );
    let off = 2 * ranks;
    let text = ptx.replace("{OFF}", &off.to_string());
    ptx = text;
    for rank in 0..ranks {
        writeln!(
            ptx,
            "    add.s64 %rd{}, %rd{}, %rd{off};",
            off + 1 + rank,
            ranks + rank
        )
        .unwrap();
        writeln!(ptx, "    ld.global.f32 %f{rank}, [%rd{}];", off + 1 + rank).unwrap();
    }
    // leaves are %f0..; each tree add writes a fresh register after them
    let node = |operand: TreeOperand| match operand {
        TreeOperand::Leaf(rank) => rank,
        TreeOperand::Node(index) => ranks + index,
    };
    for (index, add) in adds.iter().enumerate() {
        writeln!(
            ptx,
            "    add.rn.f32 %f{}, %f{}, %f{};",
            ranks + index,
            node(add.left),
            node(add.right)
        )
        .unwrap();
    }
    let root = if adds.is_empty() {
        0
    } else {
        ranks + adds.len() - 1
    };
    let targets: Vec<usize> = if two_shot {
        (0..ranks).collect()
    } else {
        vec![usize::MAX]
    };
    for (slot, target) in targets.iter().enumerate() {
        let out = if *target == usize::MAX { 0 } else { *target };
        // one-shot stores to this rank's own output, which the host passes as out0
        let reg = 3 * ranks + 1 + slot;
        writeln!(ptx, "    add.s64 %rd{reg}, %rd{out}, %rd{off};").unwrap();
        writeln!(ptx, "    st.global.f32 [%rd{reg}], %f{root};").unwrap();
    }
    ptx.push_str("done:\n    ret;\n}\n");
    ptx
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn inputs(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 65536.0 - 128.0
        })
        .collect()
}

struct Rank {
    card: Arc<Card>,
    input: DeviceBuffer,
    output: DeviceBuffer,
}

fn run(ranks: &[Rank], functions: &[Function], two_shot: bool, n: usize) {
    let slices = two_shot_slices(n, ranks.len()).expect("slices");
    for (index, (rank, function)) in ranks.iter().zip(functions).enumerate() {
        let (start, end) = if two_shot {
            (slices[index].start, slices[index].end)
        } else {
            (0, n)
        };
        let mut args = Vec::new();
        if two_shot {
            args.extend(ranks.iter().map(|peer| Arg::U64(peer.output.address())));
        } else {
            args.push(Arg::U64(rank.output.address()));
            args.extend((1..ranks.len()).map(|_| Arg::U64(0)));
        }
        args.extend(ranks.iter().map(|peer| Arg::U64(peer.input.address())));
        args.push(Arg::U32(start as u32));
        args.push(Arg::U32(end as u32));
        if end > start {
            function
                .launch(
                    [(end - start).div_ceil(256) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &args,
                    None,
                )
                .expect("launch");
        }
    }
    for rank in ranks {
        rank.card.synchronize().expect("synchronize");
    }
}

fn check(driver: &Arc<Driver>, ordinals: &[u32], sizes: &[usize]) {
    let cards: Vec<Arc<Card>> = ordinals
        .iter()
        .map(|&o| driver.open(o).expect("open"))
        .collect();
    for a in &cards {
        for b in &cards {
            if !Arc::ptr_eq(a, b) {
                a.enable_peer_access(b).expect("peer access");
            }
        }
    }
    for two_shot in [false, true] {
        let ptx = kernel(cards.len(), two_shot);
        let name = if two_shot {
            "reduce_two_shot"
        } else {
            "reduce_one_shot"
        };
        let modules: Vec<_> = cards
            .iter()
            .map(|c| c.load_ptx(&ptx).unwrap_or_else(|e| panic!("{e}\n{ptx}")))
            .collect();
        let functions: Vec<_> = modules
            .iter()
            .map(|m| m.function(name).expect("entry"))
            .collect();
        for &n in sizes {
            let data: Vec<Vec<f32>> = (0..cards.len()).map(|r| inputs(n, 10 + r as u32)).collect();
            let ranks: Vec<Rank> = cards
                .iter()
                .zip(&data)
                .map(|(card, d)| {
                    let input = card.alloc(n * 4).unwrap();
                    input.write(&bytes_of(d)).unwrap();
                    let output = card.alloc(n * 4).unwrap();
                    output.fill(0).unwrap();
                    Rank {
                        card: Arc::clone(card),
                        input,
                        output,
                    }
                })
                .collect();
            run(&ranks, &functions, two_shot, n);
            let algorithm = if two_shot {
                ExchangeAlgorithm::TwoShot
            } else {
                ExchangeAlgorithm::OneShot
            };
            let expected = all_reduce(&data, algorithm).expect("reference");
            for (index, rank) in ranks.iter().enumerate() {
                let mut got = vec![0u8; n * 4];
                rank.output.read(&mut got).unwrap();
                assert!(
                    got == bytes_of(&expected[index]),
                    "{name} ranks={} n={n}: rank {index} differs from the rank-tree reference",
                    cards.len()
                );
            }
            let rounds = if n <= 1 << 20 { 200 } else { 10 };
            let started = Instant::now();
            for _ in 0..rounds {
                run(&ranks, &functions, two_shot, n);
            }
            let seconds = started.elapsed().as_secs_f64() / rounds as f64;
            eprintln!(
                "{name} ranks={} n={n} ({} KiB/rank): {:.1} us host-orchestrated",
                cards.len(),
                n * 4 / 1024,
                seconds * 1e6
            );
        }
    }
}

#[test]
#[ignore = "opens cards 0, 1, 3 and 4"]
fn all_reduce_matches_the_rank_tree_reference() {
    let driver = Driver::load().expect("libcuda loads");
    let sizes = [1usize, 255, 256, 257, 5120, 32 * 5120, 1 << 20, 4 << 20];
    check(&driver, &GROUP[..2], &sizes);
    check(&driver, &GROUP[..], &sizes);
    check(&driver, &[0, 1, 3], &sizes);
}
