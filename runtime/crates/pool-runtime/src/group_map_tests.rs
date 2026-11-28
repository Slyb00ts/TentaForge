// =============================================================================
// File: group_map_tests.rs
// Description: Host tests of a tensor group's map, all or none (ADR-0069 slice 2b-6): the group's caps over its ranks' readings, the extents a refused word gives back, the ranks' extents held to one cut, and scripted groups of two and four ranks backing one word.
// Example: cargo test -p tenta-pool-runtime group_map
// =============================================================================

use crate::seat_pool_tests::{Arena, Device, EXTENT_BLOCKS, Host, backed, compute_device, host};
use crate::*;
use tenta_cache::kv_extents::KvExtents;

/// A rank's reading: `backed`, and what its budget backs more of each kind.
const fn reading(backed: usize, plain: usize, optional: usize, required: usize) -> RankReading {
    RankReading {
        backed,
        plain,
        optional,
        required,
    }
}

/// **The group's caps are the least any rank reaches, of every kind apart**, and a group of none
/// has none. **Mutation caught:** the most taken, the first rank's, or one kind's cap for another.
#[test]
fn group_map_caps_are_the_least_rank_of_each_kind() {
    let caps = group_caps(&[
        reading(2, 5, 3, 4),
        reading(3, 1, 2, 0),
        reading(2, 9, 9, 9),
    ])
    .expect("caps");
    assert_eq!(
        caps,
        GroupCaps {
            plain: 4,
            optional: 5,
            required: 3
        }
    );
    assert_eq!(caps.past_records(true), 5);
    assert_eq!(caps.past_records(false), 3);
    assert_eq!(group_caps(&[]), None);
}

/// **A refused word gives back on every rank what it backed past where the rank stood**, and
/// nothing on a rank that backs no more. **Mutation caught:** a floor where nothing grew, or the
/// floor read after the word.
#[test]
fn group_map_a_refused_word_gives_back_what_it_backed() {
    assert_eq!(
        refused_floors(&[1, 2, 3, 0], &[3, 2, 1, 2]),
        [Some(1), None, None, Some(1)]
    );
    // A map one rank refused after the other mapped: the mapped rank goes back.
    assert_eq!(refused_floors(&[4, 4], &[5, 4]), [Some(4), None]);
}

/// **A word that succeeded over ranks apart keeps what it backed** (the review's High of
/// 2026-11-22: an import whose share was counted on a rank's grown extents, rolled back after,
/// left that rank short of the share and fenced the model). **Mutation caught:** the floor taken
/// as `before` alone (the fourth extent of the second rank given back).
#[test]
fn group_map_a_word_over_ranks_apart_keeps_what_every_rank_reaches() {
    assert_eq!(refused_floors(&[5, 3], &[5, 4]), [None, None]);
    // A rank refused past the least: only what no other rank reached goes.
    assert_eq!(refused_floors(&[5, 3], &[6, 3]), [Some(5), None]);
}

/// **At the cut the ranks' extents agree but in what is backed**, else the first rank that
/// differs is named with both. **Mutation caught:** a difference in backed refused, or a
/// difference in the store's chunks passed.
#[test]
fn group_map_the_ranks_extents_agree_at_the_cut() {
    let extents = KvExtents {
        extent_blocks: 8,
        slack_blocks: 1,
        extents: 4,
        pool_blocks: 31,
        backed: 0,
        host_extents: 2,
    };
    let backed = KvExtents {
        backed: 3,
        ..extents
    };
    assert_eq!(extents_agree(&[extents, backed, extents]), Ok(()));
    let store = KvExtents {
        host_extents: 1,
        ..extents
    };
    let refusal = extents_agree(&[extents, backed, store]).expect_err("the store differs");
    assert_eq!(refusal.rank, 2);
    assert_eq!(
        refusal.to_string(),
        "group_extents_differ: rank 2 cut extent_blocks=8 slack_blocks=1 extents=4 pool_blocks=31 \
         host_extents=1 where rank 0 cut 8 1 4 31 2"
    );
    assert_eq!(extents_agree(&[]), Ok(()));
}

/// `count` ranks, rank `r` of a budget of `budgets[r]` slots (two arenas: two slots an extent).
fn ranks(budgets: &[u32]) -> Vec<Host> {
    budgets
        .iter()
        .map(|&budget| {
            host(Device {
                budget,
                ..Device::default()
            })
        })
        .collect()
}

/// **One word of the group's map over scripted ranks**: the caps given every rank from
/// `readings`, `back_kv` of `blocks` on every rank in rank order, and, where the ranks then back
/// apart (a map a card refused past what its reading said: the word refused, as AMD's group word
/// answers it), every rank given back to where it stood. Answers each rank's backing.
fn group_word(ranks: &mut [Host], readings: &[RankReading], blocks: usize) -> Vec<Backing> {
    let caps = group_caps(readings);
    let before: Vec<usize> = ranks.iter().map(backed).collect();
    let answers: Vec<Backing> = ranks
        .iter_mut()
        .map(|rank| {
            rank.pool.group_caps = caps;
            back_kv(rank, blocks).expect("a backing")
        })
        .collect();
    let after: Vec<usize> = ranks.iter().map(backed).collect();
    if after.iter().any(|backed| Some(backed) != after.first()) {
        for (rank, floor) in ranks.iter_mut().zip(refused_floors(&before, &after)) {
            if let Some(floor) = floor {
                let Host { pool, device, .. } = rank;
                let mut arena = Arena(device);
                let mut other = Arena(compute_device());
                pool.give_back_kv_past(&mut Paired::new(&mut arena, &mut other), floor, 0, true)
                    .expect("given back");
            }
        }
    }
    for rank in ranks.iter_mut() {
        rank.pool.group_caps = None;
    }
    answers
}

/// What each rank's budget backs more, from its slots (two an extent).
fn readings_of(ranks: &[Host]) -> Vec<RankReading> {
    ranks
        .iter()
        .map(|rank| {
            let more = rank.device.budget as usize / 2;
            reading(backed(rank), more, more, more)
        })
        .collect()
}

/// **A spent budget on one rank: no rank backs an extent it cannot**, on a group of two and of
/// four, whichever rank is spent: every rank answers the shortfall and backs the same extents
/// (`backed=1,0` was main's). **Mutation caught:** a cap left off, the most rank's cap, or a cap
/// not read by `back_kv`.
#[test]
fn group_map_a_spent_rank_holds_every_rank_to_its_extents() {
    for (budgets, spent) in [(vec![12, 2], 1), (vec![2, 12], 0), (vec![12, 12, 4, 12], 2)] {
        let mut group = ranks(&budgets);
        let readings = readings_of(&group);
        let answers = group_word(&mut group, &readings, 3 * EXTENT_BLOCKS);
        let least = budgets[spent] as usize / 2;
        for (rank, answer) in group.iter().zip(&answers) {
            assert_eq!(backed(rank), least, "{budgets:?}: every rank backs alike");
            assert!(matches!(answer, Backing::Short(_)), "{answer:?}");
        }
    }
}

/// **A map refused on rank `r` after the earlier ranks mapped leaves every card as it was and
/// answers the shortfall** (the device refusing past what its reading said): on a group of two
/// and of four, refused on each rank in turn. **Mutation caught:** no give-back after a refused
/// word, the give-back on the refusing rank only, or a floor of nothing.
#[test]
fn group_map_a_map_refused_on_one_rank_leaves_every_rank_as_it_was() {
    for size in [2, 4] {
        for refusing in 0..size {
            let budgets = vec![12; size];
            // one extent's blocks mapped already on every rank (two extents, the slack past the
            // first): the word starts there
            let mut group = ranks(&budgets);
            let readings = readings_of(&group);
            let first = group_word(&mut group, &readings, EXTENT_BLOCKS);
            assert!(first.iter().all(|answer| *answer == Backing::Backed));
            // the refusing rank's device is out though its reading said otherwise
            group[refusing].device.budget = 1;
            let start = backed(&group[0]);
            let readings = vec![reading(start, 3, 3, 3); size];
            let answers = group_word(&mut group, &readings, 4 * EXTENT_BLOCKS);
            assert!(
                matches!(answers[refusing], Backing::Short(_)),
                "{size} ranks, rank {refusing}: {answers:?}"
            );
            for rank in &group {
                assert_eq!(backed(rank), start, "{size} ranks, rank {refusing} refused");
                assert_eq!(
                    rank.pool.table.block_limit(),
                    rank.pool.extents.expect("extents").limit(start),
                    "the limit follows"
                );
            }
        }
    }
}

/// **A word the group answers whole maps as `N` independent ranks would**: on a group of two and
/// of four with room, every rank backs what it backs alone, and the caps are lifted after the
/// word. **Mutation caught:** a cap below the asked extents where every rank holds them, or caps
/// left on a rank after the word.
#[test]
fn group_map_the_success_path_maps_as_independent_ranks() {
    for size in [2, 4] {
        let mut alone = ranks(&vec![12; size]);
        for rank in &mut alone {
            assert_eq!(back_kv(rank, 3 * EXTENT_BLOCKS), Ok(Backing::Backed));
        }
        let mut group = ranks(&vec![12; size]);
        let readings = readings_of(&group);
        let answers = group_word(&mut group, &readings, 3 * EXTENT_BLOCKS);
        assert!(answers.iter().all(|answer| *answer == Backing::Backed));
        for (rank, independent) in group.iter().zip(&alone) {
            assert_eq!(backed(rank), backed(independent));
            assert_eq!(rank.device.log, independent.device.log, "the same maps");
            assert_eq!(rank.pool.group_caps, None);
        }
    }
}

/// **A backing past the records holds to the group's cap of its kind**: a rank whose own budget
/// backs every extent past its records backs no further than the group's `optional` cap with the
/// drafter rings, or its `required` cap without them, the plain cap set past both. **Mutation
/// caught:** the past-records cap ignored, or the other kind's cap read.
#[test]
fn group_map_a_backing_past_the_records_holds_to_its_kinds_cap() {
    let ledger = tenta_cache::device_ledger::DeviceLedger::new();
    for (optional, expected) in [(true, 2), (false, 3)] {
        let mut rank = host(Device {
            budget: 12,
            extent_bytes: [8, 8],
            account: Some(ledger.account(1 << 20, 1).expect("an account")),
            ..Device::default()
        });
        rank.pool.group_caps = Some(GroupCaps {
            plain: 6,
            optional: 2,
            required: 3,
        });
        let _ = back_kv_past_records(&mut rank, 5 * EXTENT_BLOCKS, optional).expect("a backing");
        assert_eq!(backed(&rank), expected, "optional={optional}");
    }
}
