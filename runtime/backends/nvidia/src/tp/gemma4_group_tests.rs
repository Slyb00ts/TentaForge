// =============================================================================
// File: gemma4_group_tests.rs
// Description: Host tests of a Gemma 4 group's cut: every closed size over a pair cut by its kinds (key-head shares or
//              query heads over a replicated key head) or refused by name, each rank's metadata its pieces', and a
//              rank's reads of an image exactly the residency rule's ranges.
// Example: cargo test -p tenta-backend-nvidia --features nvidia --lib gemma4_group
// =============================================================================

use super::*;
use crate::tp::layered_group::rank_lanes;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    Gemma4SourceSpan, gemma4_destination, gemma4_resident_metadata, gemma4_source_names,
    gemma4_source_tensor, gemma4_text_shapes,
};

fn hash(name: &str, value: u8) -> ContentHash {
    ContentHash::new(SchemaId::of_source(name).expect("schema"), [value; 32])
}

/// The image metadata of `block`, its sources one after another in name order (no weight bytes).
pub(crate) fn metadata_of(block: &Gemma4Metadata) -> ResidentMetadata {
    let mut spans = Vec::new();
    let mut at = 0_u64;
    for name in gemma4_source_names(block) {
        let (dimensions, encoding) = gemma4_source_tensor(block, &name).expect("a name");
        let (.., length) = gemma4_destination(&name, &dimensions, encoding).expect("kept");
        spans.push(Gemma4SourceSpan {
            name,
            offset: at,
            length,
            dimensions,
            encoding,
            content_hash: hash("tentaforge-model-source", 7),
        });
        at += length;
    }
    gemma4_resident_metadata(
        block.clone(),
        hash("tentaforge-model-snapshot", 1),
        &hash("tentaforge-model-source", 2),
        &spans,
    )
    .expect("the metadata")
}

/// The rule's model of `metadata`, as a load's manifest reads it.
pub(crate) fn model_of(metadata: &ResidentMetadata) -> ShardModel {
    layered_model(metadata).expect("the model")
}

/// **An image of no weight bytes**: each span as long as its records reach, every read inside it answered zeros.
struct Zeros([u64; 2]);

impl Zeros {
    fn of(metadata: &ResidentMetadata) -> Self {
        let end = |span: u32| {
            metadata
                .sources
                .iter()
                .filter(|source| source.destination_span == span)
                .map(|source| source.destination_offset + source.destination_length)
                .max()
                .unwrap_or(0)
        };
        Self([end(0), end(1)])
    }
}

impl Gemma4Source for Zeros {
    fn read(&self, span: u32, offset: u64, into: &mut [u8]) -> R<()> {
        let length = *self
            .0
            .get(span as usize)
            .ok_or_else(|| EngineError(format!("no span {span}")))?;
        if offset + into.len() as u64 > length {
            return Err(EngineError(format!("a read past span {span}")));
        }
        into.fill(0);
        Ok(())
    }
}

/// **Every closed size over a pair is cut by its kinds**: the 31B and E4B by key-head shares of every kind; E2B (one key
/// head a kind) and the 12B (its full layers' one) are refused by name, since every rank would cache that key head whole. A rank's block holds half the query
/// heads, each layer's key heads its share (or all of a replicated kind), half of every layer's feed-forward rows; every
/// split record states the piece it holds, its length the `Q4_0` bytes of its rows and columns. Both ranks lay their
/// pools out by the same lanes, their own rows' (`KvRows::lanes` of the rank's shape): the 12B's ten sliding lanes and
/// one full lane of four rows of 1,024 where the model's are twenty and one of two rows of 2,048 (its full layers' one
/// key head on both ranks, so a lane's block holds the model's 4,096 elements).
///
/// **Mutation caught:** the layered cut answered as the model-wide one (`DenseCut::of` refusing layer kinds), a rank's
/// feed-forward left whole, a split record left at the whole matrix's rows, or the 12B's full key head halved (its
/// full layers' rows a rank's half, the lanes' block no longer the model's).
#[test]
fn every_closed_pair_is_cut_by_its_kinds() {
    let lanes_of = |shape: &tenta_core_types::ModelShape| {
        let rows = tenta_pool_runtime::KvRows::of(shape).expect("rows");
        let lanes = rows.lanes();
        (
            lanes.lanes().len(),
            lanes.width() * rows.row_elements(),
            lanes,
        )
    };
    for (shape, block) in gemma4_text_shapes().expect("the closed shapes") {
        let metadata = metadata_of(&block);
        let model = model_of(&metadata);
        // E2B's one key head a kind and the 12B's full layers' one are cut in sequence slices (ADR-0049 amendment of
        // 2026-12-12): each rank attends every query head over every key head of its slice, projects half of the query
        // heads' output and holds half of every feed-forward; a group of four is still refused by name
        // the 12B: its full layers sliced, its sliding layers key-head shares read in tiles of the sliced table: a rank
        // attends half of the query heads on a sliding layer and every head on a full one, projects half, and lays its
        // pool by the model's own rows, its sliding lanes tiled
        if shape.layers == 48 {
            let half = block.query_heads / 2;
            for rank in 0..2 {
                let cut = LayeredRankCut::of(&model, &metadata, rank, 2).expect("a sliced rank");
                let own = cut.metadata().gemma4.as_ref().expect("the rank's block");
                assert_eq!(
                    own.query_heads, block.query_heads,
                    "the 12B: every head of a full layer"
                );
                for (mine, whole) in own.layers.iter().zip(&block.layers) {
                    let full = whole.attention == tenta_execution_artifact::GEMMA4_FULL_ATTENTION;
                    assert_eq!(
                        mine.kv_heads,
                        if full {
                            whole.kv_heads
                        } else {
                            whole.kv_heads / 2
                        }
                    );
                    assert_eq!(mine.feed_forward * 2, whole.feed_forward);
                }
                let rank = u32::try_from(rank).expect("a rank");
                assert_eq!(
                    rank_slice(&model.shape, rank as usize, 2).expect("the slice"),
                    Some(crate::dense::RankSlice {
                        slice: rank,
                        slices: 2,
                        own_first: rank * half,
                        own_heads: half,
                        kinds: [false, true],
                    }),
                    "the 12B"
                );
            }
            let tiled = super::tiled_lanes_of(&model, &shape, 2).expect("the tiled lanes");
            let lanes = rank_lanes(&model, &metadata, 2).expect("the rank lanes");
            assert_eq!(
                lanes,
                lanes_of(&shape).2,
                "the 12B: a sliced rank's lanes are the model's"
            );
            assert_eq!(tiled.len(), lanes.lanes().len());
            for (lane, tiled) in lanes.lanes().iter().zip(&tiled) {
                assert_eq!(
                    lane.window.is_some(),
                    *tiled,
                    "the 12B: its rings alone are tiled"
                );
            }
            continue;
        }
        if shape.layers == 35 {
            let half = block.query_heads / 2;
            for rank in 0..2 {
                let cut = LayeredRankCut::of(&model, &metadata, rank, 2).expect("a sliced rank");
                let own = cut.metadata().gemma4.as_ref().expect("the rank's block");
                assert_eq!(
                    own.query_heads, block.query_heads,
                    "{} layers",
                    shape.layers
                );
                for (mine, whole) in own.layers.iter().zip(&block.layers) {
                    assert_eq!(mine.kv_heads, whole.kv_heads);
                    assert_eq!(mine.feed_forward * 2, whole.feed_forward);
                }
                let output = cut
                    .metadata()
                    .sources
                    .iter()
                    .find(|source| source.name == "blk.0.attn_output.weight")
                    .expect("the output matrix");
                assert_eq!(
                    output.source_dimensions[0],
                    u64::from(half * block.layers[0].head_width),
                    "{} layers: the output's columns are the rank's own heads'",
                    shape.layers
                );
                let rank = u32::try_from(rank).expect("a rank");
                assert_eq!(
                    rank_slice(&model.shape, rank as usize, 2).expect("the slice"),
                    Some(crate::dense::RankSlice {
                        slice: rank,
                        slices: 2,
                        own_first: rank * half,
                        own_heads: half,
                        kinds: [true, true],
                    }),
                    "{} layers",
                    shape.layers
                );
            }
            let Err(error) = rank_heads(&model.shape, 0, 4) else {
                panic!("{} layers: a group of four cut in slices", shape.layers);
            };
            assert!(
                format!("{error:?}")
                    .contains(tenta_tensor_parallel::residency::SEQUENCE_SLICES_REFUSED),
                "{} layers: {error:?}",
                shape.layers
            );
            continue;
        }
        assert_eq!(
            rank_slice(&model.shape, 0, 2).expect("no slice"),
            None,
            "{} layers",
            shape.layers
        );
        let cuts: Vec<LayeredRankCut<'_>> = (0..2)
            .map(|rank| LayeredRankCut::of(&model, &metadata, rank, 2).expect("a pair's rank"))
            .collect();
        let own: Vec<_> = cuts
            .iter()
            .map(|cut| lanes_of(&cut.metadata().shape))
            .collect();
        assert_eq!(
            own[0].2, own[1].2,
            "{} layers: the ranks' lanes",
            shape.layers
        );
        // the shared rule's rank lanes are the lanes the ranks' engines cut their pools by
        assert_eq!(
            rank_lanes(&model, &metadata, 2).expect("the rank lanes"),
            own[0].2,
            "{} layers: the shared rule's rank lanes",
            shape.layers
        );
        for (rank, cut) in cuts.iter().enumerate() {
            let own = cut.metadata().gemma4.as_ref().expect("the rank's block");
            assert_eq!(
                own.query_heads * 2,
                block.query_heads,
                "{} layers",
                shape.layers
            );
            assert!(!cut.replicates_key_heads(&block), "{} layers", shape.layers);
            for (whole, mine) in block.layers.iter().zip(&own.layers) {
                assert_eq!(
                    mine.kv_heads,
                    if whole.kv_heads == 1 {
                        1
                    } else {
                        whole.kv_heads / 2
                    },
                    "{} layers, rank {rank}",
                    shape.layers
                );
                assert_eq!(mine.feed_forward * 2, whole.feed_forward);
            }
            for (whole, mine) in metadata.sources.iter().zip(&cut.metadata().sources) {
                assert_eq!(whole.name, mine.name);
                if whole.destination_length == mine.destination_length {
                    continue;
                }
                assert_eq!(
                    mine.destination_encoding,
                    tenta_core_types::encoding_code::Q4_0_SOURCE,
                    "{}",
                    mine.name
                );
                assert_eq!(
                    u64::from(mine.destination_rows) * u64::from(mine.destination_columns) / 32
                        * tenta_core_types::encoding_code::Q4_0_BLOCK_BYTES as u64,
                    mine.destination_length,
                    "{}",
                    mine.name
                );
                assert_eq!(
                    mine.source_dimensions,
                    vec![
                        u64::from(mine.destination_columns),
                        u64::from(mine.destination_rows)
                    ]
                );
            }
        }
    }
}

/// **A rank reads exactly what the rule names**: every record of the image pulled through the rank's cut
/// ([`LayeredRankCut::pull`], what the rank's fill asks) leaves the ranges the rule places on it
/// ([`LayeredRankCut::hold_to_residency`]), and each pulled record is as long as the rank's metadata states it.
///
/// **Mutation caught:** a split record pulled whole (its bytes past the rank's metadata, its ranges past the rule's), a
/// record of the weights span pulled from the constants span, or a record left unrecorded in what the rank read.
#[test]
fn a_ranks_reads_are_the_rules_ranges() {
    for (shape, block) in gemma4_text_shapes().expect("the closed shapes") {
        // (E2B's and the 12B's pairs are refused by name: their key heads would be cached whole on both ranks)
        if matches!(shape.layers, 35 | 48) {
            continue;
        }
        let metadata = metadata_of(&block);
        let model = model_of(&metadata);
        let source = Zeros::of(&metadata);
        for rank in 0..2 {
            let cut = LayeredRankCut::of(&model, &metadata, rank, 2).expect("a pair's rank");
            let mut held = Vec::new();
            for record in &cut.metadata().sources {
                let bytes = cut
                    .pull(&metadata, &record.name, &source, &mut held)
                    .expect("a record");
                assert_eq!(
                    bytes.len() as u64,
                    record.destination_length,
                    "{}",
                    record.name
                );
            }
            let held = cut
                .hold_to_residency(&metadata, &held)
                .expect("the rule's ranges");
            assert!(held <= cut.rank_weight_bytes().expect("the rule's figure"));
        }
    }
}
