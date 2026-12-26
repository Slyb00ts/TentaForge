// =============================================================================
// File: tables.rs
// Description: What the cards read of a loaded NemoChonk target beside its matrices: the constants of the residual streams, the gains of the norms, the decays, and where each expert lies.
// Example: let tables = CardTables::of(&layers, &vectors, &heads, |rank, bytes| room.put(rank, bytes))?;
// =============================================================================

//! The load writes them once. The prompt blocks ([`super::block`]) and the steps ([`super::decode`]) read the same ones.
//! In a step the first card has the residual streams, and each card computes the exponents of its own heads. In a block each
//! card has some of the rows.

use super::plan::{DECAYS, ProductPair};
use super::rows::VISIT_WORDS;
use super::step::OWN_EXPERT_BYTES;
use super::target::{
    ExpertLayer, Forward, RecurrentLayer, TargetLayer, TokenMixer, Vectors, vector,
};
use super::{LATENT_WORDS, NANO, PAIR_CARDS, STREAM_WORDS, own_experts, refused};
use std::io;
use std::ops::Range;
use tenta_execution_artifact::NEMOCHONK_EXPERTS;

/// The most visits of the streams: one behind each branch, and the start.
const VISITS: usize = 2 * NANO.layers + 1;
/// Bytes of the constants of one visit, as they lie behind each other.
const VISIT_BYTES: usize = align(VISIT_WORDS * 4);
/// Bytes of an expert's entry: on each card of a pair the address of its up and of its down projection.
const PLACE_BYTES: usize = PAIR_CARDS * 16;
/// Codes of an index row, each of which has a gain and a bias.
const INDEX_CODES: usize = 128;

/// Where the next table begins.
pub(super) const fn align(bytes: usize) -> usize {
    bytes.next_multiple_of(256)
}

/// A bound on the bytes of the tables of the card `rank` of so many.
pub(super) const fn table_bytes(rank: usize, cards: usize) -> usize {
    let norm = 2 * align(INDEX_CODES * 4);
    let own = align(own_experts(rank, cards) * OWN_EXPERT_BYTES);
    let reads = VISITS * (VISIT_BYTES + 2 * align(STREAM_WORDS * 4));
    let rows = 2 * align(STREAM_WORDS * 4) + align(LATENT_WORDS * 4);
    // Of all heads, for a card that steps them alone.
    let decays = align(DECAYS * STREAM_WORDS * 4) + 2 * align(DECAYS * 4);
    let first = if rank == 0 {
        align(NEMOCHONK_EXPERTS * (4 + PLACE_BYTES))
    } else {
        0
    };
    reads + NANO.layers * (norm + own + rows + decays + first)
}

/// A visit's constants and the gains of its reads.
#[derive(Clone, Copy, Debug)]
pub(super) struct VisitPlace {
    pub(super) constants: u64,
    pub(super) gain: u64,
    /// The gain of the read of the experts and the router, where the next branch belongs to a routed layer.
    pub(super) shortcut: Option<u64>,
}

/// The tables of one layer, by address. Those it has no use for are zero, or missing.
#[derive(Clone, Debug, Default)]
pub(super) struct LayerTables {
    /// The gain and the bias of the norm in front of the index's query matrix, on every card.
    pub(super) asking: Vec<[u64; 2]>,
    /// The gain and the bias of the norm of an index row, on every card.
    pub(super) stored: Vec<[u64; 2]>,
    /// The weights, the biases and the decays of the heads of each card that steps some, on that card.
    pub(super) decays: Vec<[u64; 3]>,
    /// How far behind the lowest one the two projections of each own expert lie, on each card of a pair.
    pub(super) experts: Vec<u64>,
    /// The gain of the experts' sum, on every card.
    pub(super) gain: Vec<u64>,
    /// The corrections of their scores, and where each expert lies, on the first card.
    pub(super) corrections: u64,
    pub(super) places: u64,
}

pub(super) struct CardTables {
    /// The visits in their order, on every card: the start, then one behind each branch.
    pub(super) visits: Vec<Vec<VisitPlace>>,
    pub(super) layers: Vec<LayerTables>,
}

/// Writes bytes to the next place among a card's tables and answers the address.
type Put<'a> = &'a mut dyn FnMut(usize, &[u8]) -> io::Result<u64>;

fn words(put: Put<'_>, rank: usize, words: &[f32]) -> io::Result<u64> {
    let bytes = words.iter().flat_map(|word| word.to_le_bytes());
    put(rank, &bytes.collect::<Vec<_>>())
}

impl CardTables {
    /// The tables of `layers` for cards that step `heads` of the recurrent ones.
    ///
    /// # Errors
    ///
    /// A layer without one of its vectors, an expert on no card, or a refusal of `put`.
    pub(super) fn of(
        layers: &[TargetLayer],
        vectors: &[Vectors],
        heads: &[Range<usize>],
        put: Put<'_>,
    ) -> io::Result<Self> {
        let visits = (0..heads.len()).map(|rank| visits(rank, layers, vectors, put));
        let visits = visits.collect::<io::Result<_>>()?;
        let layers = layers.iter().map(|layer| {
            let mut tables = LayerTables::default();
            match &layer.attention {
                TokenMixer::Sparse(layer) => {
                    for rank in 0..heads.len() {
                        let norm = &layer.norm;
                        let gain = words(put, rank, &norm.gain)?;
                        tables.stored.push([gain, words(put, rank, &norm.bias)?]);
                        let asking = &layer.asking;
                        let gain = words(put, rank, &asking.gain)?;
                        tables.asking.push([gain, words(put, rank, &asking.bias)?]);
                    }
                }
                TokenMixer::Recurrent(layer) => tables.decays = decays(layer, put)?,
            }
            if let Forward::Routed(layer) = &layer.forward {
                for rank in 0..heads.len() {
                    tables.gain.push(words(put, rank, &layer.gain)?);
                }
                tables.corrections = words(put, 0, &layer.bias)?;
                tables.places = put(0, &places(layer)?)?;
                for (rank, bank) in layer.banks.iter().enumerate() {
                    tables
                        .experts
                        .push(put(rank, &bank.offsets(&layer.experts)?)?);
                }
            }
            Ok(tables)
        });
        Ok(Self {
            layers: layers.collect::<io::Result<_>>()?,
            visits,
        })
    }
}

fn decays(layer: &RecurrentLayer, put: Put<'_>) -> io::Result<Vec<[u64; 3]>> {
    let homes = layer.homes.iter().enumerate().map(|(rank, home)| {
        let Range { start, end } = home.heads;
        let whole = &layer.decays;
        if start >= end || end > DECAYS {
            return Err(refused("the decays of no or too many heads"));
        }
        Ok([
            words(
                put,
                rank,
                &whole.alpha[start * STREAM_WORDS..end * STREAM_WORDS],
            )?,
            words(put, rank, &whole.bias[start..end])?,
            words(put, rank, &whole.decay[start..end])?,
        ])
    });
    homes.collect()
}

/// For each expert the addresses of its two projections on each card of a pair, zero on the one that does not have it.
fn places(layer: &ExpertLayer) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(layer.experts.len() * PLACE_BYTES);
    for ProductPair { up, down } in &layer.experts {
        let mut entry = [[0u64; 2]; PAIR_CARDS];
        *entry
            .get_mut(up.rank)
            .ok_or_else(|| refused("an expert on no card"))? = [up.weights, down.weights];
        bytes.extend(entry.iter().flatten().flat_map(|word| word.to_le_bytes()));
    }
    Ok(bytes)
}

/// The visits of the streams, whose tables lie on the card `rank`.
fn visits(
    rank: usize,
    layers: &[TargetLayer],
    vectors: &[Vectors],
    put: Put<'_>,
) -> io::Result<Vec<VisitPlace>> {
    let last = NANO.layers;
    let own = |id: usize, key: &str| vector(vectors, id, key, 3);
    let gain = |id: usize, key: &str| vector(vectors, id, key, STREAM_WORDS);
    // The start adds nothing. Behind a branch the streams mix and take its row, and then the next branch reads them: its
    // coefficients and its gain, and those of the experts' row beside an attention.
    let mut changes = vec![None];
    let mut reads = Vec::with_capacity(VISITS);
    for (id, layer) in layers.iter().enumerate() {
        let shortcut = if matches!(layer.forward, Forward::Routed(_)) {
            Some((
                own(id, "hc_moe_read.weight")?,
                gain(id, "ffn_pre_exp_norm.weight")?,
            ))
        } else {
            None
        };
        let read = (
            own(id, "hc_attn_read.weight")?,
            gain(id, "attn_norm.weight")?,
        );
        reads.push((read, shortcut));
        changes.push(Some((id, "hc_attn_mix.weight", "hc_attn_write.weight")));
        if !matches!(layer.forward, Forward::None) {
            let read = (own(id, "hc_ffn_read.weight")?, gain(id, "ffn_norm.weight")?);
            reads.push((read, None));
            changes.push(Some((id, "hc_ffn_mix.weight", "hc_ffn_write.weight")));
        }
    }
    let read = (
        own(last, "hc_head_read.weight")?,
        gain(last, "output_norm.weight")?,
    );
    reads.push((read, None));
    let mut visits = Vec::with_capacity(reads.len());
    for (change, ((read, gain), shortcut)) in changes.into_iter().zip(reads) {
        let mut row = Vec::with_capacity(VISIT_WORDS);
        match change {
            Some((id, mix, write)) => {
                row.extend_from_slice(vector(vectors, id, mix, 9)?);
                row.extend_from_slice(vector(vectors, id, write, 3)?);
            }
            None => row.resize(12, 0.),
        }
        row.extend_from_slice(read);
        row.extend_from_slice(shortcut.map_or(&[0.; 3], |(read, _)| read));
        visits.push(VisitPlace {
            constants: words(put, rank, &row)?,
            gain: words(put, rank, gain)?,
            shortcut: { shortcut }
                .map(|(_, gain)| words(put, rank, gain))
                .transpose()?,
        });
    }
    Ok(visits)
}
