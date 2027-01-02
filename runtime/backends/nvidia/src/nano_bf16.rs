// =============================================================================
// File: nano_bf16.rs
// Description: The plan under which a Nano prompt rounds its rows to BF16: what it covers, what it refuses and what it takes.
// Example: let (device, host) = seats.required_bytes_rounded(manifest, (12, 1), limit, host)?;
// =============================================================================

//! Under this plan the products that [`readers`] names round the rows of a prompt to BF16 and multiply them by the release's own
//! matrices (ADR-0050 amendments of 2027-01-01). Every other operator, and every decode row, keeps the exact plan's arithmetic.
//!
//! The plan is for the original release alone, on one GB10 that holds all of it. It is asked for by name and refused by name:
//! a source, a card or a seat that it does not cover before any allocation, and a weight or a scale outside the products' domain
//! ([`Bf16Domain::check`]) with the chunk that brings it, before the first program reads a weight. Nothing else is run in its place.

use super::operators::pinned;
use super::{NanoSeatPlan, NanoTargetUpload, PromptShape, branches, error, every_layer};
use crate::driver::Card;
use crate::emitter::kernels::nemochonk::bf16::experts::ExpertMatrix;
use crate::emitter::kernels::nemochonk::bf16::{Stored, bf16_weights_fit};
use crate::engine::{EngineError, target_of, target_of_capability};
use crate::kernel::Target;
use crate::loader::{GGML_BF16, GGML_MXFP4};
use std::collections::BTreeMap;
use std::sync::Arc;
use tenta_core_types::ContentHash;
use tenta_execution_artifact::{
    COMPONENT_CONSTANTS, COMPONENT_WEIGHTS, ExecutionManifest, ManifestTensorDescriptor,
    NEMOCHONK_RELEASE_SOURCE, ResidentMetadataContext,
};

/// Experts of a bank.
const EXPERTS: u64 = 512;
/// Bytes of a block of an expert: its scale, then 32 codes.
const SCALED: u64 = 17;

/// What reads a matrix of the release over rounded rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RoundedReader {
    Matrix(Stored),
    Experts(ExpertMatrix),
}

/// A matrix of a layer that reads rounded rows: its name there, what reads it, and its rows and columns. A bank of experts has those
/// of one expert.
pub(super) type RoundedMatrix = (&'static str, RoundedReader, [u32; 2]);

const MIXER: [RoundedMatrix; 5] = [
    ("attn_q", RoundedReader::Matrix(Stored::Sums), [3072, 3072]),
    ("attn_k", RoundedReader::Matrix(Stored::Sums), [9216, 3072]),
    ("attn_v", RoundedReader::Matrix(Stored::Sums), [4608, 3072]),
    (
        "attn_gate",
        RoundedReader::Matrix(Stored::Sums),
        [1536, 3072],
    ),
    (
        "attn_output",
        RoundedReader::Matrix(Stored::Sums),
        [3072, 1536],
    ),
];
const DENSE: [RoundedMatrix; 2] = [
    (
        "ffn_up",
        RoundedReader::Matrix(Stored::Activated),
        [12_288, 3072],
    ),
    (
        "ffn_down",
        RoundedReader::Matrix(Stored::Sums),
        [3072, 12_288],
    ),
];
const ROUTED: [RoundedMatrix; 6] = [
    (
        "ffn_up_shexp",
        RoundedReader::Matrix(Stored::Activated),
        [4096, 3072],
    ),
    (
        "ffn_down_shexp",
        RoundedReader::Matrix(Stored::Sums),
        [3072, 4096],
    ),
    (
        "ffn_latent_down",
        RoundedReader::Matrix(Stored::Sums),
        [768, 3072],
    ),
    (
        "ffn_latent_up",
        RoundedReader::Matrix(Stored::Sums),
        [3072, 768],
    ),
    (
        "ffn_up_exps",
        RoundedReader::Experts(ExpertMatrix::Up),
        ExpertMatrix::Up.shape(),
    ),
    (
        "ffn_down_exps",
        RoundedReader::Experts(ExpertMatrix::Down),
        ExpertMatrix::Down.shape(),
    ),
];

/// The matrices of a layer that read rounded rows. The sparse attention, the router, the rates and the vocabulary have none.
fn readers(layer: usize) -> impl Iterator<Item = RoundedMatrix> {
    let own = branches(layer).filter(|_| every_layer().contains(&layer));
    let [mixer, feeds]: [&[RoundedMatrix]; 2] = match own {
        Some((sparse, branch)) => [
            if sparse { &[] } else { &MIXER },
            match branch {
                1 => &DENSE,
                2 => &ROUTED,
                _ => &[],
            },
        ],
        None => [&[]; 2],
    };
    mixer.iter().chain(feeds).copied()
}

/// What reads the tensor of that name, where anything does over rounded rows.
pub(super) fn reader(name: &str) -> Option<RoundedReader> {
    let (layer, matrix) = name.strip_prefix("blk.")?.split_once('.')?;
    let matrix = matrix.strip_suffix(".weight")?;
    let mut own = readers(layer.parse().ok()?);
    own.find_map(|(name, reader, _)| (name == matrix).then_some(reader))
}

/// A matrix whose values the products bound.
struct Bounded {
    name: String,
    length: u64,
    reader: RoundedReader,
}

/// The matrices that the plan reads, by where they lie, and the bounds of their values.
pub(super) struct Bf16Domain(BTreeMap<(u32, u64), Bounded>);

impl Bf16Domain {
    /// Every matrix of [`readers`] in a manifest of the release.
    ///
    /// # Errors
    /// Another source, or a matrix that is missing, of another shape or of another encoding.
    pub(super) fn of(manifest: &ExecutionManifest) -> Result<Self, EngineError> {
        let tensors = &manifest.tensors;
        if tensors.is_empty()
            || tensors
                .iter()
                .any(|t| t.provenance != NEMOCHONK_RELEASE_SOURCE)
        {
            return Err(refused("the weights are not those of the original release"));
        }
        let known: BTreeMap<_, _> = tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        let mut bounded = BTreeMap::new();
        for layer in every_layer() {
            for read @ (matrix, reader, _) in readers(layer) {
                let name = format!("blk.{layer}.{matrix}.weight");
                let found = known.get(name.as_str()).copied();
                let t = found.filter(|t| fits(t, read)).ok_or_else(|| {
                    refused(&format!(
                        "{name} is not stored as the release's products read it"
                    ))
                })?;
                let length = t.length;
                let own = Bounded {
                    name,
                    length,
                    reader,
                };
                bounded.insert((t.span, t.offset), own);
            }
        }
        Ok(Self(bounded))
    }

    /// Hold the authenticated bytes of a chunk to the domain of the products that read them.
    ///
    /// # Errors
    /// A BF16 weight of `2^6` and more or that is no number, a scale over the experts' limit, or a chunk that cuts a value.
    pub(super) fn check(
        &self,
        component: u32,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), EngineError> {
        let span = match component {
            COMPONENT_WEIGHTS => 0,
            COMPONENT_CONSTANTS => 1,
            _ => return Ok(()),
        };
        let end = offset + bytes.len() as u64;
        // no two tensors overlap, so the ones that a chunk meets are the last that start before its end
        let before = self.0.range((span, 0)..(span, end)).rev();
        for (&(_, start), own) in before.take_while(|((_, start), own)| start + own.length > offset)
        {
            let first = start.max(offset);
            let last = end.min(start + own.length);
            let [from, to] = [first, last].map(|at| (at - offset) as usize);
            let part = &bytes[from..to];
            let inside = match own.reader {
                RoundedReader::Matrix(_) => {
                    (first - start).is_multiple_of(2) && bf16_weights_fit(part)
                }
                RoundedReader::Experts(expert) => {
                    let ahead = (SCALED - (first - start) % SCALED) % SCALED;
                    let scales = part.iter().skip(ahead as usize);
                    let scales: Vec<_> = scales.step_by(SCALED as usize).copied().collect();
                    expert.takes(&scales)
                }
            };
            if !inside {
                return Err(refused(&format!(
                    "{} has a value outside the products' domain in its bytes {} to {}",
                    own.name,
                    first - start,
                    last - start
                )));
            }
        }
        Ok(())
    }
}

/// Whether a tensor has the encoding and the shape that its reader takes.
fn fits(tensor: &ManifestTensorDescriptor, (_, reader, shape): RoundedMatrix) -> bool {
    let (code, matrices) = match reader {
        RoundedReader::Matrix(_) => (GGML_BF16, 1),
        RoundedReader::Experts(_) => (GGML_MXFP4, EXPERTS),
    };
    let [rows, columns] = shape.map(u64::from);
    tensor
        .nano_row_geometry()
        .is_ok_and(|own| (own.ggml_type, own.rows, own.columns) == (code, matrices * rows, columns))
}

fn refused(why: &str) -> EngineError {
    EngineError(format!("no BF16 prompt activations for Nano: {why}"))
}

/// The explicit requests for a target whose prompt reads rounded rows, with these seats. The seats' own word on the prompt's codes
/// has to be the exact plan's. No serving road asks for it yet, and a refusal never becomes another plan.
impl NanoSeatPlan {
    /// The prompt passes of the plan: blocks of rounded rows, as many of them in a pass as the seats ask for.
    fn rounded_prompt(&self) -> PromptShape {
        PromptShape::BF16.sliced(self.slices)
    }

    /// What the plan covers of a manifest on a card of that target. It reads the manifest alone.
    ///
    /// # Errors
    /// The first condition that is not met, by name.
    fn admit_rounded(
        &self,
        manifest: &ExecutionManifest,
        target: Target,
    ) -> Result<Bf16Domain, EngineError> {
        let NanoSeatPlan {
            coded_prompt,
            coded_turns,
            copies,
            ends,
            slices,
            ..
        } = self;
        let most = self.rounded_prompt().slices;
        if target != Target::Sm121a {
            return Err(refused("its products are qualified on one GB10 alone"));
        }
        if ends.is_some() {
            return Err(refused("a prompt runs on one card"));
        }
        if *slices != most {
            return Err(refused("a pass has one to eight blocks"));
        }
        if *coded_prompt || *coded_turns || copies.spans {
            return Err(refused("the plan asks for codes of the same target too"));
        }
        Bf16Domain::of(manifest)
    }

    /// [`Self::required_bytes`] under the BF16 plan for a card of `compute_capability`: every byte of it and of the host that
    /// a load takes, or the refusal that it would meet before its first allocation.
    pub fn required_bytes_rounded(
        &self,
        manifest: &ExecutionManifest,
        compute_capability: (u32, u32),
        limit: u64,
        host: u64,
    ) -> Result<(u64, u64), EngineError> {
        self.admit_rounded(manifest, target_of_capability(compute_capability)?)?;
        let shape = self.rounded_prompt();
        let (cards, host) = self.priced(manifest, &[limit], host, shape)?;
        let card = cards.first().ok_or("a Nano target of no card")?;
        Ok((*card, host))
    }

    /// [`Self::registered_pieces`] under the BF16 plan.
    pub fn registered_pieces_rounded(&self) -> Vec<u64> {
        pinned(self.rounded_prompt(), true).collect()
    }

    /// [`NanoTargetUpload::open`] under the BF16 plan. The load holds every chunk to the products' domain.
    pub fn open_rounded(
        self,
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &[u8],
        card: &Arc<Card>,
        (limit, host): (u64, u64),
    ) -> Result<NanoTargetUpload, EngineError> {
        let manifest = context.manifest.ok_or("missing Nano target manifest")?;
        // whether the manifest is the one that `address` names is asked before it is believed
        if manifest.content_address().map_err(error)? != *address {
            return Err("wrong Nano target seal address".into());
        }
        let domain = self.admit_rounded(manifest, target_of(card)?)?;
        let cards = std::slice::from_ref(card);
        let shape = self.rounded_prompt();
        let form = (self, shape, Some(domain));
        NanoTargetUpload::open_as(context, address, metadata, cards, (&[limit], host), form)
    }
}
