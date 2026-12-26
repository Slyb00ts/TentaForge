// =============================================================================
// File: nano/plan.rs
// Description: Where every NemoChonk Nano tensor lies in the sealed arena, and the coefficients the host passes inline:
//              read once at the cut from the metadata, each name held to its shape and to a type the products decode.
// Example: let plan = NanoPlan::read(&metadata, &geometry, arena, (weights_base, constants_base))?;
// =============================================================================

use tenta_execution_artifact::{
    CONSTANTS_SPAN_KIND, NANO_MTP_BLOCK, NanoMtpHead, NanoRowGeometry, ResidentMetadata,
    WEIGHTS_SPAN_KIND, nano_mtp_tensor_name, nemochonk_branches,
};

use crate::device::{MetalBuffer, MetalView};
use crate::error::MetalError;
use crate::nano_price::{
    BLOCKS, CHANNELS, DENSE_WIDE, EXPERTS, INDEX, INDEX_SIDES, LATENT_CHANNELS, MODEL_WIDTH,
    RECURRENT_HEADS, SIDE_WIDTH, SIDES, STREAMS, VOCABULARY, WIDE, coded_type,
};
use crate::refusal::{AppleRefusal, AppleResult};

use super::products;

/// One tensor in the arena: rows of `width` columns behind one another, `stride` bytes a row, in its GGUF type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NanoPlace {
    /// Its first byte in the arena.
    pub(super) at: usize,
    pub(super) code: u32,
    pub(super) width: usize,
    pub(super) rows: usize,
    pub(super) stride: usize,
}

impl NanoPlace {
    pub(super) const fn bytes(self) -> usize {
        self.rows * self.stride
    }

    /// The tensor's bytes, bound where they lie.
    pub(super) fn view(self, arena: &MetalBuffer) -> Result<MetalView<'_>, MetalError> {
        MetalView::new(arena, self.at, self.bytes())
    }
}

/// The coefficients of the three streams, and the gain of the row they mix into.
#[derive(Clone, Copy, Debug)]
pub(super) struct StreamsRead {
    pub(super) mix: [f32; STREAMS],
    pub(super) gain: NanoPlace,
}

/// Three source coefficients a stream, and what an update weighs in each.
#[derive(Clone, Copy, Debug)]
pub(super) struct StreamsWrite {
    pub(super) mix: [f32; STREAMS * STREAMS],
    pub(super) gain: [f32; STREAMS],
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Recurrent {
    /// `q`, `k`, `v`, `beta`, `alpha` and `gate`, all products of the block's input.
    pub(super) project: [NanoPlace; 6],
    pub(super) convolution: NanoPlace,
    pub(super) bias: NanoPlace,
    pub(super) decay: NanoPlace,
    pub(super) norm: NanoPlace,
    pub(super) output: NanoPlace,
}

/// A layer norm's gain and bias, widened as the index's definition takes them.
pub(super) type NormPair = [Vec<f64>; 2];

#[derive(Debug)]
pub(super) struct Sparse {
    /// `q`, `k`, `v` and the index key, all products of the block's input.
    pub(super) project: [NanoPlace; 4],
    pub(super) output: NanoPlace,
    /// Past [`crate::nano_price::LIMIT`] positions: what the index is asked with, and the weights of its heads.
    pub(super) ask: NanoPlace,
    pub(super) gate: NanoPlace,
    pub(super) key_norm: NormPair,
    pub(super) query_norm: NormPair,
}

#[derive(Debug)]
pub(super) enum NanoAttention {
    Recurrent(Box<Recurrent>),
    Sparse(Box<Sparse>),
}

#[derive(Debug)]
pub(super) struct RoutedFeed {
    /// The experts read the streams before the attention's update reaches them.
    pub(super) read: StreamsRead,
    pub(super) router: NanoPlace,
    pub(super) reduce: NanoPlace,
    pub(super) shared: [NanoPlace; 2],
    pub(super) experts: [NanoPlace; 2],
    pub(super) gain: NanoPlace,
    pub(super) expand: NanoPlace,
    pub(super) bias: Vec<f32>,
}

#[derive(Debug)]
pub(super) enum NanoBranch {
    Dense([NanoPlace; 2]),
    Routed(Box<RoutedFeed>),
}

#[derive(Debug)]
pub(super) struct NanoFeed {
    pub(super) read: StreamsRead,
    pub(super) branch: NanoBranch,
    pub(super) write: StreamsWrite,
}

impl NanoFeed {
    /// The first matrix its rows go through.
    pub(super) const fn up(&self) -> NanoPlace {
        match &self.branch {
            NanoBranch::Dense([up, _]) => *up,
            NanoBranch::Routed(own) => own.shared[0],
        }
    }
}

#[derive(Debug)]
pub(super) struct PlannedBlock {
    pub(super) read: StreamsRead,
    pub(super) attention: NanoAttention,
    pub(super) write: StreamsWrite,
    pub(super) feed: Option<NanoFeed>,
}

impl PlannedBlock {
    pub(super) fn routed(&self) -> Option<&RoutedFeed> {
        match &self.feed {
            Some(NanoFeed {
                branch: NanoBranch::Routed(routed),
                ..
            }) => Some(routed),
            _ => None,
        }
    }
}

/// **Every place and coefficient a pass needs.** It borrows nothing: a pass is handed the arena beside it.
#[derive(Debug)]
pub(super) struct NanoPlan {
    pub(super) blocks: Vec<PlannedBlock>,
    pub(super) head: StreamsRead,
    pub(super) output: NanoPlace,
    pub(super) embedding: NanoPlace,
}

fn refused(reason: String) -> AppleRefusal {
    AppleRefusal::NotComputed(format!("NemoChonk Nano on the Apple GPU: {reason}"))
}

/// **The plan of the model's own prediction head** (`tenta_schedule::nemochonk::mtp_hidden`): a sparse block with a routed feed,
/// as the target's are, over one residual. It lies in the first of the three streams, and nothing is ever written to the others.
#[derive(Debug)]
pub(super) struct NanoHeadPlan {
    /// The residual of a normed embedding with the normed readout before it.
    pub(super) join: NanoPlace,
    /// The gains of those two norms.
    pub(super) gains: [Vec<f32>; 2],
    pub(super) block: PlannedBlock,
    /// What the target's output matrix multiplies, and the head reads in the place of the target's readout for its next draft.
    pub(super) readout: StreamsRead,
}

/// Where a tensor begins in its arena, and how its rows are stored.
type Stored = (usize, NanoRowGeometry);

/// The tensors by name, over the arena they were sealed in.
struct Directory<'a> {
    find: &'a dyn Fn(&str) -> AppleResult<Stored>,
    arena: &'a MetalBuffer,
    /// Whether the blocks run over one residual, so no tensor mixes any.
    alone: bool,
}

/// The mix of a read, and of a write, where one residual stands for the three.
const FIRST_STREAM: [f32; STREAMS] = [1., 0., 0.];
const EACH_STREAM: [f32; STREAMS * STREAMS] = [1., 0., 0., 0., 1., 0., 0., 0., 1.];

impl Directory<'_> {
    /// `name` where its file's layout places it, its shape held to `[width, rows]`.
    fn place(&self, name: &str, [width, rows]: [usize; 2]) -> AppleResult<NanoPlace> {
        let (at, geometry) = (self.find)(name)?;
        if (geometry.columns, geometry.rows) != (width as u64, rows as u64) {
            return Err(refused(format!(
                "{name} holds {} rows of {}, the model has {rows} of {width}",
                geometry.rows, geometry.columns
            )));
        }
        let place = NanoPlace {
            at,
            code: geometry.ggml_type,
            width,
            rows,
            stride: usize::try_from(geometry.stride).map_err(|_| AppleRefusal::OutOfRange)?,
        };
        // the view holds the range to the arena once, here
        place.view(self.arena).map_err(AppleRefusal::Device)?;
        Ok(place)
    }

    /// A matrix a product multiplies: of a type the kernels decode.
    fn matrix(&self, name: &str, shape: [usize; 2]) -> AppleResult<NanoPlace> {
        let place = self.place(name, shape)?;
        products::admit(place).map_err(|reason| refused(format!("{name}: {reason}")))?;
        Ok(place)
    }

    /// A tensor a kernel binds as it lies: plain `f32`.
    fn plain(&self, name: &str, shape: [usize; 2]) -> AppleResult<NanoPlace> {
        let place = self.place(name, shape)?;
        if place.code != 0 {
            return Err(refused(format!(
                "{name} is of GGUF type {}, its kernel reads f32",
                place.code
            )));
        }
        Ok(place)
    }

    /// A small tensor the host keeps: `f32` or `bf16`, every value finite.
    fn values(&self, name: &str, [width, rows]: [usize; 2]) -> AppleResult<Vec<f32>> {
        let place = self.place(name, [width, rows])?;
        let bytes = place
            .view(self.arena)
            .map_err(AppleRefusal::Device)?
            .as_bytes();
        let values = match place.code {
            0 => super::floats(bytes),
            30 => super::embed::widened(bytes),
            other => {
                return Err(refused(format!(
                    "{name} is of GGUF type {other}, the host reads f32 or bf16"
                )));
            }
        };
        if values.len() != width * rows || !values.iter().all(|v| v.is_finite()) {
            return Err(refused(format!("{name} holds a value that is not finite")));
        }
        Ok(values)
    }

    fn few<const N: usize>(&self, name: &str, shape: [usize; 2]) -> AppleResult<[f32; N]> {
        self.values(name, shape)?
            .try_into()
            .map_err(|_| AppleRefusal::OutOfRange)
    }

    fn reading(&self, mix: &str, gain: &str) -> AppleResult<StreamsRead> {
        Ok(StreamsRead {
            mix: if self.alone {
                FIRST_STREAM
            } else {
                self.few(mix, [STREAMS, 1])?
            },
            gain: self.plain(gain, [MODEL_WIDTH, 1])?,
        })
    }

    fn residual(&self, mix: &str, gain: &str) -> AppleResult<StreamsWrite> {
        if self.alone {
            return Ok(StreamsWrite {
                mix: EACH_STREAM,
                gain: FIRST_STREAM,
            });
        }
        Ok(StreamsWrite {
            mix: self.few(mix, [STREAMS, STREAMS])?,
            gain: self.few(gain, [STREAMS, 1])?,
        })
    }

    fn norm(&self, prefix: &str, width: usize) -> AppleResult<NormPair> {
        let side = |side: &str| -> AppleResult<Vec<f64>> {
            let values = self.values(&format!("{prefix}.{side}"), [width, 1])?;
            Ok(values.into_iter().map(f64::from).collect())
        };
        Ok([side("weight")?, side("bias")?])
    }

    fn recurrent(&self, block: usize) -> AppleResult<Recurrent> {
        let name = |part: &str| format!("blk.{block}.{part}");
        let project = |part: &str, rows| self.matrix(&name(part), [MODEL_WIDTH, rows]);
        Ok(Recurrent {
            project: [
                project("attn_q.weight", 3072)?,
                project("attn_k.weight", 9216)?,
                project("attn_v.weight", 4608)?,
                project("ssm_beta.weight", 3 * RECURRENT_HEADS)?,
                project("ssm_alpha.weight", RECURRENT_HEADS)?,
                project("attn_gate.weight", RECURRENT_HEADS * 64)?,
            ],
            convolution: self.plain(&name("ssm_conv1d.weight"), [4, CHANNELS])?,
            bias: self.plain(&name("ssm_dt.bias"), [RECURRENT_HEADS, 1])?,
            decay: self.plain(&name("ssm_a.weight"), [RECURRENT_HEADS, 1])?,
            norm: self.plain(&name("ssm_norm.weight"), [RECURRENT_HEADS * 64, 1])?,
            output: self.matrix(
                &name("attn_output.weight"),
                [RECURRENT_HEADS * 64, MODEL_WIDTH],
            )?,
        })
    }

    fn sparse(&self, block: usize) -> AppleResult<Sparse> {
        let name = |part: &str| format!("blk.{block}.{part}");
        let project = |part: &str, rows| self.matrix(&name(part), [MODEL_WIDTH, rows]);
        Ok(Sparse {
            project: [
                project("attn_q.weight", SIDES * SIDE_WIDTH)?,
                project("attn_k.weight", SIDE_WIDTH)?,
                project("attn_v.weight", SIDE_WIDTH)?,
                project("indexer.attn_k.weight", INDEX)?,
            ],
            output: self.matrix(
                &name("attn_output.weight"),
                [SIDES * SIDE_WIDTH, MODEL_WIDTH],
            )?,
            ask: project("indexer.attn_q_b.weight", INDEX_SIDES * INDEX)?,
            gate: project("indexer.proj.weight", INDEX_SIDES)?,
            key_norm: self.norm(&name("indexer.k_norm"), INDEX)?,
            query_norm: self.norm(&name("indexer.q_norm"), MODEL_WIDTH)?,
        })
    }

    fn routed(&self, block: usize) -> AppleResult<RoutedFeed> {
        let name = |part: &str| format!("blk.{block}.{part}");
        let matrix = |part: &str, shape| self.matrix(&name(part), shape);
        let experts = |part: &str, [width, rows]: [usize; 2]| {
            let place = self.matrix(&name(part), [width, EXPERTS * rows])?;
            products::admit_experts(place)
                .map_err(|reason| refused(format!("{}: {reason}", name(part))))?;
            // where the seal laid the bank in an order of its own
            let code = crate::nano_order::laid(place.code, width == WIDE);
            AppleResult::Ok(NanoPlace { code, ..place })
        };
        Ok(RoutedFeed {
            read: self.reading(
                &name("hc_moe_read.weight"),
                &name("ffn_pre_exp_norm.weight"),
            )?,
            router: matrix("ffn_gate_inp.weight", [MODEL_WIDTH, EXPERTS])?,
            reduce: matrix("ffn_latent_down.weight", [MODEL_WIDTH, LATENT_CHANNELS])?,
            shared: [
                matrix("ffn_up_shexp.weight", [MODEL_WIDTH, WIDE])?,
                matrix("ffn_down_shexp.weight", [WIDE, MODEL_WIDTH])?,
            ],
            experts: [
                experts("ffn_up_exps.weight", [LATENT_CHANNELS, WIDE])?,
                experts("ffn_down_exps.weight", [WIDE, LATENT_CHANNELS])?,
            ],
            gain: self.plain(&name("ffn_routed_norm.weight"), [LATENT_CHANNELS, 1])?,
            expand: matrix("ffn_latent_up.weight", [LATENT_CHANNELS, MODEL_WIDTH])?,
            bias: self.values(&name("exp_probs_b.bias"), [EXPERTS, 1])?,
        })
    }

    /// Block `block`, its attention `sparse` or a recurrence, and its feed-forward none, dense or routed.
    fn block(&self, block: usize, (sparse, feed): (bool, u32)) -> AppleResult<PlannedBlock> {
        let name = |part: &str| format!("blk.{block}.{part}");
        let branch = match feed {
            0 => None,
            1 => Some(NanoBranch::Dense([
                self.matrix(&name("ffn_up.weight"), [MODEL_WIDTH, DENSE_WIDE])?,
                self.matrix(&name("ffn_down.weight"), [DENSE_WIDE, MODEL_WIDTH])?,
            ])),
            2 => Some(NanoBranch::Routed(Box::new(self.routed(block)?))),
            other => return Err(refused(format!("block {block} has feed-forward {other}"))),
        };
        // a sparse block's host turn is its route's, so one without a route has no turn
        if sparse && !matches!(branch, Some(NanoBranch::Routed(_))) {
            return Err(refused(format!("block {block} is sparse and not routed")));
        }
        let feed = match branch {
            None => None,
            Some(branch) => Some(NanoFeed {
                read: self.reading(&name("hc_ffn_read.weight"), &name("ffn_norm.weight"))?,
                branch,
                write: self.residual(&name("hc_ffn_mix.weight"), &name("hc_ffn_write.weight"))?,
            }),
        };
        Ok(PlannedBlock {
            read: self.reading(&name("hc_attn_read.weight"), &name("attn_norm.weight"))?,
            attention: if sparse {
                NanoAttention::Sparse(Box::new(self.sparse(block)?))
            } else {
                NanoAttention::Recurrent(Box::new(self.recurrent(block)?))
            },
            write: self.residual(&name("hc_attn_mix.weight"), &name("hc_attn_write.weight"))?,
            feed,
        })
    }
}

impl NanoPlan {
    /// **The plan of a sealed model**: `bases` is where its weights span and its constants span begin in `arena`.
    ///
    /// # Errors
    ///
    /// By tensor name: one that is missing, of another shape, outside the arena, or of a type no kernel here decodes.
    pub(super) fn read(
        metadata: &ResidentMetadata,
        geometry: &[NanoRowGeometry],
        arena: &MetalBuffer,
        bases: (usize, usize),
    ) -> AppleResult<Self> {
        let find = |name: &str| {
            let mut sources = metadata.sources.iter().zip(geometry);
            let (source, geometry) = sources
                .find(|(source, _)| source.name == name)
                .ok_or_else(|| refused(format!("the metadata places no {name}")))?;
            let base = match source.destination_span {
                WEIGHTS_SPAN_KIND => bases.0,
                CONSTANTS_SPAN_KIND => bases.1,
                other => return Err(refused(format!("{name} lies in span {other}"))),
            };
            let at = usize::try_from(source.destination_offset).ok();
            let at = at.and_then(|offset| offset.checked_add(base));
            Ok((at.ok_or(AppleRefusal::OutOfRange)?, *geometry))
        };
        let directory = Directory {
            find: &find,
            arena,
            alone: false,
        };
        let blocks = (0..BLOCKS)
            .map(|block| {
                let branches = nemochonk_branches(block)
                    .ok_or_else(|| refused(format!("the schedule has no block {block}")))?;
                directory.block(block, branches)
            })
            .collect::<AppleResult<Vec<_>>>()?;
        let held = |sparse: bool| {
            blocks
                .iter()
                .filter(|block| matches!(block.attention, NanoAttention::Sparse(_)) == sparse)
                .count()
        };
        if (held(false), held(true))
            != (
                crate::nano_price::RECURRENT_BLOCKS,
                crate::nano_price::SPARSE_BLOCKS,
            )
        {
            return Err(refused(
                "the schedule places other sparse blocks".to_owned(),
            ));
        }
        Ok(Self {
            blocks,
            head: directory.reading("hc_head_read.weight", "output_norm.weight")?,
            output: directory.matrix("output.weight", [MODEL_WIDTH, VOCABULARY])?,
            embedding: directory.place("token_embd.weight", [MODEL_WIDTH, VOCABULARY])?,
        })
    }

    /// **The matrices a decode row takes over 16-bit codes** where the plan asks them (ADR-0050 amendment of 2026-12-23 on
    /// the 16-bit decode), and its expert banks: all but the rates', the router and the index's.
    pub(super) fn coded(&self) -> CodedParts {
        coded_parts(&self.blocks, self.output)
    }

    /// **Every matrix a pass multiplies**, and whether its input rows come as a list of expert jobs.
    pub(super) fn matrices(&self) -> Vec<(NanoPlace, bool)> {
        matrices(&self.blocks, self.output)
    }
}

impl NanoHeadPlan {
    /// **The plan of a sealed head** whose image begins at `base` in `arena`.
    ///
    /// # Errors
    ///
    /// As [`NanoPlan::read`].
    pub(super) fn read(head: &NanoMtpHead, arena: &MetalBuffer, base: usize) -> AppleResult<Self> {
        const ROUTED: (bool, u32) = (true, 2);
        let tensors = head.tensors();
        let find = |name: &str| {
            let own = tensors.iter();
            let mut own = own.filter(|own| nano_mtp_tensor_name(own.0) == name);
            let &(_, offset, geometry) = own
                .next()
                .ok_or_else(|| refused(format!("the prediction head has no {name}")))?;
            let at = usize::try_from(offset).ok();
            let at = at.and_then(|offset| offset.checked_add(base));
            Ok((at.ok_or(AppleRefusal::OutOfRange)?, geometry))
        };
        let directory = Directory {
            find: &find,
            arena,
            alone: true,
        };
        let gain = |part: &str| directory.values(&nano_mtp_tensor_name(part), [MODEL_WIDTH, 1]);
        Ok(Self {
            join: directory.matrix(
                &nano_mtp_tensor_name("nextn.eh_proj.weight"),
                [2 * MODEL_WIDTH, MODEL_WIDTH],
            )?,
            gains: [gain("nextn.enorm.weight")?, gain("nextn.hnorm.weight")?],
            block: directory.block(NANO_MTP_BLOCK as usize, ROUTED)?,
            readout: directory
                .reading("", &nano_mtp_tensor_name("nextn.shared_head_norm.weight"))?,
        })
    }

    /// [`NanoPlan::coded`] of the head.
    pub(super) fn coded(&self) -> CodedParts {
        coded_parts(std::slice::from_ref(&self.block), self.join)
    }

    /// [`NanoPlan::matrices`] of the head.
    pub(super) fn matrices(&self) -> Vec<(NanoPlace, bool)> {
        matrices(std::slice::from_ref(&self.block), self.join)
    }
}

/// Matrices a row of a pass reads whole, and pairs of expert banks.
pub(super) type CodedParts = (Vec<NanoPlace>, Vec<[NanoPlace; 2]>);

/// Of `blocks`, and of a matrix `beside` them.
fn coded_parts(blocks: &[PlannedBlock], beside: NanoPlace) -> CodedParts {
    let (mut parts, mut banks) = (vec![beside], Vec::new());
    for block in blocks {
        match &block.attention {
            NanoAttention::Recurrent(own) => {
                let [q, k, v, _, _, gate] = own.project;
                parts.extend([q, k, v, gate, own.output]);
            }
            NanoAttention::Sparse(own) => {
                let [q, k, v, _] = own.project;
                parts.extend([q, k, v, own.output]);
            }
        }
        match block.feed.as_ref().map(|feed| &feed.branch) {
            None => {}
            Some(NanoBranch::Dense(own)) => parts.extend(own),
            Some(NanoBranch::Routed(own)) => {
                parts.extend([own.reduce, own.expand].iter().chain(&own.shared));
                banks.push(own.experts);
            }
        }
    }
    parts.retain(|part| coded_type(part.code, false));
    banks.retain(|own| own.iter().all(|bank| coded_type(bank.code, true)));
    (parts, banks)
}

/// The matrices of `blocks` and one `beside` them, and which of them take expert jobs.
fn matrices(blocks: &[PlannedBlock], beside: NanoPlace) -> Vec<(NanoPlace, bool)> {
    let mut parts = vec![(beside, false)];
    for block in blocks {
        match &block.attention {
            NanoAttention::Recurrent(own) => {
                parts.extend(own.project.iter().chain([&own.output]).map(|&p| (p, false)));
            }
            NanoAttention::Sparse(own) => {
                let every = own.project.iter().chain([&own.output, &own.ask, &own.gate]);
                parts.extend(every.map(|&p| (p, false)));
            }
        }
        match block.feed.as_ref().map(|feed| &feed.branch) {
            None => {}
            Some(NanoBranch::Dense(own)) => parts.extend(own.map(|p| (p, false))),
            Some(NanoBranch::Routed(own)) => {
                let [up, down] = own.shared;
                let every = [own.router, own.reduce, own.expand, up, down];
                parts.extend(every.map(|p| (p, false)));
                parts.extend(own.experts.map(|p| (p, true)));
            }
        }
    }
    parts
}
