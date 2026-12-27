// =============================================================================
// File: engine/token_int8.rs
// Description: Muse Glimmer's per-token INT8 road on the dense engine: the one-run Q4_K planes its products read,
//              admitted at the load, and the product that quantises a group's input once and reads it.
// Example: engine.set_token_int8(true, &arena)?;
// =============================================================================
//! **What this road computes** is the shared definition `tenta_quant::token_int8`, Meta's recipe for the INT4 release
//! and the owner's serving default (2026-12-19): before every product of the layers and the head, each input row is
//! quantised to int8 under one `f16` scale a token (`token_int8_quantize`), and a one-run `Q4_K` plane is read against
//! the codes, a run's two `fma`s in K order (`token_int8_product`). The kernels answer the definition's bits at every
//! tile, width and token count (`token_int8_tests`), so a row's bits are its own alone and in any pass; the oracle's
//! `int4-q4_k-int8` goldens hold the road (`gemma4_engine_tests`).
//!
//! **Admitted at the load, refused by name.** Every plane is read once through the shared load rule
//! (`tenta_quant::q4_k_plane_runs`, by [`Q4kRunsShape::admit`]): a block whose eight scales or minima differ is not one
//! run and refuses the road, naming the plane, its row and block. A run of layers streamed from disk, a device without
//! the matrix units and a model with no `Q4_K` planes refuse it too; nothing changes then.
//!
//! **Its scratch is the W8A8 road's three roles** (`gemma4::I8_ROLES`): the codes, the scales (one a token) and the run
//! sums, priced and kept for a Muse Glimmer load (`placement::gemma4_pass_scratch_buffers`).

use super::{ArenaView, DenseEngine, EngineProgram};
use crate::device::{KernelInput, MetalBatch, MetalView};
use crate::refusal::{AppleRefusal, AppleResult};
use crate::shape::Q4kRunsShape;
use tenta_schedule::plane::Plane;

/// **The planes the road reads**, each admitted as one-run rows, by their offset in the arena.
pub(crate) struct TokenInt8Planes {
    shapes: Vec<(u64, Q4kRunsShape)>,
    /// The widest input a product reads: the scratch's codes and run sums are cut for it.
    widest: usize,
}

impl TokenInt8Planes {
    /// The admitted shape of `plane`, if the road reads it.
    pub(crate) fn shape_of(&self, plane: Plane) -> Option<Q4kRunsShape> {
        let at = self
            .shapes
            .binary_search_by_key(&plane.offset, |(offset, _)| *offset)
            .ok()?;
        let shape = self.shapes[at].1;
        (shape.rows() as usize == plane.rows && shape.columns() as usize == plane.columns)
            .then_some(shape)
    }

    /// **The scratch a pass of `count` rows reads** ([`crate::placement::token_int8_scratch`] at the widest plane).
    pub(crate) const fn scratch(&self, count: usize) -> [usize; 3] {
        crate::placement::token_int8_scratch(self.widest, count)
    }
}

impl DenseEngine {
    /// Whether Muse Glimmer's per-token INT8 road runs ([`Self::set_token_int8`]).
    pub(crate) const fn token_int8_runs(&self) -> bool {
        self.token_int8.is_some()
    }

    /// **Turns the per-token INT8 road on or off**, when the engine is cut: on, every plane the program names
    /// (`Gemma4Program::token_int8_planes`) is admitted from `arena` as one-run rows, the planes read on several
    /// threads.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::PrecisionRefused`] naming why (no such planes, layers streamed from disk, no matrix units, a plane
    /// that is not one run), with nothing changed.
    pub(crate) fn set_token_int8(&mut self, on: bool, arena: &ArenaView<'_>) -> AppleResult<()> {
        if !on {
            self.token_int8 = None;
            return Ok(());
        }
        let refused = |why: String| {
            AppleRefusal::PrecisionRefused(format!(
                "the per-token INT8 product (Muse Glimmer's default; --prompt-precision exact and --decode-precision \
                 exact opt out) {why}"
            ))
        };
        let planes = match &self.program {
            EngineProgram::Gemma4(program) => program.token_int8_planes(),
            EngineProgram::Dense(_) => Vec::new(),
        };
        if planes.is_empty() {
            return Err(refused(
                "reads Muse Glimmer's row-major Q4_K planes, and this model has none".to_owned(),
            ));
        }
        if self.stream.is_some() {
            return Err(refused(
                "reads the resident planes, and this run streams layers from disk".to_owned(),
            ));
        }
        if !self.kernels.token_int8_serves() {
            return Err(refused(
                "runs on the matrix units, which this device lacks".to_owned(),
            ));
        }
        let views = planes
            .iter()
            .map(|plane| self.weights(arena, *plane))
            .collect::<AppleResult<Vec<MetalView<'_>>>>()?;
        let bytes: Vec<&[u8]> = views.iter().map(KernelInput::host_bytes).collect();
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let per = planes.len().div_ceil(threads.clamp(1, 16));
        let admitted: Vec<Result<(u64, Q4kRunsShape), String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = planes
                .chunks(per)
                .zip(bytes.chunks(per))
                .map(|(planes, bytes)| {
                    scope.spawn(move || {
                        planes
                            .iter()
                            .zip(bytes)
                            .map(|(plane, bytes)| {
                                let rows =
                                    u32::try_from(plane.rows).map_err(|_| "rows".to_owned())?;
                                let columns = u32::try_from(plane.columns)
                                    .map_err(|_| "columns".to_owned())?;
                                Q4kRunsShape::admit(bytes, rows, columns)
                                    .map(|shape| (plane.offset, shape))
                                    .map_err(|error| {
                                        format!("the plane at {}: {error}", plane.offset)
                                    })
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| vec![Err("a reading thread panicked".to_owned())])
                })
                .collect()
        });
        let mut shapes = admitted
            .into_iter()
            .collect::<Result<Vec<_>, String>>()
            .map_err(|why| refused(format!("cannot read {why}")))?;
        shapes.sort_by_key(|(offset, _)| *offset);
        shapes.dedup_by_key(|(offset, _)| *offset);
        let widest = planes.iter().map(|plane| plane.columns).max().unwrap_or(0);
        self.token_int8 = Some(Box::new(TokenInt8Planes { shapes, widest }));
        Ok(())
    }

    /// **Whether a product of `plane` reads the pass's codes** ([`Self::encode_token_int8_product`]): the launch that writes
    /// its input may then write the codes in place of the floats and set `token_int8_given`.
    pub(super) fn product_reads_codes(&self, plane: Plane) -> bool {
        !self.no_int8_scratch.get()
            && self
                .token_int8
                .as_ref()
                .is_some_and(|planes| planes.shape_of(plane).is_some())
    }

    /// **The per-token INT8 product of `plane`** where the road runs and reads it: the group's input quantised once
    /// (its first product clears what an earlier group quantised), then the product over the codes. `false` where the
    /// road does not read the plane (the caller then encodes another product).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_token_int8_product<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        weights: MetalView<'s>,
        plane: Plane,
        tokens: u32,
        input: usize,
        output: usize,
        convert: bool,
    ) -> AppleResult<bool> {
        // a group's first product drops what an earlier group quantised, and takes the codes the launch before it wrote
        if convert {
            self.token_int8_ready.set(self.token_int8_given.take());
        }
        let Some(shape) = self
            .token_int8
            .as_ref()
            .and_then(|planes| planes.shape_of(plane))
        else {
            return Ok(false);
        };
        let (codes, scales, sums) = self.i8_slots.get();
        let columns = shape.columns();
        // the product that quantised waits for it; one that shares the codes does not wait for the product before
        let mut ordered = convert;
        if !self.token_int8_ready.get() {
            batch.encode(move |set| {
                let ([source], [codes, sums, scales]) =
                    set.slots([input], [codes, sums, scales])?;
                self.kernels
                    .token_int8_quantize((tokens, columns), source, codes, sums, scales)
            })?;
            self.token_int8_ready.set(true);
            ordered = true;
        }
        macro_rules! product {
            () => {
                move |set| {
                    let ([codes, sums, scales], [output]) =
                        set.slots([codes, sums, scales], [output])?;
                    self.kernels
                        .token_int8_product(shape, tokens, weights, codes, sums, scales, output)
                }
            };
        }
        if ordered {
            batch.encode(product!())?;
        } else {
            batch.encode_unordered(product!())?;
        }
        Ok(true)
    }
}
