// =============================================================================
// File: sampled_picker.rs
// Description: The sampled pick kernel (`sampled_pick_f32`) with the parameter and record buffers it needs, held by an
//              engine beside its logits: the picks of chosen logits rows under their own sampling parameters, made on
//              the card and answered as the four words of `SampledPickRepr`.
// Example: let picks = picker.pick(&stream, &logits, vocabulary, &[(0, params)])?;
// =============================================================================

use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceBuffer, Function, LoadedModule, Stream};
use crate::emitter::kernels::sampled_pick::{
    PARAMS_BYTES, SAMPLED_RECORD_BYTES, launch_config, params_record, sampled_pick_f32,
    sampled_soft_cap_f32, soft_cap_launch_config,
};
use crate::engine::{EngineError, fail};
use crate::kernel::Target;
use tenta_device::plugin::repr::SamplingParamsRepr;

type R<T> = Result<T, EngineError>;

/// The sampled pick kernel and the buffers of its launches.
pub(crate) struct SampledPicker {
    function: Function,
    _module: Arc<LoadedModule>,
    /// The soft-cap pass over capped records' rows (ABI 71), launched before the pick where a record carries a cap.
    soft_cap: Function,
    _soft_cap_module: Arc<LoadedModule>,
    params: DeviceBuffer,
    records: DeviceBuffer,
    capacity: usize,
    /// Rows lent from the host (a tensor group's whole rows), allocated on the first use.
    lent: Option<DeviceBuffer>,
}

impl SampledPicker {
    /// A picker for launches of up to `capacity` rows.
    ///
    /// # Errors
    /// An emitter or driver refusal.
    pub(crate) fn new(card: &Arc<Card>, target: Target, capacity: usize) -> R<Self> {
        let kernel = sampled_pick_f32(target).map_err(fail)?;
        let module = card.load_ptx(kernel.image.text()).map_err(fail)?;
        let cap = sampled_soft_cap_f32(target).map_err(fail)?;
        let cap_module = card.load_ptx(cap.image.text()).map_err(fail)?;
        Ok(Self {
            function: module.function(&kernel.descriptor.name).map_err(fail)?,
            _module: module,
            soft_cap: cap_module.function(&cap.descriptor.name).map_err(fail)?,
            _soft_cap_module: cap_module,
            params: crate::engine::step_zeros(card, PARAMS_BYTES * capacity)?,
            records: crate::engine::step_zeros(card, SAMPLED_RECORD_BYTES * capacity)?,
            capacity,
            lent: None,
        })
    }

    /// **The sampled picks of whole rows lent from the host**, `rows[j]` under `params[j]`: the rows are copied to the
    /// card, picked by the same kernel as rows the engine computed, so the records are the same bits. The room for
    /// the rows is allocated at the first call and grows only when a call is wider.
    ///
    /// # Errors
    /// Rows of different widths, more rows than the picker holds, or a driver refusal (an allocation too).
    pub(crate) fn pick_lent(
        &mut self,
        stream: &Stream,
        rows: &[&[f32]],
        params: &[SamplingParamsRepr],
    ) -> R<Vec<[u32; 4]>> {
        let width = rows.first().map_or(0, |row| row.len());
        if rows.len() != params.len() || rows.iter().any(|row| row.len() != width) {
            return Err(EngineError(
                "lent rows of different widths or without their parameters".into(),
            ));
        }
        let bytes = rows.len() * width * 4;
        if self.lent.as_ref().is_none_or(|room| room.len() < bytes) {
            self.lent = Some(self.params.card().alloc(bytes.max(16)).map_err(fail)?);
        }
        let room = self.lent.as_ref().ok_or("lent rows without room")?;
        for (at, row) in rows.iter().enumerate() {
            let words: Vec<u8> = row.iter().flat_map(|value| value.to_le_bytes()).collect();
            room.view(at * width * 4, width * 4)
                .map_err(fail)?
                .write(&words)
                .map_err(fail)?;
        }
        let jobs: Vec<(u32, SamplingParamsRepr)> = params
            .iter()
            .enumerate()
            .map(|(at, entry)| (at as u32, *entry))
            .collect();
        self.pick(stream, room, width as u32, &jobs)
    }

    /// Whether the room for `rows` lent rows of `width` is held, allocating it if not; the error is the allocation's.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn reserve_lent(&mut self, rows: usize, width: usize) -> R<()> {
        let bytes = rows * width * 4;
        if self.lent.as_ref().is_none_or(|room| room.len() < bytes) {
            self.lent = Some(self.params.card().alloc(bytes.max(16)).map_err(fail)?);
        }
        Ok(())
    }

    /// **The sampled picks of the listed rows**, `(row of the logits, parameters of that row)` each, in order: one
    /// block a row on `stream` behind what is queued there, waited for, and the records read. Each record is
    /// `SampledPickRepr::of_row` of the row under its parameters, bit for bit. `width` is the row's width. A record
    /// that carries a soft-cap (ABI 71) caps its row in place, so the row holds the capped values afterwards.
    ///
    /// # Errors
    /// More rows than the picker holds, a row named twice in a launch where a record carries a soft-cap (the soft-cap
    /// pass caps each record's row in place), or a driver refusal.
    pub(crate) fn pick(
        &self,
        stream: &Stream,
        logits: &DeviceBuffer,
        width: u32,
        picks: &[(u32, SamplingParamsRepr)],
    ) -> R<Vec<[u32; 4]>> {
        if picks.len() > self.capacity {
            return Err(EngineError(format!(
                "{} sampled rows are outside the {} the picker holds",
                picks.len(),
                self.capacity
            )));
        }
        let capped = tenta_device::plugin::repr::any_soft_cap(
            &picks.iter().map(|(_, params)| *params).collect::<Vec<_>>(),
        );
        if capped {
            let mut rows: Vec<u32> = picks.iter().map(|(row, _)| *row).collect();
            rows.sort_unstable();
            if rows.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(EngineError(
                    "a capped launch names a row twice: the soft-cap pass caps each record's row in place"
                        .into(),
                ));
            }
        }
        let Some(launch) = launch_config(picks.len() as u32) else {
            return Ok(Vec::new());
        };
        let records: Vec<u8> = picks
            .iter()
            .flat_map(|(row, params)| params_record(params, *row))
            .collect();
        self.params
            .view(0, records.len())
            .map_err(fail)?
            .write(&records)
            .map_err(fail)?;
        if capped {
            let cap_launch =
                soft_cap_launch_config(picks.len() as u32, width).ok_or("soft-cap launch")?;
            self.soft_cap.launch(
                cap_launch.grid,
                cap_launch.block,
                0,
                &[Arg::Ptr(logits), Arg::Ptr(&self.params), Arg::U32(width)],
                Some(stream),
            )?;
        }
        self.function.launch(
            launch.grid,
            launch.block,
            0,
            &[
                Arg::Ptr(logits),
                Arg::Ptr(&self.params),
                Arg::Ptr(&self.records),
                Arg::U32(width),
            ],
            Some(stream),
        )?;
        stream.synchronize().map_err(fail)?;
        let mut bytes = vec![0u8; SAMPLED_RECORD_BYTES * picks.len()];
        self.records
            .view(0, bytes.len())
            .map_err(fail)?
            .read(&mut bytes)
            .map_err(fail)?;
        Ok(bytes
            .as_chunks::<SAMPLED_RECORD_BYTES>()
            .0
            .iter()
            .map(|record| {
                let word = |at: usize| {
                    u32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]])
                };
                [word(0), word(4), word(8), word(12)]
            })
            .collect())
    }
}
