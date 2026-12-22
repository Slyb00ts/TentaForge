// =============================================================================
// File: nano_residual.rs
// Description: The three residual streams of one Nano row, kept on the coordinator.
// Example: ops.open(token)?; ops.advance((0, false), |ops| ops.recur(0, &seat))?;
// =============================================================================

use super::super::error;
use super::super::products::{ROW_AT, SHORTCUT_AT};
use super::{Gains, MODEL, NanoOperators, Update, WIDTH};
use crate::driver::{Arg, DeviceBuffer, DeviceView, LoadedKernel, ModuleMap};
use crate::emitter::kernels::nemochonk::residual::{
    EXPERT_WIDTH as LATENT, NANO_PACKET_BYTES, NANO_READ_BYTES, NANO_WRITE_BYTES, nano_latent,
    nano_latent_grid, nano_residual, nano_residual_grid,
};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::{EngineError, target_of};
use std::sync::Arc;
use tenta_execution_artifact::nemochonk_branches;

const ROW: usize = 4 * WIDTH;
/// Launches, read records and routed layers of one row through 40 layers.
const TURNS: usize = 73;
const READS: usize = 101;
const ROUTED: usize = 28;
const STREAMS: usize = 3 * ROW;
const CONSTANTS: usize = STREAMS + NANO_PACKET_BYTES;

/// The streams, the packet of one routed reduction and the constants.
pub(super) const WORK: usize =
    CONSTANTS + TURNS * NANO_WRITE_BYTES + READS * NANO_READ_BYTES + ROUTED * 4 * LATENT;

/// A layer and whether its feed-forward branch is meant.
pub(super) type ResidualSource = (usize, bool);
/// The coefficient and gain names of one stream combination.
type Pair = (Option<usize>, [&'static str; 2]);

/// The host half of `target_hidden` between two operators: write one update,
/// then read the rows that the next operators start from. The first turn
/// starts the streams from the embedding and has no source.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Turn {
    source: Option<ResidualSource>,
    write: Option<Pair>,
    reads: Vec<Pair>,
}

/// Every turn of one row in order. A routed layer reads its expert shortcut
/// beside the attention input, before the attention update.
fn turns() -> Option<Vec<Turn>> {
    let mut turns = Vec::with_capacity(TURNS);
    let mut source = None;
    let mut write = None;
    for id in 0..MODEL.layers {
        let (_, branch) = nemochonk_branches(id)?;
        let mut reads = vec![(Some(id), ["hc_attn_read.weight", "attn_norm.weight"])];
        if branch == 2 {
            reads.push((Some(id), ["hc_moe_read.weight", "ffn_pre_exp_norm.weight"]));
        }
        turns.push(Turn {
            source,
            write,
            reads,
        });
        source = Some((id, false));
        write = Some((Some(id), ["hc_attn_mix.weight", "hc_attn_write.weight"]));
        if branch != 0 {
            turns.push(Turn {
                source,
                write,
                reads: vec![(Some(id), ["hc_ffn_read.weight", "ffn_norm.weight"])],
            });
            source = Some((id, true));
            write = Some((Some(id), ["hc_ffn_mix.weight", "hc_ffn_write.weight"]));
        }
    }
    turns.push(Turn {
        source,
        write,
        reads: vec![(None, ["hc_head_read.weight", "output_norm.weight"])],
    });
    Some(turns)
}

/// One turn's records in the work buffer.
struct Step {
    source: Option<ResidualSource>,
    write: usize,
    read: usize,
    reads: usize,
}

/// The work buffer is an alias of room that the recurrence owns and pays for.
pub(super) struct Residual {
    steps: Vec<Step>,
    gains: [Option<usize>; MODEL.layers],
    turn: Arc<LoadedKernel>,
    latent: Arc<LoadedKernel>,
    work: DeviceBuffer,
}

fn invalid() -> EngineError {
    EngineError::from("invalid Nano residual pass")
}

fn append(
    constants: &mut Vec<u8>,
    vectors: &Gains,
    layer: Option<usize>,
    key: &str,
    count: usize,
) -> Result<(), EngineError> {
    let row = vectors
        .get(layer.unwrap_or(MODEL.layers))
        .and_then(|v| v.get(key))
        .filter(|v| v.len() == count)
        .ok_or("missing Nano residual gain")?;
    constants.extend(row.iter().flat_map(|v| v.to_le_bytes()));
    Ok(())
}

impl Residual {
    /// Copy every stream coefficient and gain that the turns use. The host
    /// vectors were decoded and checked before.
    pub(super) fn bind(work: DeviceBuffer, vectors: &Gains) -> Result<Self, EngineError> {
        let mut constants = Vec::with_capacity(WORK - CONSTANTS);
        let mut steps = Vec::with_capacity(TURNS);
        for turn in turns().ok_or_else(invalid)? {
            let write = CONSTANTS + constants.len();
            if let Some((layer, [mix, gain])) = turn.write {
                append(&mut constants, vectors, layer, mix, 9)?;
                append(&mut constants, vectors, layer, gain, 3)?;
            } else {
                constants.extend([0; NANO_WRITE_BYTES]);
            }
            let read = CONSTANTS + constants.len();
            for &(layer, [coefficients, gain]) in &turn.reads {
                append(&mut constants, vectors, layer, coefficients, 3)?;
                constants.extend([0; 4]);
                append(&mut constants, vectors, layer, gain, WIDTH)?;
            }
            steps.push(Step {
                source: turn.source,
                write,
                read,
                reads: turn.reads.len(),
            });
        }
        let mut gains = [None; MODEL.layers];
        for (id, slot) in gains.iter_mut().enumerate() {
            if nemochonk_branches(id).ok_or_else(invalid)?.1 == 2 {
                *slot = Some(CONSTANTS + constants.len());
                append(
                    &mut constants,
                    vectors,
                    Some(id),
                    "ffn_routed_norm.weight",
                    LATENT,
                )?;
            }
        }
        if work.len() != WORK || CONSTANTS + constants.len() != WORK || steps.len() != TURNS {
            return Err(invalid());
        }
        let card = work.card();
        let target = target_of(card)?;
        let modules = ModuleMap::new();
        let load = |kernel: Result<PtxKernel, EmitError>| {
            let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
            modules
                .load(card, &kernel.descriptor, &kernel.image)
                .map_err(error)
        };
        let turn = load(nano_residual(target))?;
        let latent = load(nano_latent(target))?;
        work.view(CONSTANTS, constants.len())?.write(&constants)?;
        Ok(Self {
            steps,
            gains,
            turn,
            latent,
            work,
        })
    }

    /// Queue one turn. The updates may lie where the rows go.
    fn queue(
        &self,
        index: usize,
        [update, extra]: [&DeviceView<'_>; 2],
        [row, kept]: [&DeviceView<'_>; 2],
        terms: u32,
    ) -> Result<(), EngineError> {
        let step = self.steps.get(index).ok_or_else(invalid)?;
        let streams = self.work.view(0, STREAMS)?;
        let write = self.work.view(step.write, NANO_WRITE_BYTES)?;
        let read = self.work.view(step.read, step.reads * NANO_READ_BYTES)?;
        let views = [&streams, update, extra, &write, &read, row, kept];
        let reads = step.reads as u32;
        let grid = nano_residual_grid(views.map(|v| v.len()), terms, reads).ok_or_else(invalid)?;
        let mut args = views.map(Arg::View).to_vec();
        args.extend([Arg::U32(terms), Arg::U32(reads)]);
        self.turn.launch(&grid, &args, None).map_err(error)
    }

    /// Queue the weighted, normalized sum of ten expert rows. The peers' rows
    /// come with the packet and the coordinator's are already on the card.
    pub(super) fn reduce(
        &self,
        id: usize,
        packet: &[u8],
        local: &DeviceView<'_>,
        out: &DeviceView<'_>,
    ) -> Result<(), EngineError> {
        let gain = self.gains.get(id).copied().flatten().ok_or_else(invalid)?;
        let gain = self.work.view(gain, 4 * LATENT)?;
        let target = self.work.view(STREAMS, NANO_PACKET_BYTES)?;
        let views = [&target, local, &gain, out];
        let grid = nano_latent_grid(views.map(|v| v.len())).ok_or_else(invalid)?;
        target.write(packet)?;
        self.latent
            .launch(&grid, &views.map(Arg::View), None)
            .map_err(error)
    }
}

/// One target row whose streams stay on the coordinator. Everything between
/// open and close is queued on default streams, and the operators wait only
/// where the host decides something. A nonfinite value stays in the streams
/// and is refused at the next host read, at the latest in close. An error
/// leaves the operators failed. The caller must invalidate the seat then.
impl NanoOperators {
    /// Start one row from its token and queue the first operator inputs.
    pub(super) fn open(&mut self, token: usize) -> Result<(), EngineError> {
        self.look_up(token)?;
        let source = self.lookup.output.view(0, ROW)?;
        let row = self.products.row(ROW_AT)?;
        let kept = self.products.row(SHORTCUT_AT)?;
        self.residual.queue(0, [&source; 2], [&row, &kept], 0)?;
        self.turn = Some(0);
        Ok(())
    }

    /// Run the operator that the streams wait for, write its update and read
    /// the next inputs. Any other operator is refused before it runs.
    pub(super) fn advance(
        &mut self,
        source: ResidualSource,
        operator: impl FnOnce(&mut Self) -> Result<Update, EngineError>,
    ) -> Result<(), EngineError> {
        let next = self.turn.take().ok_or_else(invalid)? + 1;
        if self.residual.steps.get(next).and_then(|s| s.source) != Some(source) {
            return Err(invalid());
        }
        let update = operator(self)?;
        let first = self.products.row(update.at)?;
        let second = self.products.row(update.extra.unwrap_or(update.at))?;
        let row = self.products.row(ROW_AT)?;
        let kept = self.products.row(SHORTCUT_AT)?;
        let terms = 1 + u32::from(update.extra.is_some());
        self.residual
            .queue(next, [&first, &second], [&row, &kept], terms)?;
        self.turn = Some(next);
        Ok(())
    }

    /// Wait for the row. The logits come first and the hidden row, which
    /// carries every earlier nonfinite value, is checked last.
    pub(super) fn close(
        &mut self,
        logits: bool,
    ) -> Result<([f32; WIDTH], Option<Vec<f32>>), EngineError> {
        if self.turn.take() != Some(TURNS - 1) {
            return Err(invalid());
        }
        let scores = if logits {
            Some(self.products.logits()?)
        } else {
            None
        };
        let hidden = self.products.fetch(ROW_AT)?;
        self.failed = false;
        Ok((hidden, scores))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::Driver;
    use crate::emitter::kernels::nemochonk::residual::NANO_LOCAL_ROW;
    use std::cell::RefCell;
    use tenta_schedule::nemochonk as schedule;

    #[derive(Debug, PartialEq)]
    enum Event {
        Vector(Option<usize>, &'static str),
        Operator(ResidualSource),
    }

    fn count(key: &str) -> usize {
        match key {
            k if k.contains("_mix.") => 9,
            k if k.starts_with("hc_") => 3,
            "ffn_routed_norm.weight" => LATENT,
            _ => WIDTH,
        }
    }

    /// The device pass takes the constants and the operators in exactly the
    /// order of the schedule's own pass over the same layers.
    #[test]
    fn turns_follow_the_schedule_of_the_target_row() {
        let events = RefCell::new(Vec::new());
        let row = vec![0.25_f32; WIDTH];
        let update = || Ok::<_, &str>(vec![0.5; WIDTH]);
        schedule::target_hidden(
            &row,
            |layer, key| {
                events.borrow_mut().push(Event::Vector(layer, key));
                Ok(&row[..count(key)])
            },
            |id, sparse, _| {
                assert_eq!(nemochonk_branches(id).unwrap().0, sparse);
                events.borrow_mut().push(Event::Operator((id, false)));
                update()
            },
            |id, _, shortcut| {
                assert_eq!(nemochonk_branches(id).unwrap().1 == 2, shortcut.is_some());
                events.borrow_mut().push(Event::Operator((id, true)));
                update()
            },
            || "refused",
        )
        .unwrap();
        let mut planned = Vec::new();
        for turn in turns().unwrap() {
            planned.extend(turn.source.map(Event::Operator));
            for (layer, keys) in turn.write.into_iter().chain(turn.reads) {
                planned.extend(keys.map(|key| Event::Vector(layer, key)));
            }
        }
        assert_eq!(planned, events.into_inner());
    }

    #[test]
    fn the_work_holds_every_record_of_the_turns() {
        let turns = turns().unwrap();
        assert_eq!(turns.len(), TURNS);
        assert_eq!(turns.iter().map(|t| t.reads.len()).sum::<usize>(), READS);
        assert!(turns.iter().all(|t| (1..=2).contains(&t.reads.len())));
        assert!(turns.iter().skip(1).all(|t| t.write.is_some()));
        assert!(turns[0].write.is_none() && turns[0].source.is_none());
        let routed = |id: &usize| nemochonk_branches(*id).unwrap().1 == 2;
        assert_eq!((0..MODEL.layers).filter(routed).count(), ROUTED);
        assert_eq!(WORK, 1_399_888);
        for bytes in [
            STREAMS,
            NANO_PACKET_BYTES,
            NANO_WRITE_BYTES,
            NANO_READ_BYTES,
        ] {
            assert!(bytes.is_multiple_of(16));
        }
    }

    struct Noise(u32);

    impl Noise {
        fn row(&mut self, count: usize, range: f32) -> Vec<f32> {
            (0..count)
                .map(|_| {
                    self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((self.0 >> 8) as f32 / (1 << 23) as f32 - 1.) * range
                })
                .collect()
        }
    }

    fn bytes(row: &[f32]) -> Vec<u8> {
        row.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn read(view: &DeviceView<'_>) -> Vec<f32> {
        let mut raw = vec![0; view.len()];
        view.read(&mut raw).unwrap();
        let words = raw.as_chunks::<4>().0;
        words.iter().map(|w| f32::from_le_bytes(*w)).collect()
    }

    fn same(a: &[f32], b: &[f32]) -> bool {
        a.iter()
            .map(|v| v.to_bits())
            .eq(b.iter().map(|v| v.to_bits()))
    }

    fn vectors(noise: &mut Noise) -> Gains {
        let mut gains = vec![std::collections::BTreeMap::new(); MODEL.layers + 1];
        for turn in turns().unwrap() {
            for (layer, keys) in turn.write.into_iter().chain(turn.reads) {
                for key in keys {
                    gains[layer.unwrap_or(MODEL.layers)]
                        .insert(key.to_owned(), noise.row(count(key), 0.75));
                }
            }
        }
        for (id, gain) in gains.iter_mut().take(MODEL.layers).enumerate() {
            if nemochonk_branches(id).unwrap().1 == 2 {
                let key = "ffn_routed_norm.weight";
                gain.insert(key.to_owned(), noise.row(count(key), 2.));
            }
        }
        gains
    }

    /// Every turn of one row and every routed reduction, bit for bit against
    /// the host functions, with updates where the operators leave them.
    #[test]
    #[ignore = "opens card 0"]
    fn turns_and_reductions_are_the_schedules_bits() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let mut noise = Noise(142);
        let gains = vectors(&mut noise);
        let residual = Residual::bind(card.alloc(WORK).unwrap(), &gains).unwrap();
        let scratch = card.alloc(SHORTCUT_AT + ROW).unwrap();
        let row = scratch.view(ROW_AT, ROW).unwrap();
        let kept = scratch.view(SHORTCUT_AT, ROW).unwrap();
        let get =
            |layer: Option<usize>, key: &str| gains[layer.unwrap_or(MODEL.layers)][key].as_slice();
        let mut streams = [[0.; WIDTH]; 3];
        // The dense, GDP, sparse and routed places.
        let places = [[61_440; 2], [6_144; 2], [16_384; 2], [46_080, 3_072]];
        for (index, turn) in turns().unwrap().iter().enumerate() {
            let place = places[index % 4];
            let updates = place.map(|at| {
                let update = noise.row(WIDTH, 3.);
                scratch
                    .view(at, ROW)
                    .unwrap()
                    .write(&bytes(&update))
                    .unwrap();
                update
            });
            let [first, second] = place.map(|at| scratch.view(at, ROW).unwrap());
            let paired = place[0] != place[1];
            // One place holds what was written there last.
            let mut update = updates[usize::from(!paired)].clone();
            let old = streams.each_ref().map(|s| s.as_slice());
            let terms = if let Some((layer, [mix, gain])) = turn.write {
                if paired {
                    for (a, b) in update.iter_mut().zip(&updates[1]) {
                        *a += b;
                    }
                }
                streams = schedule::write_streams(old, get(layer, mix), get(layer, gain), &update)
                    .unwrap();
                1 + u32::from(paired)
            } else {
                streams = [update.as_slice().try_into().unwrap(); 3];
                0
            };
            residual
                .queue(index, [&first, &second], [&row, &kept], terms)
                .unwrap();
            let found = read(&residual.work.view(0, STREAMS).unwrap());
            assert!(same(&found, streams.as_flattened()), "streams {index}");
            let now = streams.each_ref().map(|s| s.as_slice());
            for (&(layer, [coefficients, gain]), view) in turn.reads.iter().zip([&row, &kept]) {
                let expected =
                    schedule::read_streams(now, get(layer, coefficients), get(layer, gain))
                        .unwrap();
                assert!(same(&read(view), &expected), "row {index} {gain}");
            }
        }

        let local = card.alloc(10 * 4 * LATENT).unwrap();
        let local = local.view(0, local.len()).unwrap();
        for id in (0..MODEL.layers).filter(|&id| nemochonk_branches(id).unwrap().1 == 2) {
            let rows: [Vec<f32>; 10] = std::array::from_fn(|_| noise.row(LATENT, 2.));
            let mut weights: [f32; 10] = noise.row(10, 0.4).try_into().unwrap();
            weights = weights.map(f32::abs);
            weights[id % 10] = 0.;
            // The layer number picks which rows are the coordinator's own.
            let mut own = Vec::new();
            let mut peers = Vec::new();
            let mut slots = Vec::new();
            for (gate, row) in rows.iter().enumerate() {
                let (side, base) = if ((id * 37 + 11) >> gate) & 1 == 0 {
                    (&mut own, NANO_LOCAL_ROW)
                } else {
                    (&mut peers, 0)
                };
                slots.extend((base + (side.len() / (4 * LATENT)) as u32).to_le_bytes());
                side.extend(bytes(row));
            }
            local.write(&own).unwrap();
            let packet = [bytes(&weights), slots, peers].concat();
            let out = scratch.view(ROW_AT, 4 * LATENT).unwrap();
            residual.reduce(id, &packet, &local, &out).unwrap();
            let mut expected = [0.; LATENT];
            schedule::routed_output(
                &weights,
                &rows.each_ref().map(|r| r.as_slice()),
                get(Some(id), "ffn_routed_norm.weight"),
                &[0.; WIDTH],
                |x| {
                    expected = *x;
                    Ok(vec![0.; WIDTH])
                },
                || "refused",
            )
            .unwrap();
            assert!(same(&read(&out), &expected), "latent {id}");
        }
    }

    /// The host would refuse this row at once. On the card it stays visible
    /// until the next host read, whatever the operators do in between.
    #[test]
    #[ignore = "opens card 0"]
    fn a_refused_read_stays_in_the_streams() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let mut noise = Noise(7);
        let gains = vectors(&mut noise);
        let residual = Residual::bind(card.alloc(WORK).unwrap(), &gains).unwrap();
        let scratch = card.alloc(SHORTCUT_AT + ROW).unwrap();
        let row = scratch.view(ROW_AT, ROW).unwrap();
        let kept = scratch.view(SHORTCUT_AT, ROW).unwrap();
        for bad in [1e30, f32::MAX, f32::INFINITY, f32::NAN] {
            for at in [0, 511, 512, WIDTH - 1] {
                let mut update = noise.row(WIDTH, 1.);
                update[at] = bad;
                row.write(&bytes(&update)).unwrap();
                residual.queue(0, [&row; 2], [&row, &kept], 0).unwrap();
                for index in 1..TURNS {
                    row.write(&bytes(&noise.row(WIDTH, 1.))).unwrap();
                    residual.queue(index, [&row; 2], [&row, &kept], 1).unwrap();
                }
                assert!(!read(&row).iter().all(|v| v.is_finite()), "{bad} {at}");
            }
        }
    }
}
