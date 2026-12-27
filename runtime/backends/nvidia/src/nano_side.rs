// =============================================================================
// File: nano_side.rs
// Description: A second stream of a Nano stage, whose launches run beside the default stream's between two points of a pass.
// Example: side.fork()?; program.launch(&grid, &args, side.stream()?.as_deref())?; side.end()?; side.join()?;
// =============================================================================

use super::error;
use crate::driver::{Card, Event, Stream, StreamKind};
use crate::engine::{EngineError, target_of};
use crate::kernel::Target;
use std::sync::{Arc, Mutex, MutexGuard};

/// Whether a layer's expert branch and small launches run beside its attention. They do on the RTX 3090. The GB10 loses by
/// it: the experts and the recurrence's matrices each read near the memory's full rate, so both grow by more than
/// the time they share, 54 tok/s for one client of MXFP4 against 59 with the experts beside the shared branch alone
/// (`evidence/TF-P02-142/nvidia-several-matrices-in-one-launch-20261227.md`, section 2).
pub(super) const fn forks_early(target: Target) -> bool {
    !matches!(target, Target::Sm121a)
}

/// What runs beside the default stream, or on it where [`Self::beside_attention`] has none. In a recorded row the two
/// events alone order its launches with the others, so no launch of either road waits for memory alone. Launched one by one
/// they are in order with everything on the default stream, for the stream is a blocking one: a row that fails between the
/// two events leaves nothing that a wait for the card would miss.
pub(super) struct SideRoad(Option<Road>);

struct Road {
    begun: Event,
    done: Event,
    stream: Mutex<Stream>,
    /// What a test holds one of the two streams back with.
    #[cfg(test)]
    late: late::Late,
}

impl SideRoad {
    pub(super) fn new(card: &Arc<Card>) -> Result<Self, EngineError> {
        Ok(Self(Some(Road {
            begun: card.create_event()?,
            done: card.create_event()?,
            stream: Mutex::new(card.create_stream(StreamKind::blocking())?),
            #[cfg(test)]
            late: late::Late::new(card)?,
        })))
    }

    /// A road whose launches run beside those of the default stream one by one too, which waits for every blocking stream by
    /// itself. A wait for the card misses this stream before [`Self::join`], so its owner also calls [`Self::settle`].
    pub(super) fn apart(card: &Arc<Card>) -> Result<Self, EngineError> {
        let mut own = Self::new(card)?;
        if let Some(road) = &mut own.0 {
            road.stream = Mutex::new(card.create_stream(StreamKind::non_blocking())?);
        }
        Ok(own)
    }

    /// A road for launches beside the attention, the default stream itself where the target does not fork so early.
    pub(super) fn beside_attention(card: &Arc<Card>) -> Result<Self, EngineError> {
        if forks_early(target_of(card)?) {
            Self::new(card)
        } else {
            Ok(Self(None))
        }
    }

    /// Start a road behind what the default stream has queued. What goes to [`Self::stream`] from here to [`Self::end`] runs
    /// beside the default stream's own work, up to [`Self::join`].
    pub(super) fn fork(&self) -> Result<(), EngineError> {
        let Some(road) = &self.0 else { return Ok(()) };
        road.begun.record(None)?;
        let stream = road.stream()?;
        stream.wait_event(&road.begun)?;
        #[cfg(test)]
        road.late.hold(&stream)?;
        Ok(())
    }

    /// The road's stream, `None` where that is the default one.
    pub(super) fn stream(&self) -> Result<Option<MutexGuard<'_, Stream>>, EngineError> {
        self.0.as_ref().map(Road::stream).transpose()
    }

    pub(super) fn end(&self) -> Result<(), EngineError> {
        let Some(road) = &self.0 else { return Ok(()) };
        Ok(road.done.record(Some(&*road.stream()?))?)
    }

    /// Make the default stream wait for the road that [`Self::end`] ended.
    pub(super) fn join(&self) -> Result<(), EngineError> {
        let Some(road) = &self.0 else { return Ok(()) };
        Ok(road.done.hold_default()?)
    }

    /// Wait for everything that the road's stream has, also where a launch failed between [`Self::fork`] and [`Self::end`] and
    /// no event says so.
    pub(super) fn settle(&self) -> Result<(), EngineError> {
        let Some(road) = &self.0 else { return Ok(()) };
        Ok(road.stream()?.synchronize()?)
    }
}

impl Road {
    fn stream(&self) -> Result<MutexGuard<'_, Stream>, EngineError> {
        self.stream.lock().map_err(error)
    }
}

/// A slow program behind every fork, on the stream that a test names. Only the pace of the card puts the launches of the two
/// streams in an order that no event states, and a stream that comes late breaks such an order every time.
#[cfg(test)]
pub(in crate::nano_arena) mod late {
    use super::{Arc, Card, EngineError, Stream, Target, error, target_of};
    use crate::driver::{LoadedKernel, ModuleMap};
    use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
    use crate::engine::e;
    use crate::kernel::LaunchConfig;
    use std::sync::Mutex;

    /// Which stream comes late at every fork.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::nano_arena) enum Side {
        Neither,
        Beside,
        Default,
    }

    static LATE: Mutex<Side> = Mutex::new(Side::Neither);

    /// Every road that is made while `work` runs has that stream late. The roads of one card test are its own.
    pub(in crate::nano_arena) fn with<R>(side: Side, work: impl FnOnce() -> R) -> R {
        let set = |side| *LATE.lock().unwrap() = side;
        set(side);
        let made = work();
        set(Side::Neither);
        made
    }

    /// Clocks that a late stream waits: a card takes a millisecond or so, and a tenth of one for an attention with its
    /// products.
    const CLOCKS: u32 = 2_000_000;

    /// A lane that reads the clock until it has waited, and stores nothing.
    fn nano_late(target: Target) -> Result<PtxKernel, EmitError> {
        let mut k = KernelBuilder::new(target, "nano_late")?;
        let [began, now] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let more = k.reg(RegClass::Pred);
        k.line(format!("mov.u32 {began}, %clock;"));
        k.label("again")?;
        k.line(format!("mov.u32 {now}, %clock;"));
        k.line(format!("sub.u32 {now}, {now}, {began};"));
        k.line(format!("setp.lt.u32 {more}, {now}, {CLOCKS};"));
        k.line(format!("@{more} bra again;"));
        k.line("ret;");
        k.finish()
    }

    pub(super) struct Late {
        side: Side,
        program: Option<Arc<LoadedKernel>>,
    }

    impl Late {
        pub(super) fn new(card: &Arc<Card>) -> Result<Self, EngineError> {
            let side = *LATE.lock().map_err(error)?;
            let load = || -> Result<_, EngineError> {
                let kernel = e(nano_late(target_of(card)?))?;
                let loaded = ModuleMap::new().load(card, &kernel.descriptor, &kernel.image);
                loaded.map_err(error)
            };
            let program = (side != Side::Neither).then(load).transpose()?;
            Ok(Self { side, program })
        }

        pub(super) fn hold(&self, beside: &Stream) -> Result<(), EngineError> {
            let Some(program) = &self.program else {
                return Ok(());
            };
            let one = LaunchConfig {
                grid: [1; 3],
                block: [1; 3],
                dynamic_shared_bytes: 0,
            };
            let stream = (self.side == Side::Beside).then_some(beside);
            program.launch(&one, &[], stream).map_err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{SideRoad, late};
    use crate::driver::Driver;
    use std::time::Duration;

    /// **A road apart that never came to its end is waited for by its own wait alone.** The card's wait leaves its stream out.
    ///
    /// **Mutation.** Let [`SideRoad::settle`] wait for the card instead: the last line fails.
    #[test]
    #[ignore = "opens card 0"]
    fn a_road_that_did_not_end_is_waited_for() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let road = late::with(late::Side::Beside, || SideRoad::apart(&card)).unwrap();
        let over = card.create_event().unwrap();
        road.fork().unwrap();
        over.record(road.stream().unwrap().as_deref()).unwrap();
        card.synchronize().unwrap();
        assert!(!over.wait_within(Duration::ZERO).unwrap());
        road.settle().unwrap();
        assert!(over.wait_within(Duration::ZERO).unwrap());
    }
}
