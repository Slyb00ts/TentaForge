// =============================================================================
// File: overlap_probe.rs
// Description: The `nvidia-tp-overlap-probe` instrument of a tensor-group rank: events at the four boundaries of every
//              layer of a prompt pass by rows (the mixer's products, its exchange, the feed-forward's products, its
//              exchange), and once a pass for each layer kind a shadow on dead buffers that times the down product
//              alone, an exchange alone on a side stream, and the two at once. One line a pass on stderr. Diagnostic,
//              never a gate figure: the shadow adds its own time to the pass it runs in, and no row it writes is read.
// Example: probe.begin(stream, rows)?; probe.mark(stream, Boundary::MixerProducts, kind)?; ...; probe.report();
// =============================================================================

use std::sync::Arc;

use super::{R, fail};
use crate::driver::{Card, Event, Stream};

/// A layer's kind as the probe sums it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ProbedLayer {
    Delta,
    Attention,
}

impl ProbedLayer {
    const fn index(self) -> usize {
        match self {
            Self::Delta => 0,
            Self::Attention => 1,
        }
    }

    const fn name(index: usize) -> &'static str {
        if index == 0 { "delta" } else { "attention" }
    }
}

/// Where in a layer a mark stands: the end of the part it closes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Boundary {
    /// The mixer's products, attention or delta rule, up to its reduce-scatter.
    MixerProducts,
    /// The mixer's reduce-scatter, the owner's add and norm, and the gather.
    MixerExchange,
    /// The feed-forward's products, up to its reduce-scatter.
    FfnProducts,
    /// The feed-forward's reduce-scatter, the owner's add and norm, and the gather.
    FfnExchange,
}

impl Boundary {
    const fn index(self) -> usize {
        match self {
            Self::MixerProducts => 0,
            Self::MixerExchange => 1,
            Self::FfnProducts => 2,
            Self::FfnExchange => 3,
        }
    }
}

/// The shadow's events of one layer kind: the product alone, the exchange alone, then both at once.
struct Shadow {
    events: [Event; 8],
    ran: bool,
}

/// One rank's probe.
pub(super) struct OverlapProbe {
    card: Arc<Card>,
    side: Stream,
    start: Event,
    /// Each event with the part it closes; `None` for the end of a shadow, which closes no part.
    marks: Vec<(Event, Option<(Boundary, ProbedLayer)>)>,
    used: usize,
    shadows: [Shadow; 2],
    rows: u32,
    open: bool,
}

impl OverlapProbe {
    pub(super) fn new(card: &Arc<Card>) -> R<Self> {
        let shadow = || -> R<Shadow> {
            let mut events = Vec::with_capacity(8);
            for _ in 0..8 {
                events.push(card.create_event().map_err(fail)?);
            }
            Ok(Shadow {
                events: events.try_into().map_err(|_| "eight events")?,
                ran: false,
            })
        };
        Ok(Self {
            card: Arc::clone(card),
            side: card
                .create_stream(crate::driver::StreamKind::blocking())
                .map_err(fail)?,
            start: card.create_event().map_err(fail)?,
            marks: Vec::new(),
            used: 0,
            shadows: [shadow()?, shadow()?],
            rows: 0,
            open: false,
        })
    }

    /// Opens a pass of `rows` rows: its first mark is timed from here.
    pub(super) fn begin(&mut self, stream: &Stream, rows: u32) -> R<()> {
        self.used = 0;
        self.rows = rows;
        self.open = true;
        for shadow in &mut self.shadows {
            shadow.ran = false;
        }
        self.start.record(Some(stream)).map_err(fail)
    }

    /// Closes the pass last opened without a report: a pass the probe does not time.
    pub(super) const fn close(&mut self) {
        self.open = false;
    }

    /// Marks the end of `boundary` of a layer of `kind` on `stream`.
    pub(super) fn mark(&mut self, stream: &Stream, boundary: Boundary, kind: ProbedLayer) -> R<()> {
        if !self.open {
            return Ok(());
        }
        self.record(stream, Some((boundary, kind)))
    }

    fn record(&mut self, stream: &Stream, part: Option<(Boundary, ProbedLayer)>) -> R<()> {
        if self.used == self.marks.len() {
            let event = self.card.create_event().map_err(fail)?;
            self.marks.push((event, part));
        }
        let mark = &mut self.marks[self.used];
        mark.1 = part;
        mark.0.record(Some(stream)).map_err(fail)?;
        self.used += 1;
        Ok(())
    }

    /// Whether the shadow of a layer of `kind` is still to run in this pass.
    pub(super) const fn shadow_due(&self, kind: ProbedLayer) -> bool {
        self.open && !self.shadows[kind.index()].ran
    }

    /// **The shadow of a layer of `kind`** on dead buffers: `product` on `stream` alone; `exchange` on the side stream
    /// alone, `stream` waiting for it; then `exchange` on the side stream and `product` on `stream` at once, `stream`
    /// waiting for both. Every rank runs it at the same layer, so the shadow's exchanges meet. Its time is in the
    /// pass's span and in no layer's part.
    pub(super) fn shadow(
        &mut self,
        stream: &Stream,
        kind: ProbedLayer,
        product: &dyn Fn() -> R<()>,
        exchange: &mut dyn FnMut(&Stream) -> R<()>,
    ) -> R<()> {
        let side = &self.side;
        let [p0, p1, x0, x1, c0, x2, x3, c1] = &self.shadows[kind.index()].events;
        p0.record(Some(stream)).map_err(fail)?;
        product()?;
        p1.record(Some(stream)).map_err(fail)?;
        side.wait_event(p1).map_err(fail)?;
        x0.record(Some(side)).map_err(fail)?;
        exchange(side)?;
        x1.record(Some(side)).map_err(fail)?;
        stream.wait_event(x1).map_err(fail)?;
        c0.record(Some(stream)).map_err(fail)?;
        side.wait_event(c0).map_err(fail)?;
        x2.record(Some(side)).map_err(fail)?;
        exchange(side)?;
        x3.record(Some(side)).map_err(fail)?;
        product()?;
        c1.record(Some(stream)).map_err(fail)?;
        stream.wait_event(x3).map_err(fail)?;
        self.shadows[kind.index()].ran = true;
        self.record(stream, None)
    }

    /// **Prints the pass last opened** once its marks have completed, and closes it; nothing when no pass is open. A
    /// driver refusal here is printed in the line's place, so a report never fails a pass.
    pub(super) fn report(&mut self) {
        if !self.open {
            return;
        }
        self.open = false;
        if let Err(why) = self.line() {
            eprintln!("tenta-backend-nvidia tp_overlap refused=\"{}\"", why.0);
        }
    }

    fn line(&self) -> R<()> {
        let Some((last, ..)) = self.marks[..self.used].last() else {
            return Ok(());
        };
        last.synchronize().map_err(fail)?;
        // [kind][boundary]: milliseconds summed over the layers, and the layers of each kind
        let mut parts = [[0.0_f64; 4]; 2];
        let mut layers = [0_usize; 2];
        let mut before = &self.start;
        for (event, part) in &self.marks[..self.used] {
            if let Some((boundary, kind)) = part {
                parts[kind.index()][boundary.index()] +=
                    f64::from(event.elapsed_ms_since(before).map_err(fail)?);
                if *boundary == Boundary::FfnExchange {
                    layers[kind.index()] += 1;
                }
            }
            before = event;
        }
        let span = f64::from(before.elapsed_ms_since(&self.start).map_err(fail)?);
        let mut line = format!(
            "tenta-backend-nvidia tp_overlap card={} rows={} span_ms={span:.3}",
            self.card.info().ordinal,
            self.rows
        );
        for (index, (part, count)) in parts.iter().zip(layers).enumerate() {
            line.push_str(&format!(
                " {}: layers={count} mixer_ms={:.3} mixer_exchange_ms={:.3} ffn_ms={:.3} ffn_exchange_ms={:.3}",
                ProbedLayer::name(index),
                part[0],
                part[1],
                part[2],
                part[3]
            ));
        }
        for (index, shadow) in self.shadows.iter().enumerate() {
            if !shadow.ran {
                continue;
            }
            let [p0, p1, x0, x1, c0, x2, x3, c1] = &shadow.events;
            c1.synchronize().map_err(fail)?;
            x3.synchronize().map_err(fail)?;
            let ms = |end: &Event, start: &Event| -> R<f32> {
                end.elapsed_ms_since(start).map_err(fail)
            };
            line.push_str(&format!(
                " shadow_{}: product_ms={:.3} exchange_ms={:.3} product_under_exchange_ms={:.3} \
                 exchange_under_product_ms={:.3}",
                ProbedLayer::name(index),
                ms(p1, p0)?,
                ms(x1, x0)?,
                ms(c1, c0)?,
                ms(x3, x2)?
            ));
        }
        eprintln!("{line}");
        Ok(())
    }
}
