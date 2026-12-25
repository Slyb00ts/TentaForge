// =============================================================================
// File: layer_prices.rs
// Description: What one layer of a prompt call takes by the call's rows and its depth in the context, as a device timed it,
//              and the layer a call under a budget stops behind (ABI 80 and 82). One copy for every engine that stops a
//              prompt pass at a layer's end.
// Example: prices.told((256, 4096), 12, spent); let to = prices.stop((from, layers), (256, 4096), budget);
// =============================================================================

//! **A price belongs to a number of rows.** One price for all was the last call's: behind the 15 rows a prompt ended with, a
//! layer of 256 rows was taken for one of 15, all 60 layers of Gemma 4 31B seemed to fit 47 ms, and the call ran whole for
//! 119. A call that ran whole told no price, so the calls behind it did the same (one R9700, 2026-12-25).
//!
//! **And to a depth**: a row's attention reads everything before it. The last 301 rows of a 28K prompt on Bielik 7B were
//! priced as 295 rows at a prompt's start, which had taken 117 ms: they ran whole and held eight decoding clients for 467
//! (Apple M5 Max, 2026-12-25).
//!
//! **A slower layer counts at once and a faster one by a quarter**, as in a tower's walk ([`crate::tower_walk`]): a segment
//! that ends late holds every decoding client. It also covers layers of two kinds: a price is that of the dearer segments, so
//! one full attention layer among sliding ones ends no segment late, and the cheap ones end theirs a little early.

use std::time::Duration;

/// The rows that share a price.
const GRAIN: usize = 16;

/// The positions up to which every depth has one price: attention over so few is a small part of a layer.
const LEAST_DEPTH: usize = 1024;

/// The depth whose prices a call takes that ends at position `end`: the power of two that holds it.
fn depth_of(end: usize) -> usize {
    end.next_power_of_two().max(LEAST_DEPTH)
}

/// The price of `rows` rows themselves among the `prices` of one depth.
fn own(prices: &[(usize, Duration)], rows: usize) -> Option<Duration> {
    prices
        .iter()
        .find(|(seen, _)| (rows..rows + GRAIN).contains(seen))
        .map(|(_, price)| *price)
}

/// **What is surely enough for `rows` rows by the `prices` of one depth**: their own price or, for rows never seen, the dearest
/// price of more rows, or as much a row as the next fewer cost if that is less.
///
/// A line between two neighbours is too little: on Gemma 4 31B 32 rows took 43 ms, 112 took 86 and 256 took 122, and 34 rows
/// ran 55 ms on a budget of 43. So is the next more rows' price alone: on Muse Glimmer 240 rows took 118 ms and the 256 of a
/// full pass 83 (one R9700, 2026-12-25).
fn enough(prices: &[(usize, Duration)], rows: usize) -> Option<Duration> {
    if let Some(price) = own(prices, rows) {
        return Some(price);
    }
    let (fewer, more) = prices.split_at(prices.partition_point(|(seen, _)| *seen < rows));
    let more = more.iter().map(|(_, price)| *price).max();
    let by_row = fewer
        .last()
        .map(|(seen, price)| price.mul_f64(rows as f64 / *seen as f64));
    match (more, by_row) {
        (Some(more), Some(by_row)) => Some(more.min(by_row)),
        (more, by_row) => more.or(by_row),
    }
}

/// **What one layer of a prompt call takes**: by depth (powers of two, least first), and there by the call's rows in whole
/// [`GRAIN`]s, fewest first.
///
/// A call is named `(rows, end)`: its rows, and the position behind its last real row, padding not counted (the greatest of a
/// packed call's runs).
#[derive(Clone, Debug, Default)]
pub struct LayerPrices(Vec<(usize, Vec<(usize, Duration)>)>);

impl LayerPrices {
    /// No price yet.
    #[must_use]
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// **`layers` layers of a call took `spent`**: a segment that stopped behind a layer, or a call that ran whole, over the
    /// layers that ran all its rows. A segment that goes on to the end is not told: it also runs the head, the picks and the
    /// commit, which would count for the few layers left to it.
    ///
    /// A first price at a depth is no less than the same rows cost at a lesser one: the segment may have held only layers that
    /// attend a window, and the next one, with a layer of full attention in it, would run late (Gemma 4 31B on the M5 Max
    /// entering 16,384 positions: 241 ms on a budget of 188).
    pub fn told(&mut self, (rows, end): (usize, usize), layers: usize, spent: Duration) {
        let Some(layer) = u32::try_from(layers)
            .ok()
            .and_then(|layers| spent.checked_div(layers))
        else {
            return;
        };
        let (rows, depth) = (rows.div_ceil(GRAIN) * GRAIN, depth_of(end));
        let at = self.0.partition_point(|(seen, _)| *seen < depth);
        let first = self
            .0
            .iter()
            .take(at)
            .filter_map(|(_, prices)| own(prices, rows))
            .fold(layer, Duration::max);
        if self.0.get(at).is_none_or(|(seen, _)| *seen != depth) {
            self.0.insert(at, (depth, Vec::new()));
        }
        let Some((_, prices)) = self.0.get_mut(at) else {
            return;
        };
        let at = prices.partition_point(|(seen, _)| *seen < rows);
        match prices.get_mut(at) {
            Some((seen, price)) if *seen == rows => {
                *price = layer.max((*price * 3 + layer) / 4);
            }
            _ => prices.insert(at, (rows, first)),
        }
    }

    /// **One layer of a call**: what is [`enough`] for its rows by the prices of its depth. At a depth never seen, what is enough
    /// at the next lesser one, as many times as this depth is greater, or at the next greater one if that is less. A layer is far
    /// from all attention, so twice the depth takes less than twice the time.
    ///
    /// Never less than the same rows cost at a lesser depth: where a full pass is cheaper than one a little shorter, a depth that
    /// saw only full passes knows too little of the shorter one. `None` before any price was told.
    #[must_use]
    pub fn of(&self, (rows, end): (usize, usize)) -> Option<Duration> {
        let depth = depth_of(end);
        let at = self.0.partition_point(|(seen, _)| *seen < depth);
        let (lesser, others) = self.0.split_at(at);
        let price = match others.first() {
            Some((seen, prices)) if *seen == depth => match own(prices, rows) {
                Some(price) => return Some(price),
                None => enough(prices, rows),
            },
            greater => {
                let greater = greater.and_then(|(_, prices)| enough(prices, rows));
                let lesser = lesser.last().and_then(|(seen, prices)| {
                    Some(enough(prices, rows)?.mul_f64(depth as f64 / *seen as f64))
                });
                greater.into_iter().chain(lesser).min()
            }
        }?;
        let seen = lesser.iter().filter_map(|(_, prices)| own(prices, rows));
        Some(seen.fold(price, Duration::max))
    }

    /// **The layer behind which a call stops** that goes on from layer `from` of `layers`: as many layers as fit `budget`, an
    /// eighth of them where none was timed yet, and one at the least.
    #[must_use]
    pub fn stop(
        &self,
        (from, layers): (usize, usize),
        call: (usize, usize),
        budget: Duration,
    ) -> usize {
        let fit = self.of(call).map_or(layers / 8, |layer| {
            usize::try_from(budget.as_nanos() / layer.as_nanos().max(1)).unwrap_or(layers)
        });
        from.saturating_add(fit.max(1)).min(layers)
    }
}

#[cfg(test)]
mod tests {
    use super::LayerPrices;
    use std::time::Duration;

    const fn us(micros: u64) -> Duration {
        Duration::from_micros(micros)
    }

    /// **A first segment of cheap layers does not price a new depth**: with segments of 23 ms a layer at one depth and a first
    /// one of 14 at the next, the segment behind it still keeps to its budget, and calls that stay cheap there bring the price
    /// down (the times are made up).
    ///
    /// **Mutation caught:** the first price at a depth taken as it was told (13 layers on a budget of 188 ms, where 8 fit).
    #[test]
    fn a_first_segment_of_cheap_layers_does_not_price_a_new_depth() {
        let mut prices = LayerPrices::new();
        prices.told((512, 16_384), 8, us(8 * 23_000));
        prices.told((512, 16_896), 5, us(5 * 14_000));
        assert_eq!(prices.of((512, 16_896)), Some(us(23_000)));
        let budget = us(188_000);
        assert_eq!(prices.stop((5, 60), (512, 16_896), budget), 13);
        prices.told((512, 16_896), 8, us(8 * 15_000));
        assert_eq!(prices.of((512, 16_896)), Some(us(21_000)));
    }

    /// **A prompt's short end says nothing of the next prompt's full call**: the served calls of 2026-12-25 on Gemma 4 31B (60
    /// layers; 15 rows took 20 ms, 256 took 119) under the budgets they were offered.
    ///
    /// **Mutation caught:** one price for every number of rows (the full call runs all 60 layers on a budget of 47 ms), or a
    /// call that ran whole not told (the next one does it again).
    #[test]
    fn a_full_call_behind_a_short_one_keeps_to_its_budget() {
        let mut prices = LayerPrices::new();
        assert_eq!(prices.stop((0, 60), (256, 768), us(47_000)), 7);
        prices.told((256, 768), 7, us(13_900));
        prices.told((15, 768), 60, us(20_000));
        assert_eq!(prices.stop((0, 60), (256, 768), us(47_000)), 23);
        assert_eq!(prices.stop((23, 60), (256, 768), us(85_000)), 60);
        assert_eq!(prices.stop((0, 60), (15, 768), us(24_000)), 60);
        // the first call a server ever saw was short
        let mut prices = LayerPrices::new();
        prices.told((15, 768), 60, us(20_000));
        assert_eq!(prices.stop((0, 60), (256, 768), us(47_000)), 8);
        // a call that ran whole on too low a price is the next one's price
        prices.told((256, 768), 60, us(119_000));
        assert_eq!(prices.stop((0, 60), (256, 768), us(47_000)), 23);
    }

    /// Rows never seen cost what the dearest more do or as much a row as the next fewer, whichever is less; a slower layer counts
    /// at once and a faster one by a quarter, and a call always gets a layer on.
    ///
    /// **Mutation caught:** a line between two seen numbers (it ends calls of few rows late), the next more rows' price alone (a
    /// full pass is cheaper than one a little shorter), the last time alone kept (a fast segment behind a pause makes the next
    /// one end late), or a budget under a layer's time answered with no layer (the call never ends).
    #[test]
    fn a_layer_is_never_priced_too_low() {
        let mut prices = LayerPrices::new();
        assert_eq!(prices.of((256, 768)), None);
        prices.told((16, 768), 10, us(3_000));
        prices.told((256, 768), 10, us(20_000));
        assert_eq!(
            [1, 16, 48, 136, 256, 512].map(|rows| prices.of((rows, 768))),
            [300, 300, 900, 2_000, 2_000, 4_000].map(|price| Some(us(price)))
        );
        prices.told((250, 768), 10, us(16_000));
        assert_eq!(prices.of((256, 768)), Some(us(1_900)));
        prices.told((256, 768), 10, us(24_000));
        assert_eq!(prices.of((256, 768)), Some(us(2_400)));
        prices.told((256, 768), 0, us(9_000));
        assert_eq!(prices.of((256, 768)), Some(us(2_400)));
        assert_eq!(prices.stop((59, 60), (256, 768), us(1)), 60);
        assert_eq!(prices.stop((12, 60), (256, 768), us(1)), 13);
        prices.told((240, 768), 10, us(33_000));
        assert_eq!(
            [224, 240, 256].map(|rows| prices.of((rows, 768))),
            [3_300, 3_300, 2_400].map(|price| Some(us(price)))
        );
    }

    /// **The end of a long prompt is not priced as the start of a short one**: the served calls of 2026-12-25 on Bielik 7B (Apple
    /// M5 Max, 40 layers; 295 rows took 117 ms at a prompt's start, 512 took 563 at 27,648) under the budget of 234 ms that the
    /// last 301 rows were offered.
    ///
    /// **Mutation caught:** one price for every depth (the 301 rows run all 40 layers), a depth never seen priced as the lesser one
    /// (its first call ends late), or full passes alone believed at a greater depth (Muse Glimmer's 240 rows run on the price of
    /// 256, which cost less).
    #[test]
    fn a_call_deep_in_the_context_is_not_priced_as_one_at_its_start() {
        let mut prices = LayerPrices::new();
        prices.told((295, 807), 40, us(117_374));
        prices.told((512, 1_024), 40, us(200_000));
        assert_eq!(prices.of((512, 1_025)), Some(us(10_000)));
        prices.told((512, 27_648), 16, us(224_757));
        assert_eq!(prices.stop((0, 40), (301, 27_949), us(234_000)), 16);
        assert_eq!(prices.stop((0, 40), (301, 813), us(234_000)), 40);
        // between two depths the lesser of both bounds, and past the greatest one as many times it
        assert_eq!(
            prices.of((512, 8_000)),
            Some(us(14_047) + Duration::from_nanos(312))
        );
        assert_eq!(
            prices.of((512, 60_000)),
            Some(us(28_094) + Duration::from_nanos(624))
        );
        let mut prices = LayerPrices::new();
        prices.told((240, 768), 1, us(1_180));
        prices.told((256, 2_048), 1, us(880));
        assert_eq!(prices.of((240, 2_048)), Some(us(1_180)));
    }
}
