// =============================================================================
// File: record_layout.rs
// Description: Where a seat's recurrent state and convolution window sit in the hybrid engine's state records: one record a slot, its own stride with a tail page, and the one address function every dispatch reads them through.
// Example: cargo test -p tenta-backend-amd --lib record_layout
// =============================================================================

//! **One record a slot.** A slot of the state pool (`state_pages`: a seat's own recurrence or a
//! verify shadow) is one record: the recurrent state of every recurrent layer this card walks,
//! layer after layer, then the convolution window of every such layer, then a tail page. Records
//! sit [`RecordLayout::stride`] bytes apart, so slot `i` starts at `base + i x stride`.
//!
//! **The tail page is the record's own.** The chunked delta rule keeps two state loads in flight
//! and reads up to [`STATE_TAIL_BYTES`] past the last row it walks; that read lands inside the
//! record (in its windows or its tail), never in a neighbour's bytes, so a record placed alone in
//! a reserved range with nothing mapped beside it is read without a fault (ADR-0067 step 2, the
//! memory plan's section 3.1). Before this layout the over-read was covered by one 4 KiB tail after
//! the last slot of a single buffer, which holds only while every slot is mapped.
//!
//! **Only where bytes sit changes.** Every address of a state, a window or a fold delta between two
//! seats is computed here; the kernels add what they are told to the base they are told, so a row's
//! bits do not depend on the layout.

use crate::memory::PAGE_BYTES;

/// **How far past its last row a state walk reads**: the chunked rule's second load in flight.
pub(crate) const STATE_TAIL_BYTES: u64 = 4_096;

/// **The bytes a record holds before its stride is rounded**: its states, its windows (and a routed stream's history)
/// and the tail the chunked rule reads past its last row, and at least its windows rounded up to whole copy granules
/// past its states, so a snapshot, a park or an image copies the windows' run whole ([`Self::windows_run_bytes`])
/// without reaching the next record. Where the windows are whole granules (every model but a routed stream's, whose
/// rings end on a half granule) the tail alone is past them.
const fn held_bytes(layers: usize, state_span: usize, window_span: usize, history: usize) -> u64 {
    let states = (layers as u64) * (state_span as u64) * 4;
    let windows = ((layers * window_span + history) as u64) * 4;
    let granule = super::COPY_GRANULE as u64;
    let with_tail = states + windows + STATE_TAIL_BYTES;
    let whole = states + windows.div_ceil(granule) * granule;
    if whole > with_tail { whole } else { with_tail }
}

/// **The layout of the state records of one engine on one card**: `slots` records of `layers`
/// recurrent layers, each layer `state_span` state elements and `window_span` window elements of
/// four bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RecordLayout {
    slots: usize,
    layers: usize,
    state_span: usize,
    window_span: usize,
    /// Elements of the n-gram convolution's history a routed-stream record keeps past its windows (zero for any
    /// other model): carried, cleared and copied with the windows.
    history: usize,
    align: u64,
    stride: u64,
}

impl RecordLayout {
    /// The layout of `slots` records, each rounded up to a whole number of `align` bytes (a page,
    /// or the granule a record is mapped in); `align` of zero is a page.
    #[must_use]
    pub(crate) const fn new(
        slots: usize,
        layers: usize,
        state_span: usize,
        window_span: usize,
        align: u64,
    ) -> Self {
        let align = if align == 0 { PAGE_BYTES } else { align };
        let held = held_bytes(layers, state_span, window_span, 0);
        Self {
            slots,
            layers,
            state_span,
            window_span,
            history: 0,
            align,
            stride: held.div_ceil(align) * align,
        }
    }

    /// **The layout with `history` elements of a routed stream's n-gram history past the windows** (ADR-0068): the
    /// stride grows by them, and [`Self::windows_bytes`] carries them, so every clear, snapshot and image of the
    /// windows carries the history too.
    #[must_use]
    pub(crate) const fn with_history(self, history: usize) -> Self {
        let held = held_bytes(self.layers, self.state_span, self.window_span, history);
        Self {
            history,
            stride: held.div_ceil(self.align) * self.align,
            ..self
        }
    }

    /// Offset of slot `slot`'s n-gram history: right past its last layer's window.
    #[must_use]
    pub(crate) const fn history(&self, slot: usize) -> u64 {
        self.window(slot, self.layers)
    }

    /// Records the layout holds.
    #[must_use]
    pub(crate) const fn slots(&self) -> usize {
        self.slots
    }

    /// The bytes a record is rounded up to a whole number of.
    #[must_use]
    pub(crate) const fn align(&self) -> u64 {
        self.align
    }

    /// Bytes from one record's start to the next: its state, its windows and its tail, rounded.
    #[must_use]
    pub(crate) const fn stride(&self) -> u64 {
        self.stride
    }

    /// **Bytes the records take**, every slot's whole stride; a layout of no recurrent layer holds
    /// nothing.
    #[must_use]
    pub(crate) const fn bytes(&self) -> u64 {
        if self.layers == 0 {
            0
        } else {
            self.slots as u64 * self.stride
        }
    }

    /// Offset of slot `slot`'s record from the records' base.
    #[must_use]
    pub(crate) const fn slot(&self, slot: usize) -> u64 {
        slot as u64 * self.stride()
    }

    /// Offset of recurrent layer `layer`'s state of slot `slot`.
    #[must_use]
    pub(crate) const fn state(&self, slot: usize, layer: usize) -> u64 {
        self.slot(slot) + (layer * self.state_span * 4) as u64
    }

    /// Offset of recurrent layer `layer`'s window of slot `slot`: past every layer's state.
    #[must_use]
    pub(crate) const fn window(&self, slot: usize, layer: usize) -> u64 {
        self.slot(slot) + ((self.layers * self.state_span + layer * self.window_span) * 4) as u64
    }

    /// Bytes of one slot's states, every layer's, contiguous from [`Self::state`] of layer zero.
    #[must_use]
    pub(crate) const fn states_bytes(&self) -> usize {
        self.layers * self.state_span * 4
    }

    /// Bytes of one slot's windows, every layer's, contiguous from [`Self::window`] of layer zero.
    #[must_use]
    pub(crate) const fn windows_bytes(&self) -> usize {
        self.layers * self.window_span * 4 + self.history * 4
    }

    /// **The bytes a copy of one slot's windows moves**: [`Self::windows_bytes`] rounded up to whole copy granules,
    /// the run a snapshot page, a park and a seat image carry. The round-up lies inside the record (over its tail, which
    /// no kernel writes: the chunked rule only reads it), so a copy of it moves nothing of the next record.
    #[must_use]
    pub(crate) const fn windows_run_bytes(&self) -> usize {
        self.windows_bytes().div_ceil(super::COPY_GRANULE) * super::COPY_GRANULE
    }

    /// **What a fold entry adds to its lead's state or window address** to reach slot `to`'s from
    /// slot `from`'s, at the same layer: the records' distance, wrapping as the card's add does.
    #[must_use]
    pub(crate) const fn delta(&self, from: usize, to: usize) -> u64 {
        self.slot(to).wrapping_sub(self.slot(from))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A record holds its state, its windows and the over-read, and no two records meet**: the
    /// 27B's own figures on one card (48 recurrent layers, 24 value heads of 128 x 128, a window of
    /// 3 x 10,240) give a record of 81,395,712 bytes and a tail page, a page-rounded stride of
    /// 81,399,808 and a granule-rounded one of 39 granules; every layer's state and window lies
    /// inside its own slot's stride with the tail after the last window.
    ///
    /// **Mutation caught:** a stride without the tail (the last state's over-read reaches the next
    /// record), windows addressed from the slot's start (they overlap the states), or a delta that
    /// ignores the stride.
    #[test]
    fn a_record_holds_its_state_its_windows_and_its_tail() {
        let (layers, state_span, window_span) = (48, 24 * 128 * 128, 3 * 10_240);
        let page = RecordLayout::new(4, layers, state_span, window_span, 0);
        assert_eq!(page.stride(), 81_395_712 + 4_096);
        assert_eq!(page.bytes(), 4 * (81_395_712 + 4_096));
        let granule = RecordLayout::new(4, layers, state_span, window_span, 2 << 20);
        assert_eq!(granule.stride(), 39 * (2 << 20));
        for layout in [page, granule] {
            for slot in 0..4 {
                let start = layout.slot(slot);
                let end = start + layout.stride();
                for layer in 0..layers {
                    let state = layout.state(slot, layer);
                    assert!(state >= start && state + (state_span * 4) as u64 <= end);
                    let window = layout.window(slot, layer);
                    assert!(window >= layout.state(slot, layers - 1) + (state_span * 4) as u64);
                    assert!(window + (window_span * 4) as u64 + STATE_TAIL_BYTES <= end);
                }
                // the last state's over-read stays in its own record
                let last = layout.state(slot, layers - 1) + (state_span * 4) as u64;
                assert!(last + STATE_TAIL_BYTES <= end);
                assert_eq!(
                    layout.window(slot, 0),
                    layout.state(slot, 0) + layout.states_bytes() as u64
                );
            }
            assert_eq!(layout.delta(3, 1), 0u64.wrapping_sub(2 * layout.stride()));
            assert_eq!(layout.delta(1, 3), 2 * layout.stride());
        }
        assert_eq!(RecordLayout::new(4, 0, 0, 0, 0).bytes(), 0);
    }

    /// **A routed stream's n-gram history sits past the windows, inside its own record**: Qwen4-35B-A3B's 30
    /// recurrent layers (32 value heads of 128 x 128, a window of 3 x 8,192) and a history of 9 x 8,192; the windows'
    /// bytes carry it (so every clear, snapshot and image of the windows carries it), and the tail stays the record's.
    ///
    /// **Mutation caught:** a history left out of the stride or of the windows' bytes, or one addressed over the last
    /// window.
    #[test]
    fn a_stream_record_keeps_its_history_past_the_windows() {
        let (layers, state_span, window_span, history) = (30, 32 * 128 * 128, 3 * 8_192, 9 * 8_192);
        let plain = RecordLayout::new(3, layers, state_span, window_span, 2 << 20);
        let layout = plain.with_history(history);
        assert_eq!(layout.windows_bytes(), plain.windows_bytes() + history * 4);
        for slot in 0..3 {
            let at = layout.history(slot);
            assert_eq!(
                at,
                layout.window(slot, layers - 1) + (window_span * 4) as u64
            );
            assert!(
                at + (history * 4) as u64 + STATE_TAIL_BYTES <= layout.slot(slot) + layout.stride()
            );
            assert_eq!(
                layout.window(slot, 0) + layout.windows_bytes() as u64,
                at + (history * 4) as u64
            );
        }
        assert_eq!(
            RecordLayout::new(3, layers, state_span, window_span, 2 << 20).with_history(0),
            plain
        );
    }

    /// **A record holds its windows' copy run whole**: where the windows end half a granule short (Qwen4-35B-A3B's
    /// rings) the tail holds the round-up, and where they end a few bytes past a granule (a shape no model has yet)
    /// the stride grows by what the tail cannot hold; a run of whole windows keeps the stride it had.
    ///
    /// **Mutation caught:** a stride that ignores the run (a copy of the run reaches the next record) or a run not
    /// rounded to the copy granule.
    #[test]
    fn a_record_holds_its_windows_run() {
        let granule = super::super::COPY_GRANULE;
        let qwen4 = RecordLayout::new(3, 30, 32 * 128 * 128, 3 * 8_192, 0)
            .with_history(9 * 8_192 + 10 * 4 * 128);
        assert_eq!(qwen4.windows_run_bytes(), qwen4.windows_bytes() + 4_096);
        assert_eq!(
            qwen4.stride(),
            (qwen4.states_bytes() + qwen4.windows_run_bytes()) as u64
        );
        // a history of one element: the run is a granule past the windows' last whole one, past the tail
        let odd = RecordLayout::new(3, 2, 2_048, 2_048, 0).with_history(1);
        assert_eq!(odd.windows_run_bytes() % granule, 0);
        assert!(odd.windows_run_bytes() > odd.windows_bytes() + STATE_TAIL_BYTES as usize);
        for layout in [qwen4, odd] {
            for slot in 0..3 {
                assert!(
                    layout.window(slot, 0) + layout.windows_run_bytes() as u64
                        <= layout.slot(slot) + layout.stride()
                );
            }
        }
        let whole = RecordLayout::new(3, 2, 2_048, 2_048, 0);
        assert_eq!(whole.windows_run_bytes(), whole.windows_bytes());
        assert_eq!(whole.stride(), (2 * 4_096 * 4 + 4_096) as u64);
    }
}
