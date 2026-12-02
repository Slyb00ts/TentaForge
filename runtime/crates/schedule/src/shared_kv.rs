// =============================================================================
// File: shared_kv.rs
// Description: Two rules of a model whose layers state their key/value cache one by one (ADR-0016 amendment of 2026-12-02, slice 4; Gemma 4), written once for every backend: the positions a windowed layer's query sees (decision 6, the sliding mask), and the prefill skip's rows (decision 7): from the layer past the last owning one, a pass carries only the rows whose output is read.
// Example: let low = first_visible(position, layer.widths.window); let kept = rows_read(&segments);
// =============================================================================

//! **The sliding mask (decision 6).** A query at position `p` of a layer of window `w` sees positions
//! `max(0, p + 1 - w) ..= p`, its own included; a layer without a window sees `0 ..= p`. A backend masks, it does not
//! reclaim: the keys and values outside the window stay in the pool until the shared pool's next slice gives them back.
//!
//! **The prefill skip (decision 7).** The layers from [`skip_from`] on write no keys and values, so a row whose output
//! no one reads changes nothing there: a pass carries through them only the rows [`rows_read`] names, the last row of a
//! run that asks for its logits and every verify row. Every other row's operations are its own, so the rows kept answer
//! the bits a pass carrying every row answers.

use tenta_core_types::ModelShape;

/// **The first position a query at `position` sees** through a layer of `window` (decision 6): `position + 1 - window`,
/// zero where the window reaches the start or the layer has none.
#[must_use]
pub const fn first_visible(position: usize, window: Option<usize>) -> usize {
    match window {
        Some(window) => (position + 1).saturating_sub(window),
        None => 0,
    }
}

/// **How many positions a query at `position` sees** through a layer of `window`, its own included.
#[must_use]
pub const fn visible_positions(position: usize, window: Option<usize>) -> usize {
    position + 1 - first_visible(position, window)
}

/// **The layer the prefill skip starts at**: the first layer past the last one that owns keys and values, `None` where
/// the last layer owns them (no layer to skip through) or the shape states no owning layer.
#[must_use]
pub fn skip_from(shape: &ModelShape) -> Option<usize> {
    let last_owning = (0..shape.layers)
        .rev()
        .find(|layer| shape.layer_kv(*layer).is_some_and(|kv| kv.owns(*layer)))?;
    (last_owning + 1 < shape.layers).then_some(last_owning + 1)
}

/// **Which of a segment's rows are read** past the skip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowsRead {
    /// None: a prompt chunk before the run's last, or a run that asks for no logits.
    None,
    /// The segment's last row: the last chunk of a prompt (or a decode row) whose logits are asked.
    Last,
    /// Every row: a verify segment, each row's logits read.
    Every,
}

/// **The rows a pass carries past [`skip_from`]** (decision 7), in pass order: each a segment's ordinal and the row's
/// index in the pass, for `segments` given in pass order as their row counts and what of them is read.
#[must_use]
pub fn rows_read(segments: &[(usize, RowsRead)]) -> Vec<(usize, usize)> {
    let mut kept = Vec::new();
    let mut start = 0;
    for (segment, &(rows, read)) in segments.iter().enumerate() {
        match read {
            RowsRead::None => {}
            RowsRead::Last if rows > 0 => kept.push((segment, start + rows - 1)),
            RowsRead::Last => {}
            RowsRead::Every => kept.extend((start..start + rows).map(|row| (segment, row))),
        }
        start += rows;
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::{RowsRead, first_visible, rows_read, skip_from, visible_positions};

    /// **The sliding mask**: a window of 512 sees from `p - 511` once `p` passes it, from zero before, its own position
    /// always; no window sees everything.
    ///
    /// **Mutation caught:** the window off by one (`p - w`), or its own position left out.
    #[test]
    fn a_windowed_query_sees_its_last_window_positions() {
        let window = Some(512);
        assert_eq!(first_visible(0, window), 0);
        assert_eq!(first_visible(510, window), 0);
        assert_eq!(first_visible(511, window), 0);
        assert_eq!(first_visible(512, window), 1);
        assert_eq!(first_visible(10_000, window), 9_489);
        assert_eq!(visible_positions(0, window), 1);
        assert_eq!(visible_positions(511, window), 512);
        assert_eq!(visible_positions(10_000, window), 512);
        assert_eq!(first_visible(10_000, None), 0);
        assert_eq!(visible_positions(10_000, None), 10_001);
    }

    /// **The prefill skip's rows**: a chunk before the last carries none, a last chunk its last row, a decode row
    /// itself, a verify segment every row, each at its index in the pass; and E2B's skip starts at layer 15.
    ///
    /// **Mutation caught:** a segment's start not advanced, the last row taken as the first, or a verify segment cut to
    /// its last row.
    #[test]
    fn the_skip_carries_the_rows_read() {
        let kept = rows_read(&[
            (256, RowsRead::None),
            (100, RowsRead::Last),
            (1, RowsRead::Last),
            (4, RowsRead::Every),
            (0, RowsRead::Last),
            (3, RowsRead::None),
        ]);
        assert_eq!(
            kept,
            vec![(1, 355), (2, 356), (3, 357), (3, 358), (3, 359), (3, 360)]
        );
        assert!(rows_read(&[(8, RowsRead::None)]).is_empty());
        let (e2b, _) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .remove(0);
        assert_eq!(skip_from(&e2b), Some(15));
        // a model whose every layer owns its keys and values skips nothing
        assert_eq!(
            skip_from(&tenta_execution_artifact::dense_native_shapes()[0]),
            None
        );
    }
}
