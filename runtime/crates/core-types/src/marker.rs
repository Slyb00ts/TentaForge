// =============================================================================
// File: marker.rs
// Description: Where a marker begins in a stream that arrives in pieces, and how much of the tail
//              has to wait because it might still turn out to be one.
// Example: let hold = held_suffix_offset(text, markers);  // emit text[..hold], keep the rest
// =============================================================================

//! **One definition of "a marker may straddle a boundary".**
//!
//! Two places in this tree hold text back because a suffix of it could still turn out to be the
//! beginning of a marker: `tenta_request_runtime::detokenize::StreamingDetokenizer`, which holds
//! back for a request's stop strings, and `tenta_serving::reasoning::ReasoningSplitter`, which holds
//! back for the marker that closes a thinking model's reasoning span. The rule is the same rule and
//! it is written once, here — the same reason
//! [`crate::utf8::utf8_boundary`] exists, and for the same history: two copies of the UTF-8
//! boundary rule disagreed with each other for as long as there were two.
//!
//! Both functions take the markers as a slice and never assume there is exactly one, because a
//! request may carry several stop strings and the earliest whole match decides.

/// The earliest whole marker in `text`, as `(byte offset, index into markers)`.
///
/// "Earliest" is by position in the text and not by order in the slice: two markers that both match
/// are resolved by which one starts first, so the answer does not depend on how a caller happened to
/// order its list. A tie on position goes to the earlier marker in the slice, which is the only
/// ordering left and is stable.
///
/// An empty marker is skipped rather than matched. Every position begins one, so a caller that
/// allowed it would hold everything back forever; callers refuse it where the list is built, and
/// this function does not make that refusal impossible to reach by silently matching at zero.
#[must_use]
pub fn first_marker_match(text: &str, markers: &[impl AsRef<str>]) -> Option<(usize, usize)> {
    markers
        .iter()
        .enumerate()
        .filter(|(_, marker)| !marker.as_ref().is_empty())
        .filter_map(|(index, marker)| text.find(marker.as_ref()).map(|at| (at, index)))
        .min_by_key(|(at, index)| (*at, *index))
}

/// The byte offset from which `text` has to wait.
///
/// It is the start of the longest suffix of `text` that is a **proper** prefix of some marker. With
/// no such suffix it is `text.len()`, and the whole of it may be emitted.
///
/// Proper matters: a suffix that is a *whole* marker is not held, it is a match, and
/// [`first_marker_match`] is what answers about it. A caller that treated a whole marker as
/// something to wait for would wait for a longer marker that may never come and would never emit
/// the one it already had.
///
/// The walk is over character boundaries, so the returned offset is always a valid split point of
/// `text`.
#[must_use]
pub fn held_suffix_offset(text: &str, markers: &[impl AsRef<str>]) -> usize {
    for (offset, _) in text.char_indices() {
        let Some(suffix) = text.get(offset..) else {
            continue;
        };
        if markers.iter().any(|marker| {
            let marker = marker.as_ref();
            marker.starts_with(suffix) && marker != suffix
        }) {
            return offset;
        }
    }
    text.len()
}

#[cfg(test)]
mod tests {
    use super::{first_marker_match, held_suffix_offset};

    #[test]
    fn the_earliest_whole_marker_wins_whatever_order_the_list_is_in() {
        let text = "aa STOP bb HALT cc";
        assert_eq!(first_marker_match(text, &["HALT", "STOP"]), Some((3, 1)));
        assert_eq!(first_marker_match(text, &["STOP", "HALT"]), Some((3, 0)));
        assert_eq!(first_marker_match(text, &["nowhere"]), None);
    }

    #[test]
    fn an_empty_marker_is_skipped_rather_than_matched_at_zero() {
        assert_eq!(first_marker_match("abc", &["", "bc"]), Some((1, 1)));
        assert_eq!(held_suffix_offset("abc", &[""]), 3);
    }

    #[test]
    fn only_a_proper_prefix_is_held() {
        // "</th" could still become "</think>", so it waits.
        assert_eq!(held_suffix_offset("answer </th", &["</think>"]), 7);
        // The whole marker is a match, not something to wait for.
        assert_eq!(held_suffix_offset("answer </think>", &["</think>"]), 15);
        // Nothing in common with the marker: all of it is safe.
        assert_eq!(held_suffix_offset("answer", &["</think>"]), 6);
    }

    #[test]
    fn the_offset_is_always_a_character_boundary() {
        let text = "zażółć </th";
        let offset = held_suffix_offset(text, &["</think>"]);
        assert!(text.is_char_boundary(offset));
        assert_eq!(text.get(offset..), Some("</th"));
    }
}
