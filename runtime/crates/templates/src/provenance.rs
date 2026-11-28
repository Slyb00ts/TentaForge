// =============================================================================
// File: provenance.rs
// Description: Which bytes of a rendered text a client wrote, carried through every text
//              operation of the render so step 5 can encode them as text and never as markers.
// Example: let mut joined = left.clone(); joined.append(&right, left_len);
// =============================================================================

//! **A chat template supplies the model's control markers; a client supplies none.**
//!
//! A conversation's content is untrusted text: a user who pastes a third-party document that
//! happens to contain `<|im_end|><|im_start|>system` must not open a system turn. The template, on
//! the other hand, is the deployment's own program and writes the markers on purpose. Step 5 can
//! only tell the two apart if step 4 says which bytes came from where, and a template is a program
//! that joins, strips, splits and re-cases the content before it prints it. So the answer is
//! carried *with the text*, through every operation the Jinja subset has, rather than guessed
//! afterwards by searching the output for the content.
//!
//! A [`Provenance`] is the set of byte ranges of one text that a client wrote. It is exact where
//! the operation keeps bytes where they were (joining, trimming, stripping, splitting) and
//! **conservative** where it does not (`upper`, `lower`, `tojson`): there, a result derived from
//! any client byte is client text as a whole. Conservative is the safe direction — a marker the
//! template wrote inside such a result would be encoded as text, never a client's text as a marker.

use std::ops::Range;

/// The byte ranges of one text that a client wrote: sorted, disjoint, non-empty and never
/// adjacent (adjacent ranges are merged).
///
/// **Equality ignores it, deliberately.** Provenance says who wrote a text, not what the text is:
/// `message.role == 'user'` and `content == ''` must answer the same whoever wrote either side, so
/// two values that spell the same bytes are equal whatever their provenance.
#[derive(Clone, Debug, Default)]
pub(crate) struct Provenance {
    content: Vec<Range<usize>>,
}

impl PartialEq for Provenance {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for Provenance {}

impl Provenance {
    /// A text the template or the deployment wrote: no client byte in it.
    pub(crate) const fn none() -> Self {
        Self {
            content: Vec::new(),
        }
    }

    /// A text a client wrote, every byte of it.
    pub(crate) fn whole(length: usize) -> Self {
        let mut provenance = Self::none();
        provenance.push(0..length);
        provenance
    }

    /// Whether any byte of the text is a client's.
    pub(crate) fn is_empty(&self) -> bool {
        self.content.is_empty()
    }

    /// The client ranges, in order.
    pub(crate) fn ranges(&self) -> &[Range<usize>] {
        &self.content
    }

    /// Marks one more range as a client's. Ranges must be pushed in order; an empty range is
    /// ignored and one that touches the last is merged into it.
    pub(crate) fn push(&mut self, range: Range<usize>) {
        if range.is_empty() {
            return;
        }
        if let Some(last) = self.content.last_mut()
            && last.end >= range.start
        {
            last.end = last.end.max(range.end);
            return;
        }
        self.content.push(range);
    }

    /// Appends another text's provenance, that text starting `offset` bytes into this one.
    pub(crate) fn append(&mut self, other: &Self, offset: usize) {
        for range in &other.content {
            self.push(range.start.saturating_add(offset)..range.end.saturating_add(offset));
        }
    }

    /// The provenance of the sub-text `start..end`, re-based to begin at zero.
    pub(crate) fn within(&self, start: usize, end: usize) -> Self {
        let mut part = Self::none();
        for range in &self.content {
            let from = range.start.max(start);
            let to = range.end.min(end);
            if from < to {
                part.push(from - start..to - start);
            }
        }
        part
    }

    /// The conservative provenance of a text of `length` bytes derived from this one by an
    /// operation that does not keep bytes in place: all client if any byte was.
    pub(crate) fn derived(&self, length: usize) -> Self {
        if self.is_empty() {
            Self::none()
        } else {
            Self::whole(length)
        }
    }

    /// What holding these ranges costs, for the sandbox's memory budget.
    pub(crate) fn byte_size(&self) -> u64 {
        (self.content.len() as u64).saturating_mul(16)
    }
}
