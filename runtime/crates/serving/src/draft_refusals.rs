// =============================================================================
// File: draft_refusals.rs
// Description: The lines a model's refused drafts are named by on stderr: the first refusal once, with the drafter and
//              the refusal's sentence, and once that the model's speculation is prompt-lookup drafting where no draft
//              of its drafter has been answered, or none since the last ones that were.
// Example: let lines = notes.noted(Err("the device refused it"), "meta-muse-glimmer-1.5-30b-dflash2");
// =============================================================================

//! **A drafter whose drafts a device refuses is never replaced by prompt lookup silently** (TF-P02-141, AMD's phase C:
//! the pair's Q4_K step product refused every draft over an odd share, and the server drafted from the request's own
//! n-gram table, its 294 t/s read as the drafter's). A refused draft (any refusal but the ordinary `BUSY`, which is the
//! round's and never the request's) leaves that request drafting by prompt lookup
//! (`execute::Speculation::drafter_refused`); the executor of the model counts its drafts here and prints:
//!
//! - **the first refused draft of the model, once**, with the drafter's id and the refusal's own sentence;
//! - **once, that its speculation is prompt-lookup drafting, not the drafter**, where every draft asked so far has been
//!   refused (so the drafter has answered nothing), the count of refusals beside it;
//! - **once, that its last [`LOST_AFTER`] drafts were all refused**, where it had answered drafts before: a device may give a
//!   drafter back when a pass of it failed, and then it refuses every draft until the next start.
//!
//! Nothing is printed for a later refusal, so a refusing drafter costs a line or two a process, never one a token.

/// The refusals in a row after which a drafter that has answered drafts is named a second time. A refused request asks no
/// second time, so each is another request's.
const LOST_AFTER: u64 = 3;

/// **A model's drafts, answered and refused**, and which of the lines it has printed.
#[derive(Debug, Default)]
pub(crate) struct DraftRefusals {
    answered: u64,
    refused: u64,
    in_a_row: u64,
    named: bool,
    lookup_named: bool,
}

impl DraftRefusals {
    /// **Notes one draft's outcome** (`Ok` answered, `Err` the refusal's sentence) of the drafter `drafter`, and answers
    /// the lines to print for it: none, the first refusal's, and the lookup line, each once a process.
    pub(crate) fn noted(&mut self, outcome: Result<(), &str>, drafter: &str) -> Vec<String> {
        let Err(sentence) = outcome else {
            self.answered = self.answered.saturating_add(1);
            self.in_a_row = 0;
            return Vec::new();
        };
        self.refused = self.refused.saturating_add(1);
        self.in_a_row = self.in_a_row.saturating_add(1);
        let mut lines = Vec::new();
        if !self.named {
            self.named = true;
            lines.push(format!(
                "tenta drafter_refused drafter={drafter} the device refused a draft of the drafter: {sentence}"
            ));
        }
        if !self.lookup_named && self.answered == 0 {
            self.lookup_named = true;
            lines.push(format!(
                "tenta drafter_refused drafter={drafter} refused={} answered=0: this model's speculation is \
                 prompt-lookup drafting from each request's own text, not the drafter",
                self.refused
            ));
        }
        if !self.lookup_named && self.in_a_row == LOST_AFTER {
            self.lookup_named = true;
            lines.push(format!(
                "tenta drafter_refused drafter={drafter} refused={} answered={}: the drafter's last {LOST_AFTER} drafts were \
                 all refused; while it refuses, this model's speculation is prompt-lookup drafting",
                self.refused, self.answered
            ));
        }
        lines
    }

    /// The drafts refused so far.
    #[cfg(test)]
    pub(crate) const fn refused(&self) -> u64 {
        self.refused
    }
}

#[cfg(test)]
mod tests {
    use super::DraftRefusals;

    /// **A refusing drafter is named once and its lookup once, however many drafts are refused** (TF-P02-141): the first
    /// refusal answers both lines (the drafter's id and the refusal's whole sentence, then the lookup line), and the next
    /// thousand refusals answer nothing; a drafter that answered a draft before its first refusal is named and is not
    /// said to be prompt lookup until its drafts are refused in a row, which is said once; an answered draft prints nothing.
    ///
    /// **Mutation caught:** a line printed per refusal, the lookup line printed beside an answered draft, or the sentence
    /// cut.
    #[test]
    fn a_refusing_drafter_is_named_once_and_its_lookup_once() {
        let sentence = "a draft: refused (reason other: the Q4_K step product takes whole pairs of 256-column blocks)";
        let mut notes = DraftRefusals::default();
        let lines = notes.noted(Err(sentence), "meta-muse-glimmer-1.5-30b-dflash2");
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(
            lines[0].contains("drafter=meta-muse-glimmer-1.5-30b-dflash2"),
            "{}",
            lines[0]
        );
        assert!(lines[0].ends_with(sentence), "{}", lines[0]);
        assert!(lines[1].contains("prompt-lookup drafting"), "{}", lines[1]);
        assert!(lines[1].contains("refused=1 answered=0"), "{}", lines[1]);
        for _ in 0..1_000 {
            assert!(
                notes
                    .noted(Err(sentence), "meta-muse-glimmer-1.5-30b-dflash2")
                    .is_empty()
            );
        }
        assert_eq!(notes.refused(), 1_001);

        let mut answered_first = DraftRefusals::default();
        assert!(answered_first.noted(Ok(()), "d").is_empty());
        let lines = answered_first.noted(Err(sentence), "d");
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].ends_with(sentence));
        assert!(answered_first.noted(Err(sentence), "d").is_empty());
        // An answer between two refusals: the drafter is there.
        assert!(answered_first.noted(Ok(()), "d").is_empty());
        for _ in 1..super::LOST_AFTER {
            assert!(answered_first.noted(Err(sentence), "d").is_empty());
        }
        let lines = answered_first.noted(Err(sentence), "d");
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("refused=5 answered=2"), "{}", lines[0]);
        assert!(lines[0].contains("last 3 drafts were"), "{}", lines[0]);
        for _ in 0..1_000 {
            assert!(answered_first.noted(Err(sentence), "d").is_empty());
        }
    }
}
