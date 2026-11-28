// =============================================================================
// File: original_parser_plan.rs
// Description: Computes checked requested Global layouts for the initial original parser vectors from one command wire.
// Example: the startup owner retains this plan before reserving the parser's original vectors.
// =============================================================================

use super::DeclaredModel;
use std::alloc::Layout;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParserPlanRefusal {
    EmptyWire,
    MissingTerminator,
    InvalidUtf8(std::str::Utf8Error),
    Overflow,
    InvalidNativeWord { index: usize },
}

pub(super) enum ParserPlanInput<'a> {
    // The approved complete argv includes argv0 and preserves the original argc/argv.
    Wire(&'a [u8]),
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "accepted ADR-0035 authenticated launch parser plan (TF-P02-068): its command-root caller on the launch-profile path is not built; the unenforced local profile does not enter it"
        )
    )]
    OriginalArguments(&'a Vec<std::ffi::OsString>),
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "accepted ADR-0035 authenticated launch parser plan (TF-P02-068): its command-root caller on the launch-profile path is not built; the unenforced local profile does not enter it"
    )
)]
pub(super) struct ParserControlPlan {
    wire_bytes: usize,
    words: usize,
    models: Layout,
    written: Layout,
    named_host_policy: Layout,
    prompt_ids: Layout,
    held_argument_vector: Option<Layout>,
    held_argument_words_bytes: Option<usize>,
    written_string_bytes: usize,
    value_string_bytes: usize,
    unnamed_model_string_bytes: usize,
    string_copy_sites: usize,
    requested_argument_vector: Option<Layout>,
    requested_argument_words_bytes: Option<usize>,
}

impl ParserControlPlan {
    pub(super) fn for_original_input(
        input: ParserPlanInput<'_>,
    ) -> Result<Self, ParserPlanRefusal> {
        let mut words = 0_usize;
        let mut wire_bytes = 0_usize;
        let mut word_bytes = 0_usize;
        let mut written_string_bytes = 0_usize;
        let mut written_string_sites = 0_usize;
        let mut held_argument_words_bytes = None;
        let held_argument_vector;
        let requested_argument_vector;
        let requested_argument_words_bytes;
        match input {
            ParserPlanInput::Wire(wire) => {
                if wire.is_empty() {
                    return Err(ParserPlanRefusal::EmptyWire);
                }
                if wire.last() != Some(&0) {
                    return Err(ParserPlanRefusal::MissingTerminator);
                }
                std::str::from_utf8(wire).map_err(ParserPlanRefusal::InvalidUtf8)?;
                wire_bytes = wire.len();
                for word in wire[..wire.len() - 1].split(|byte| *byte == 0) {
                    words = words.checked_add(1).ok_or(ParserPlanRefusal::Overflow)?;
                    word_bytes = word_bytes
                        .checked_add(word.len())
                        .ok_or(ParserPlanRefusal::Overflow)?;
                    if word.starts_with(b"--") {
                        written_string_bytes = written_string_bytes
                            .checked_add(word.len())
                            .ok_or(ParserPlanRefusal::Overflow)?;
                        written_string_sites = written_string_sites
                            .checked_add(1)
                            .ok_or(ParserPlanRefusal::Overflow)?;
                    }
                }
                held_argument_vector = None;
                requested_argument_vector = Some(
                    Layout::array::<std::ffi::OsString>(words)
                        .map_err(|_| ParserPlanRefusal::Overflow)?,
                );
                requested_argument_words_bytes = Some(word_bytes);
            }
            ParserPlanInput::OriginalArguments(arguments) => {
                if arguments.is_empty() {
                    return Err(ParserPlanRefusal::EmptyWire);
                }
                let mut held_words = 0_usize;
                for (index, word) in arguments.iter().enumerate() {
                    let value = word
                        .to_str()
                        .ok_or(ParserPlanRefusal::InvalidNativeWord { index })?;
                    words = words.checked_add(1).ok_or(ParserPlanRefusal::Overflow)?;
                    word_bytes = word_bytes
                        .checked_add(value.len())
                        .ok_or(ParserPlanRefusal::Overflow)?;
                    wire_bytes = wire_bytes
                        .checked_add(value.len())
                        .and_then(|bytes| bytes.checked_add(1))
                        .ok_or(ParserPlanRefusal::Overflow)?;
                    held_words = held_words
                        .checked_add(word.capacity())
                        .ok_or(ParserPlanRefusal::Overflow)?;
                    if value.starts_with("--") {
                        written_string_bytes = written_string_bytes
                            .checked_add(value.len())
                            .ok_or(ParserPlanRefusal::Overflow)?;
                        written_string_sites = written_string_sites
                            .checked_add(1)
                            .ok_or(ParserPlanRefusal::Overflow)?;
                    }
                }
                requested_argument_vector = None;
                requested_argument_words_bytes = None;
                held_argument_words_bytes = Some(held_words);
                held_argument_vector = Some(
                    Layout::array::<std::ffi::OsString>(arguments.capacity())
                        .map_err(|_| ParserPlanRefusal::Overflow)?,
                );
            }
        }
        // A model word can produce its name and path; other value words produce at most one copy.
        let value_string_bytes = word_bytes
            .checked_mul(2)
            .ok_or(ParserPlanRefusal::Overflow)?;
        let unnamed_model_string_bytes = words
            .checked_mul(super::serve::LOCAL_MODEL.len())
            .ok_or(ParserPlanRefusal::Overflow)?;
        let string_copy_sites = words
            .checked_mul(3)
            .and_then(|sites| sites.checked_add(written_string_sites))
            .ok_or(ParserPlanRefusal::Overflow)?;
        let models =
            Layout::array::<DeclaredModel>(words).map_err(|_| ParserPlanRefusal::Overflow)?;
        let written = Layout::array::<String>(words).map_err(|_| ParserPlanRefusal::Overflow)?;
        let named_host_policy =
            Layout::array::<(String, String)>(words).map_err(|_| ParserPlanRefusal::Overflow)?;
        let prompt_ids =
            Layout::array::<usize>(wire_bytes).map_err(|_| ParserPlanRefusal::Overflow)?;
        Ok(Self {
            wire_bytes,
            words,
            models,
            written,
            named_host_policy,
            prompt_ids,
            held_argument_vector,
            held_argument_words_bytes,
            written_string_bytes,
            value_string_bytes,
            unnamed_model_string_bytes,
            string_copy_sites,
            requested_argument_vector,
            requested_argument_words_bytes,
        })
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "accepted ADR-0035 authenticated launch parser plan (TF-P02-068): its command-root caller on the launch-profile path is not built; the unenforced local profile does not enter it"
        )
    )]
    pub(super) fn requested_layout_subset_bytes(&self) -> Option<usize> {
        self.models
            .size()
            .checked_add(self.written.size())?
            .checked_add(self.named_host_policy.size())?
            .checked_add(self.prompt_ids.size())
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "accepted ADR-0035 authenticated launch parser plan (TF-P02-068): its command-root caller on the launch-profile path is not built; the unenforced local profile does not enter it"
        )
    )]
    pub(super) fn held_argument_layouts(&self) -> Option<(Layout, usize)> {
        Some((self.held_argument_vector?, self.held_argument_words_bytes?))
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "accepted ADR-0035 authenticated launch parser plan (TF-P02-068): its command-root caller on the launch-profile path is not built; the unenforced local profile does not enter it"
        )
    )]
    pub(super) fn requested_argument_copies(&self) -> Option<(Layout, usize, usize)> {
        Some((
            self.requested_argument_vector?,
            self.requested_argument_words_bytes?,
            self.words.checked_add(1)?,
        ))
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "accepted ADR-0035 authenticated launch parser plan (TF-P02-068): its command-root caller on the launch-profile path is not built; the unenforced local profile does not enter it"
        )
    )]
    pub(super) fn requested_string_copies(&self) -> Option<(usize, usize)> {
        let bytes = self
            .written_string_bytes
            .checked_add(self.value_string_bytes)?
            .checked_add(self.unnamed_model_string_bytes)?;
        Some((bytes, self.string_copy_sites))
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "accepted ADR-0035 authenticated launch parser plan (TF-P02-068): its command-root caller on the launch-profile path is not built; the unenforced local profile does not enter it"
        )
    )]
    pub(super) fn original_frame_layout<I>(&self) -> Layout {
        Layout::new::<super::original_parser::OriginalParserPartial<I>>()
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "accepted ADR-0035 authenticated launch parser plan (TF-P02-068): its command-root caller on the launch-profile path is not built; the unenforced local profile does not enter it"
        )
    )]
    pub(super) fn word_bound(&self) -> usize {
        self.words
    }
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "accepted ADR-0035 authenticated launch parser plan (TF-P02-068): its command-root caller on the launch-profile path is not built; the unenforced local profile does not enter it"
        )
    )]
    pub(super) fn wire_bound(&self) -> usize {
        self.wire_bytes
    }
    pub(super) fn model_bound(&self) -> usize {
        self.words
    }
    pub(super) fn written_bound(&self) -> usize {
        self.words
    }
    pub(super) fn named_host_policy_bound(&self) -> usize {
        self.words
    }
    pub(super) fn prompt_id_bound(&self) -> usize {
        self.wire_bytes
    }
}

#[cfg(test)]
mod input_backing_tests {
    use super::{ParserControlPlan, ParserPlanInput};

    #[test]
    fn ordinary_invocation_keeps_actual_argument_capacity_separate_from_new_requests() {
        let mut arguments = Vec::with_capacity(32);
        for value in [
            "tenta",
            "run",
            "--model",
            "model.gguf",
            "--prompt",
            "1,2",
            "--positions",
            "8",
        ] {
            let mut word = std::ffi::OsString::with_capacity(128);
            word.push(value);
            arguments.push(word);
        }
        let vector = arguments.as_ptr();
        let first_word = arguments[0].as_encoded_bytes().as_ptr();
        let held_words = arguments.iter().map(|word| word.capacity()).sum::<usize>();
        let plan =
            ParserControlPlan::for_original_input(ParserPlanInput::OriginalArguments(&arguments))
                .expect("the actual ordinary invocation plan");
        let (held_vector, held_word_bytes) = plan
            .held_argument_layouts()
            .expect("the original owned input backings");
        assert_eq!(
            held_vector.size(),
            arguments.capacity() * std::mem::size_of::<std::ffi::OsString>()
        );
        assert_eq!(held_word_bytes, held_words);
        assert!(plan.requested_argument_copies().is_none());
        assert_eq!(plan.word_bound(), arguments.len());
        assert_eq!(arguments.as_ptr(), vector);
        assert_eq!(arguments[0].as_encoded_bytes().as_ptr(), first_word);
        assert_eq!(
            plan.original_frame_layout::<std::vec::IntoIter<std::ffi::OsString>>(),
            std::alloc::Layout::new::<
                super::super::original_parser::OriginalParserPartial<
                    std::vec::IntoIter<std::ffi::OsString>,
                >,
            >()
        );
        let (copies, sites) = plan
            .requested_string_copies()
            .expect("checked source copy demand");
        assert!(copies < held_word_bytes);
        assert!(sites >= arguments.len());
        assert!(plan.requested_layout_subset_bytes().is_some());
    }

    #[test]
    fn wire_input_does_not_invent_owned_iterator_or_word_backing() {
        let plan = ParserControlPlan::for_original_input(ParserPlanInput::Wire(
            b"tenta\0run\0--model\0model.gguf\0--prompt\x001,2\0",
        ))
        .expect("the original wire plan");
        assert!(plan.held_argument_layouts().is_none());
        let (headers, bytes, sites) = plan
            .requested_argument_copies()
            .expect("original ArgsOs request sites");
        assert_eq!(
            headers,
            std::alloc::Layout::array::<std::ffi::OsString>(plan.word_bound())
                .expect("checked header extent")
        );
        assert_eq!(bytes, plan.wire_bound() - plan.word_bound());
        assert_eq!(sites, plan.word_bound() + 1);
        assert!(plan.requested_string_copies().is_some());
        assert_eq!(plan.word_bound(), 6);
        assert_eq!(sites, 7);
        assert_eq!(
            headers.size(),
            6 * std::mem::size_of::<std::ffi::OsString>()
        );
    }
}
