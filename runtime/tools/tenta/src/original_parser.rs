// =============================================================================
// File: original_parser.rs
// Description: Retains the original argument iterator, decoded partial fields and first parser outcome through command startup.
// Example: OriginalParserPartial::holding(words).parse_original();
// =============================================================================

use super::*;
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParserControlStop {
    Plan(super::original_parser_plan::ParserPlanRefusal),
    Allocation,
    ExcessCapacity,
    Reentry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParserGrowthSite {
    Models,
    WrittenFlags,
    NamedHostPolicy,
}

pub(super) struct PendingDeclaredModel {
    pub(super) name: Option<String>,
    pub(super) path: Option<PathBuf>,
    pub(super) first_io_error: Option<io::Error>,
    pub(super) ready: Option<DeclaredModel>,
    pub(super) storage_entered: bool,
    pub(super) storage_completed: bool,
    pub(super) storage_capacity: Option<usize>,
}

impl PendingDeclaredModel {
    pub(super) fn wrap_io_error(&mut self, error: io::Error) -> String {
        let error = self.first_io_error.get_or_insert(error);
        error.to_string()
    }
}

pub(super) enum OriginalParserWord {
    Utf8(String),
    Native(std::ffi::OsString),
}

impl From<String> for OriginalParserWord {
    fn from(word: String) -> Self {
        Self::Utf8(word)
    }
}

impl From<std::ffi::OsString> for OriginalParserWord {
    fn from(word: std::ffi::OsString) -> Self {
        Self::Native(word)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParserInputRefusal {
    InvalidUnicode,
}

impl From<ParserInputRefusal> for String {
    fn from(_: ParserInputRefusal) -> Self {
        "command arguments contain invalid Unicode".to_owned()
    }
}

pub(super) struct OriginalParserPartial<I> {
    pub(super) words: I,
    pub(super) models: Vec<DeclaredModel>,
    pub(super) command: Option<Command>,
    pub(super) prompt: Option<Prompt>,
    pub(super) predict: usize,
    pub(super) max_output_tokens: Option<serve::MaxOutputTokens>,
    pub(super) warmup_schedule: Option<WarmupSchedule>,
    pub(super) repeat: usize,
    pub(super) warmup: usize,
    pub(super) sequences: usize,
    pub(super) clients: usize,
    pub(super) positions: usize,
    pub(super) positions_named: bool,
    pub(super) prefill: usize,
    pub(super) text: Option<String>,
    pub(super) framing: Option<String>,
    pub(super) chat_template: Option<String>,
    pub(super) reasoning: Option<String>,
    pub(super) kv_positions: Option<usize>,
    /// `--vram`: the ceiling over everything a server holds on each device, unparsed.
    pub(super) vram: Option<String>,
    /// `--ram`: the ceiling over everything a server holds in host memory, unparsed.
    pub(super) ram: Option<String>,
    pub(super) host_budget: Option<String>,
    pub(super) nvme_dir: Option<PathBuf>,
    pub(super) devices: Option<String>,
    pub(super) split: Option<String>,
    pub(super) span: Option<String>,
    pub(super) topology: Option<PathBuf>,
    /// `--member SPEC` (ABI 25 group 27, ADR-0049 slice S24-13a), unparsed.
    pub(super) member: Option<String>,
    pub(super) weights_on_card: Option<String>,
    pub(super) kv_in_host: Option<String>,
    pub(super) kv_in_host_named: Vec<(String, String)>,
    pub(super) reference_clean: Option<PathBuf>,
    pub(super) reference_tuned: Option<PathBuf>,
    pub(super) temperature: Option<String>,
    pub(super) top_p: Option<String>,
    pub(super) seed: Option<String>,
    pub(super) response_format: Option<String>,
    pub(super) share_prefixes: Option<String>,
    pub(super) prefix_snapshot_ram: Option<String>,
    pub(super) prefix_cache_ram: Option<String>,
    pub(super) nvme: Option<String>,
    pub(super) demote_to_ram_after: Option<String>,
    pub(super) demote_to_disk_after: Option<String>,
    /// `--nvme-seal`: `on` or `off`, unparsed.
    pub(super) nvme_seal: Option<String>,
    pub(super) prefix_cache_disk_persist: bool,
    pub(super) prefix_cache_key_file: Option<String>,
    pub(super) prefix_cache_remote: Option<String>,
    pub(super) prefix_cache_remote_secret_file: Option<String>,
    pub(super) prefix_cache_remote_key_file: Option<String>,
    pub(super) swap_ram: Option<String>,
    pub(super) max_sequences: Option<String>,
    pub(super) speech_max_chars: Option<String>,
    pub(super) speech_max_chunks: Option<String>,
    pub(super) voice: Option<String>,
    pub(super) voice_language: Option<String>,
    pub(super) speech_windows: Option<String>,
    pub(super) prefix_grid: usize,
    pub(super) prefix_reuse: bool,
    pub(super) prefix_cache: bool,
    pub(super) blend: bool,
    pub(super) batched_decode: bool,
    pub(super) speculation: bool,
    pub(super) sampler_device: bool,
    pub(super) draft_judge: tenta_serving::execute::DraftJudge,
    pub(super) drafter: bool,
    pub(super) drafter_forced: bool,
    pub(super) embedding_in_host: Option<bool>,
    pub(super) drafter_id: Option<&'static str>,
    pub(super) diagnostics: Option<super::diagnostics::Diagnostics>,
    pub(super) precision: super::precision::Options,
    /// `--kv-cache <model>=<c>`: the cache written for one model by name, in the order written.
    pub(super) kv_cache_of: Vec<(String, super::precision::KvCache)>,
    pub(super) blend_recompute: f32,
    pub(super) corpus: Option<PathBuf>,
    pub(super) against: Option<PathBuf>,
    pub(super) emit: Option<PathBuf>,
    pub(super) bind: Option<String>,
    pub(super) ui_bin: Option<PathBuf>,
    pub(super) credential_file: Option<PathBuf>,
    pub(super) mmproj: Option<PathBuf>,
    pub(super) ui_bind: Option<String>,
    pub(super) cpu_settings: Vec<(String, String)>,
    pub(super) no_ui: bool,
    pub(super) tensors: Option<PathBuf>,
    pub(super) bearer_file: Option<PathBuf>,
    pub(super) reference: Option<PathBuf>,
    pub(super) cycle: Option<PathBuf>,
    pub(super) keep_alive: bool,
    pub(super) image: Option<PathBuf>,
    pub(super) speech: Option<String>,
    pub(super) ocr: Option<String>,
    pub(super) audio: Option<PathBuf>,
    pub(super) out: Option<PathBuf>,
    pub(super) requests: usize,
    pub(super) backend: Option<backend::Backend>,
    pub(super) written: Vec<String>,
    pub(super) current_argument: Option<String>,
    pub(super) pending_value: Option<String>,
    pub(super) pending_native_word: Option<OriginalParserWord>,
    pub(super) first_input_cause: Option<ParserInputRefusal>,
    pub(super) pending_written: Option<String>,
    pub(super) pending_prompt_ids: Vec<usize>,
    pub(super) pending_model: PendingDeclaredModel,
    pub(super) pending_kv_name: Option<String>,
    pub(super) pending_kv_size: Option<String>,
    pub(super) integer_error: Option<std::num::ParseIntError>,
    pub(super) float_error: Option<std::num::ParseFloatError>,
    pub(super) plan: Option<super::original_parser_plan::ParserControlPlan>,
    pub(super) allocation_refusal: Option<std::collections::TryReserveError>,
    pub(super) growth_site: Option<ParserGrowthSite>,
    pub(super) growth_entered: bool,
    pub(super) growth_replied: bool,
    pub(super) growth_capacity: Option<usize>,
    pub(super) allocation_entered: u8,
    pub(super) allocation_completed: u8,
    pub(super) ready: Option<Arguments>,
    pub(super) first_error: Option<String>,
    pub(super) panic: Option<Box<dyn Any + Send>>,
    pub(super) entered: bool,
    pub(super) completed: bool,
}

impl<I> OriginalParserPartial<I>
where
    I: Iterator,
    I::Item: Into<OriginalParserWord>,
{
    pub(super) fn holding(words: I) -> Self {
        Self {
            words,
            models: Vec::new(),
            command: None,
            prompt: None,
            predict: 0usize,
            max_output_tokens: None,
            warmup_schedule: None,
            repeat: 5usize,
            warmup: gate_warmup(),
            sequences: 128usize,
            clients: 1usize,
            positions: 0usize,
            positions_named: false,
            prefill: 1usize,
            text: None,
            framing: None,
            chat_template: None,
            reasoning: None,
            kv_positions: None,
            vram: None,
            ram: None,
            host_budget: None,
            nvme_dir: None,
            devices: None,
            split: None,
            span: None,
            topology: None,
            member: None,
            weights_on_card: None,
            kv_in_host: None,
            kv_in_host_named: Vec::new(),
            reference_clean: None,
            reference_tuned: None,
            temperature: None,
            top_p: None,
            seed: None,
            response_format: None,
            share_prefixes: None,
            prefix_snapshot_ram: None,
            prefix_cache_ram: None,
            nvme: None,
            demote_to_ram_after: None,
            demote_to_disk_after: None,
            nvme_seal: None,
            prefix_cache_disk_persist: false,
            prefix_cache_key_file: None,
            prefix_cache_remote: None,
            prefix_cache_remote_secret_file: None,
            prefix_cache_remote_key_file: None,
            swap_ram: None,
            max_sequences: None,
            speech_max_chars: None,
            speech_max_chunks: None,
            voice: None,
            voice_language: None,
            speech_windows: None,
            prefix_grid: 0usize,
            prefix_reuse: true,
            prefix_cache: true,
            blend: false,
            batched_decode: true,
            speculation: true,
            sampler_device: true,
            draft_judge: tenta_serving::execute::DraftJudge::Rejection,
            drafter: true,
            drafter_forced: false,
            embedding_in_host: None,
            drafter_id: None,
            diagnostics: None,
            kv_cache_of: Vec::new(),
            precision: super::precision::Options {
                umbrella: None,
                prompt: None,
                decode: None,
                kv_cache: None,
                kv_cache_named: false,
                state: None,
                attention: None,
                exchange: None,
                accumulate: None,
                drafter_split: None,
                decode_activation: None,
                activation_storage: None,
                delta: None,
            },
            blend_recompute: 0.0f32,
            corpus: None,
            against: None,
            emit: None,
            bind: None,
            ui_bin: None,
            credential_file: None,
            mmproj: None,
            ui_bind: None,
            cpu_settings: Vec::new(),
            no_ui: false,
            tensors: None,
            bearer_file: None,
            reference: None,
            cycle: None,
            keep_alive: false,
            image: None,
            speech: None,
            ocr: None,
            audio: None,
            out: None,
            requests: 0usize,
            backend: None,
            written: Vec::new(),
            current_argument: None,
            pending_value: None,
            pending_native_word: None,
            first_input_cause: None,
            pending_written: None,
            pending_prompt_ids: Vec::new(),
            pending_model: PendingDeclaredModel {
                name: None,
                path: None,
                first_io_error: None,
                ready: None,
                storage_entered: false,
                storage_completed: false,
                storage_capacity: None,
            },
            pending_kv_name: None,
            pending_kv_size: None,
            integer_error: None,
            float_error: None,
            plan: None,
            allocation_refusal: None,
            growth_site: None,
            growth_entered: false,
            growth_replied: false,
            growth_capacity: None,
            allocation_entered: 0,
            allocation_completed: 0,
            ready: None,
            first_error: None,
            panic: None,
            entered: false,
            completed: false,
        }
    }

    #[expect(
        dead_code,
        reason = "accepted ADR-0035 original startup contract (TF-P02-068): its command-root caller is not implemented yet; drop this expectation when the caller lands"
    )]
    pub(super) fn reserve_original_vectors(
        &mut self,
        original_wire: &[u8],
    ) -> Result<(), ParserControlStop> {
        if self.allocation_entered != 0
            || self.entered
            || !self.models.is_empty()
            || !self.written.is_empty()
            || !self.kv_in_host_named.is_empty()
            || !self.pending_prompt_ids.is_empty()
        {
            return Err(ParserControlStop::Reentry);
        }
        let plan = super::original_parser_plan::ParserControlPlan::for_original_input(
            super::original_parser_plan::ParserPlanInput::Wire(original_wire),
        )
        .map_err(ParserControlStop::Plan)?;
        self.plan = Some(plan);
        let Some(plan) = self.plan.as_ref() else {
            return Err(ParserControlStop::Plan(
                super::original_parser_plan::ParserPlanRefusal::Overflow,
            ));
        };
        let bounds = [
            plan.model_bound(),
            plan.written_bound(),
            plan.named_host_policy_bound(),
            plan.prompt_id_bound(),
        ];
        for (site, bound) in bounds.into_iter().enumerate() {
            self.allocation_entered |= 1 << site;
            let result = match site {
                0 => self.models.try_reserve_exact(bound),
                1 => self.written.try_reserve_exact(bound),
                2 => self.kv_in_host_named.try_reserve_exact(bound),
                3 => self.pending_prompt_ids.try_reserve_exact(bound),
                _ => {
                    return Err(ParserControlStop::Plan(
                        super::original_parser_plan::ParserPlanRefusal::Overflow,
                    ));
                }
            };
            match result {
                Ok(()) => {
                    self.allocation_completed |= 1 << site;
                    let capacity = match site {
                        0 => self.models.capacity(),
                        1 => self.written.capacity(),
                        2 => self.kv_in_host_named.capacity(),
                        3 => self.pending_prompt_ids.capacity(),
                        _ => return Err(ParserControlStop::Reentry),
                    };
                    if capacity > bound {
                        return Err(ParserControlStop::ExcessCapacity);
                    }
                }
                Err(error) => {
                    self.allocation_refusal = Some(error);
                    return Err(ParserControlStop::Allocation);
                }
            }
        }
        Ok(())
    }

    pub(super) fn next_value<'a>(
        words: &mut I,
        pending_value: &'a mut Option<String>,
        pending_native_word: &mut Option<OriginalParserWord>,
        first_input_cause: &mut Option<ParserInputRefusal>,
    ) -> Result<Option<&'a String>, ParserInputRefusal> {
        if let Some(cause) = *first_input_cause {
            return Err(cause);
        }
        *pending_native_word = words.next().map(Into::into);
        let valid = match pending_native_word.as_ref() {
            Some(OriginalParserWord::Utf8(_)) => true,
            Some(OriginalParserWord::Native(word)) => word.to_str().is_some(),
            None => {
                *pending_value = None;
                return Ok(None);
            }
        };
        if !valid {
            *first_input_cause = Some(ParserInputRefusal::InvalidUnicode);
            return Err(ParserInputRefusal::InvalidUnicode);
        }
        match pending_native_word.take() {
            Some(OriginalParserWord::Utf8(word)) => *pending_value = Some(word),
            Some(OriginalParserWord::Native(word)) => match word.into_string() {
                Ok(word) => *pending_value = Some(word),
                Err(original) => {
                    *pending_native_word = Some(OriginalParserWord::Native(original));
                    *first_input_cause = Some(ParserInputRefusal::InvalidUnicode);
                    return Err(ParserInputRefusal::InvalidUnicode);
                }
            },
            None => return Ok(None),
        }
        Ok(pending_value.as_ref())
    }

    pub(super) fn next_argument(&mut self) -> Result<bool, ParserInputRefusal> {
        Self::next_value(
            &mut self.words,
            &mut self.current_argument,
            &mut self.pending_native_word,
            &mut self.first_input_cause,
        )
        .map(|word| word.is_some())
    }

    pub(super) fn parse_original(&mut self) {
        if self.entered {
            return;
        }
        self.entered = true;
        match catch_unwind(AssertUnwindSafe(|| super::parse_from(self))) {
            Ok(Ok(())) => self.completed = true,
            Ok(Err(error)) => self.first_error = Some(error),
            Err(payload) => self.panic = Some(payload),
        }
    }

    pub(super) fn error(&self) -> Option<&str> {
        self.first_error.as_deref()
    }
}

#[cfg(all(test, unix))]
mod original_input_controls {
    use super::{OriginalParserPartial, OriginalParserWord, ParserInputRefusal};
    use std::os::unix::ffi::{OsStrExt, OsStringExt};

    #[test]
    fn invalid_native_word_retains_original_backing_and_first_cause() {
        let word = std::ffi::OsString::from_vec(vec![0xff, 0x61]);
        let address = word.as_os_str().as_bytes().as_ptr();
        let mut original = OriginalParserPartial::holding(vec![word].into_iter());
        assert_eq!(
            original.next_argument(),
            Err(ParserInputRefusal::InvalidUnicode)
        );
        let Some(OriginalParserWord::Native(retained)) = original.pending_native_word.as_ref()
        else {
            panic!("original native word missing");
        };
        assert_eq!(retained.as_os_str().as_bytes(), &[0xff, 0x61]);
        assert_eq!(retained.as_os_str().as_bytes().as_ptr(), address);
        assert_eq!(
            original.next_argument(),
            Err(ParserInputRefusal::InvalidUnicode)
        );
        let Some(OriginalParserWord::Native(retained)) = original.pending_native_word.as_ref()
        else {
            panic!("original native word replaced after refusal");
        };
        assert_eq!(retained.as_os_str().as_bytes().as_ptr(), address);
        assert!(original.current_argument.is_none());
    }

    #[test]
    fn valid_native_word_moves_original_backing_into_parser() {
        let word = std::ffi::OsString::from_vec(b"--help".to_vec());
        let address = word.as_os_str().as_bytes().as_ptr();
        let mut original = OriginalParserPartial::holding(vec![word].into_iter());
        assert_eq!(original.next_argument(), Ok(true));
        let retained = original
            .current_argument
            .as_ref()
            .expect("original argument");
        assert_eq!(retained, "--help");
        assert_eq!(retained.as_ptr(), address);
        assert!(original.pending_native_word.is_none());
        assert!(original.first_input_cause.is_none());
    }
}
