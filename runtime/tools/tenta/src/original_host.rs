// =============================================================================
// File: original_host.rs
// Description: Retains the original OS frame, whole parser construction and actual first startup outcomes in the command entry.
// Example: the entry keeps OriginalCommandStartup alive through command dispatch and its final diagnostic.
// =============================================================================

use super::original_parser::OriginalParserPartial;
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use tenta_serving::plugin::{
    BootstrapCause, BootstrapObservation, BootstrapObservationReady, StartupConstruction,
};

enum OriginalBootstrap {
    Prepared(BootstrapObservation),
    Observed(BootstrapObservationReady),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StartupCause {
    Source,
    Bootstrap,
    Parser,
    ParserConstructionPanic,
    Window,
    WindowPanic,
    Dispatch,
    DispatchPanic,
    Reentry,
}

pub(super) struct OriginalCommandStartup<I> {
    source_startup: Option<tenta_serving::plugin::StartupConstruction>,
    bootstrap: Option<OriginalBootstrap>,
    host_opening: super::plugin_session::OriginalPluginHostOpening,
    parser: Option<OriginalParserPartial<I>>,
    parser_entered: bool,
    parser_completed: bool,
    window_entered: bool,
    window_returned: bool,
    window_model: Option<usize>,
    window_refusal: Option<std::rc::Rc<super::plugin_session::OriginalPreparedSourceSlot>>,
    sources: super::plugin_session::OriginalCommandSources,
    dispatch_entered: bool,
    dispatch_returned: bool,
    first_io_error: Option<std::io::Error>,
    panic: Option<Box<dyn Any + Send>>,
    first_cause: Option<StartupCause>,
}

impl<I> OriginalCommandStartup<I>
where
    I: Iterator,
    I::Item: Into<super::original_parser::OriginalParserWord>,
{
    pub(super) const fn prepare() -> Self {
        Self {
            source_startup: Some(tenta_serving::plugin::StartupConstruction::holding()),
            bootstrap: Some(OriginalBootstrap::Prepared(BootstrapObservation::prepare())),
            host_opening: super::plugin_session::OriginalPluginHostOpening::prepare(),
            parser: None,
            parser_entered: false,
            parser_completed: false,
            window_entered: false,
            window_returned: false,
            window_model: None,
            window_refusal: None,
            sources: super::plugin_session::OriginalCommandSources::prepare(),
            dispatch_entered: false,
            dispatch_returned: false,
            first_io_error: None,
            panic: None,
            first_cause: None,
        }
    }

    fn refuse(&mut self, cause: StartupCause) {
        if self.first_cause.is_none() {
            self.first_cause = Some(cause);
        }
    }

    pub(super) fn observe_original(&mut self) {
        if self.first_cause.is_some() {
            return;
        }
        let Some(source) = self.source_startup.as_mut() else {
            self.refuse(StartupCause::Reentry);
            return;
        };
        source.acquire_process_entry_channel();
        // **An image without the launch profile starts under the unenforced local profile**
        // (proposed 2026-10-03 ADR-0035 amendment): the `Unsupported` entry outcome is retained
        // whole, no launch origin is claimed, and the source parent it may later complete admits
        // no funding. Any other acquisition outcome — a profile image whose launch input is
        // missing or wrong — still refuses the command.
        if !source.launch_profile_absent() {
            for step in [
                StartupConstruction::acquire_original_ticket,
                StartupConstruction::observe_original_channel,
                StartupConstruction::observe_original_image,
                StartupConstruction::prepare_original_hello,
            ] {
                if source.acquisition_cause().is_some() {
                    self.refuse(StartupCause::Source);
                    return;
                }
                step(source);
            }
            if source.acquisition_cause().is_some() {
                self.refuse(StartupCause::Source);
                return;
            }
        }
        let Some(OriginalBootstrap::Prepared(frame)) = self.bootstrap.as_mut() else {
            self.refuse(StartupCause::Reentry);
            return;
        };
        if frame.observe().is_err() {
            self.refuse(StartupCause::Bootstrap);
            return;
        }
        let Some(OriginalBootstrap::Prepared(frame)) = self.bootstrap.take() else {
            self.refuse(StartupCause::Reentry);
            return;
        };
        match frame.into_ready() {
            Ok(frame) => self.bootstrap = Some(OriginalBootstrap::Observed(frame)),
            Err(frame) => {
                self.bootstrap = Some(OriginalBootstrap::Prepared(frame));
                self.refuse(StartupCause::Bootstrap);
            }
        }
    }

    pub(super) fn parse_original(
        &mut self,
        operation: impl FnOnce(&mut Option<OriginalParserPartial<I>>),
    ) {
        if self.first_cause.is_some() {
            return;
        }
        if self.parser_entered {
            self.refuse(StartupCause::Reentry);
            return;
        }
        self.parser_entered = true;
        match catch_unwind(AssertUnwindSafe(|| operation(&mut self.parser))) {
            Ok(()) => {
                if self.parser.as_ref().is_some_and(|parser| parser.completed) {
                    self.parser_completed = true;
                } else {
                    self.refuse(StartupCause::Parser);
                }
            }
            Err(payload) => {
                self.panic = Some(payload);
                self.refuse(StartupCause::ParserConstructionPanic);
            }
        }
    }

    pub(super) fn resolve_original_window(&mut self) -> bool {
        if self.first_cause.is_some() {
            return false;
        }
        if self.window_entered {
            self.refuse(StartupCause::Reentry);
            return false;
        }
        let Some(arguments) = self
            .parser
            .as_mut()
            .and_then(|parser| parser.ready.as_mut())
        else {
            self.refuse(StartupCause::Parser);
            return false;
        };
        self.window_entered = true;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            self.sources.initialize_original(arguments)?;
            super::resolve_declared_window(
                arguments,
                &mut self.window_refusal,
                &mut self.window_model,
                &self.sources,
            )
        }));
        self.window_returned = true;
        match outcome {
            Ok(Ok(())) => true,
            Ok(Err(error)) => {
                if self.first_io_error.is_none() {
                    self.first_io_error = Some(error);
                }
                self.refuse(StartupCause::Window);
                false
            }
            Err(payload) => {
                if self.panic.is_none() {
                    self.panic = Some(payload);
                }
                self.refuse(StartupCause::WindowPanic);
                false
            }
        }
    }

    pub(super) fn dispatch_original(
        &mut self,
        operation: impl FnOnce(
            &super::Arguments,
            &mut super::plugin_session::OriginalPluginHostOpening,
            &super::plugin_session::OriginalCommandSources,
        ) -> std::io::Result<()>,
    ) -> bool {
        if self.first_cause.is_some() {
            return false;
        }
        if self.dispatch_entered {
            self.refuse(StartupCause::Reentry);
            return false;
        }
        let Some(arguments) = self
            .parser
            .as_ref()
            .and_then(|parser| parser.ready.as_ref())
        else {
            self.refuse(StartupCause::Parser);
            return false;
        };
        self.dispatch_entered = true;
        self.host_opening.retain_startup(&mut self.source_startup);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            operation(arguments, &mut self.host_opening, &self.sources)
        }));
        self.dispatch_returned = true;
        match outcome {
            Ok(Ok(())) => true,
            Ok(Err(error)) => {
                if self.first_io_error.is_none() {
                    self.first_io_error = Some(error);
                }
                self.refuse(StartupCause::Dispatch);
                false
            }
            Err(payload) => {
                if self.panic.is_none() {
                    self.panic = Some(payload);
                }
                self.refuse(StartupCause::DispatchPanic);
                false
            }
        }
    }

    pub(super) fn parser_completed(&self) -> bool {
        self.parser_completed
    }

    pub(super) fn arguments(&self) -> Option<&super::Arguments> {
        self.parser
            .as_ref()
            .and_then(|parser| parser.ready.as_ref())
    }

    pub(super) fn io_error(&self) -> Option<&std::io::Error> {
        if self.first_cause == Some(StartupCause::Source) {
            return self.source_startup.as_ref()?.acquisition_io();
        }
        self.first_io_error.as_ref()
    }

    pub(super) fn source_cause(&self) -> Option<tenta_serving::plugin::StartupAcquisitionCause> {
        if self.first_cause != Some(StartupCause::Source) {
            return None;
        }
        self.source_startup.as_ref()?.acquisition_cause()
    }

    pub(super) fn parser_error(&self) -> Option<&str> {
        self.parser.as_ref().and_then(OriginalParserPartial::error)
    }

    pub(super) fn bootstrap_cause(&self) -> Option<&BootstrapCause> {
        match self.bootstrap.as_ref() {
            Some(OriginalBootstrap::Prepared(frame)) => frame.cause(),
            Some(OriginalBootstrap::Observed(frame)) => frame.original().cause(),
            None => None,
        }
    }

    #[expect(
        dead_code,
        reason = "accepted ADR-0035 original startup contract (TF-P02-068): its command-root caller is not implemented yet; drop this expectation when the caller lands"
    )]
    pub(super) fn observation(&self) -> Option<&BootstrapObservationReady> {
        match self.bootstrap.as_ref() {
            Some(OriginalBootstrap::Observed(frame)) => Some(frame),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{OriginalCommandStartup, StartupCause};
    use crate::original_parser::OriginalParserPartial;
    use std::cell::Cell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn original_source_refusal_prevents_bootstrap_and_argument_acquisition() {
        let mut original = OriginalCommandStartup::<std::vec::IntoIter<String>>::prepare();
        original
            .source_startup
            .as_mut()
            .expect("original retained source")
            .retain_original_channel(&mut None);
        let source = original.source_startup.as_ref().expect("same source") as *const _;
        let entered = Cell::new(false);
        original.observe_original();
        original.parse_original(|_| entered.set(true));
        assert_eq!(original.first_cause, Some(StartupCause::Source));
        assert_eq!(
            original.source_cause(),
            Some(tenta_serving::plugin::StartupAcquisitionCause::MissingChannel)
        );
        assert!(!entered.get());
        assert!(!original.parser_entered);
        assert!(original.parser.is_none());
        assert!(matches!(
            original.bootstrap,
            Some(super::OriginalBootstrap::Prepared(_))
        ));
        original.observe_original();
        original.parse_original(|_| entered.set(true));
        assert!(!entered.get());
        assert_eq!(
            original.source_startup.as_ref().expect("retained source") as *const _,
            source
        );
        assert_eq!(original.first_cause, Some(StartupCause::Source));
    }

    fn parsed_owner(words: &[&str]) -> OriginalCommandStartup<std::vec::IntoIter<String>> {
        let words: Vec<String> = words.iter().map(|word| (*word).to_owned()).collect();
        let mut original = OriginalCommandStartup::prepare();
        original.parse_original(|body| {
            *body = Some(OriginalParserPartial::holding(words.into_iter()));
            body.as_mut()
                .expect("original parser deposited")
                .parse_original();
        });
        assert!(original.parser_completed);
        assert!(original.arguments().is_some());
        original
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "reads and hashes the real frozen Bielik benchmark model; requires separately reviewed CPU footprint"]
    fn default_context_keeps_actual_profile_and_model_after_owned_path_removal() {
        let backing = std::path::Path::new(tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"));
        assert!(
            backing.is_file(),
            "the actual frozen benchmark model exists"
        );
        let directory = std::path::PathBuf::from(
            std::env::var_os("TENTA_ORIGINAL_OWNER_CONTROL_DIR")
                .expect("the reviewed recipe names a fresh owned control directory"),
        );
        std::fs::create_dir(&directory).expect("a unique owned control directory");
        let path = directory.join("source.gguf");
        std::os::unix::fs::symlink(backing, &path).expect("the control owns its source link");
        let mut original = parsed_owner(&[
            "run",
            "--model",
            path.to_str().expect("the control path"),
            "--prompt",
            "0",
        ]);
        assert!(original.resolve_original_window());
        let source = original
            .sources
            .original(
                0,
                &original.arguments().expect("the actual input").models[0],
            )
            .expect("the actual source slot");
        let model = {
            let body = source.borrow_original().expect("the actual retained body");
            assert!(!body.schema_entered());
            assert!(!body.preparation_entered());
            let production = body.production().expect("the original producer body");
            assert!(!production.production_entered());
            assert!(!production.overlap_control_entered());
            std::rc::Rc::clone(body.model().expect("the actual admitted model"))
        };
        let moved = directory.join("moved-source.gguf");
        std::fs::rename(&path, &moved).expect("rename only the owned link");
        assert!(!path.exists());
        assert_eq!(
            source
                .family_original(&path)
                .expect("the held family survives rename"),
            model.recognised().family
        );
        std::fs::remove_file(&moved).expect("remove only the owned link");
        assert_eq!(
            source
                .family_original(&path)
                .expect("the held family survives removal"),
            model.recognised().family
        );
        assert!(!original.dispatch_original(super::super::execute));
        assert_eq!(original.first_cause, Some(StartupCause::Dispatch));
        assert_eq!(
            original
                .io_error()
                .expect("the original empty prompt refusal")
                .kind(),
            std::io::ErrorKind::InvalidInput
        );
        let body = source
            .borrow_original()
            .expect("the unchanged retained body");
        assert!(std::rc::Rc::ptr_eq(
            body.model().expect("the same model"),
            &model
        ));
        assert!(!body.schema_entered());
        assert!(!body.preparation_entered());
        let production = body.production().expect("the same producer body");
        assert!(!production.production_entered());
        assert!(!production.overlap_control_entered());
        std::fs::remove_dir(&directory).expect("the empty owned control directory");
    }

    #[test]
    #[ignore = "reads and hashes the real frozen Bielik benchmark model and produces its manifest; requires reviewed CPU footprint"]
    fn later_default_preparation_reuses_original_admitted_model_rc() {
        let path = std::path::Path::new(tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"));
        assert!(path.is_file(), "the actual frozen benchmark source exists");
        let mut original = parsed_owner(&[
            "run",
            "--model",
            path.to_str().expect("the benchmark path"),
            "--prompt",
            "1",
        ]);
        assert!(original.resolve_original_window());
        let source = original
            .sources
            .original(
                0,
                &original.arguments().expect("the actual input").models[0],
            )
            .expect("the original source slot");
        let model = {
            let body = source
                .borrow_original()
                .expect("the original admitted body");
            assert!(!body.schema_entered());
            assert!(!body.preparation_entered());
            std::rc::Rc::clone(body.model().expect("the actual admitted model"))
        };
        let prepared = source
            .prepare_original(path)
            .expect("the later actual production frontier");
        assert!(std::rc::Rc::ptr_eq(
            prepared.model_handle().expect("the same model owner"),
            &model
        ));
        assert_eq!(
            prepared.production_pass(),
            Some(&tenta_serving::producer::ProducerPass::Sequential(
                tenta_serving::producer::SequentialCause::AdmissionRetainedForDefaultContext,
            ))
        );
        let body = source
            .borrow_original()
            .expect("the retained completed source body");
        assert!(std::rc::Rc::ptr_eq(
            body.ready().expect("the same prepared owner"),
            &prepared
        ));
        assert!(std::rc::Rc::ptr_eq(
            body.model().expect("the same admitted owner"),
            &model
        ));
    }

    #[derive(Debug)]
    struct OriginalFailure {
        disposed: Arc<AtomicUsize>,
    }

    impl std::fmt::Display for OriginalFailure {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("original dispatch failure")
        }
    }

    impl std::error::Error for OriginalFailure {}

    impl Drop for OriginalFailure {
        fn drop(&mut self) {
            self.disposed.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn actual_parser_construction_panic_keeps_deposited_body_and_payload() {
        let words: Vec<String> = [
            "run",
            "--model",
            "owned-input.gguf",
            "--positions",
            "32",
            "--prompt",
            "1",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let disposed = Arc::new(AtomicUsize::new(0));
        let payload = OriginalFailure {
            disposed: Arc::clone(&disposed),
        };
        let mut original = OriginalCommandStartup::prepare();
        original.parse_original(|body| {
            *body = Some(OriginalParserPartial::holding(words.into_iter()));
            body.as_mut()
                .expect("original body before panic")
                .parse_original();
            std::panic::panic_any(payload);
        });
        assert!(!original.parser_completed());
        assert_eq!(
            original.first_cause,
            Some(StartupCause::ParserConstructionPanic)
        );
        assert!(
            original
                .parser
                .as_ref()
                .expect("retained original body")
                .completed
        );
        let input = original
            .arguments()
            .expect("retained original parsed input") as *const _;
        let retained = original
            .panic
            .as_ref()
            .expect("actual construction payload")
            .downcast_ref::<OriginalFailure>()
            .expect("original construction payload type");
        assert!(Arc::ptr_eq(&retained.disposed, &disposed));
        assert_eq!(disposed.load(Ordering::SeqCst), 0);
        let called = Cell::new(false);
        assert!(!original.dispatch_original(|_, _, _| {
            called.set(true);
            Ok(())
        }));
        assert!(!called.get());
        assert_eq!(
            original.arguments().expect("same retained input") as *const _,
            input
        );
        drop(original);
        assert_eq!(disposed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn actual_startup_window_refusal_keeps_input_and_fences_later_dispatch() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("original-startup-window-control-missing.gguf");
        assert!(
            !path.exists(),
            "the actual missing-source control is absent"
        );
        let mut original = parsed_owner(&[
            "run",
            "--model",
            path.to_str().expect("fixture path"),
            "--prompt",
            "1",
        ]);
        let input = original.arguments().expect("actual input") as *const _;
        let models = original.arguments().expect("actual input").models.as_ptr();
        assert!(!original.resolve_original_window());
        assert!(original.window_entered && original.window_returned);
        assert_eq!(original.window_model, Some(0));
        assert_eq!(original.first_cause, Some(StartupCause::Window));
        let io = original.io_error().expect("actual io refusal") as *const _;
        let serving = original
            .window_refusal
            .as_ref()
            .expect("actual source slot")
            .borrow_original()
            .expect("the original source body")
            .admission_refusal()
            .expect("actual serving refusal")
            .serving()
            .expect("the original serving cause") as *const _;
        assert_eq!(
            original.arguments().expect("retained input") as *const _,
            input
        );
        assert_eq!(
            original
                .arguments()
                .expect("retained input")
                .models
                .as_ptr(),
            models
        );
        assert_eq!(
            original.arguments().expect("retained input").models[0].path,
            path
        );
        let diagnostic = original
            .io_error()
            .expect("retained io refusal")
            .to_string();
        assert!(!diagnostic.is_empty());
        let called = Cell::new(false);
        assert!(!original.dispatch_original(|_, _, _| {
            called.set(true);
            Ok(())
        }));
        assert!(!called.get());
        assert!(!original.dispatch_entered && !original.dispatch_returned);
        assert!(!original.resolve_original_window());
        assert_eq!(
            original.io_error().expect("same io refusal") as *const _,
            io
        );
        assert_eq!(
            original
                .window_refusal
                .as_ref()
                .expect("same source slot")
                .borrow_original()
                .expect("the original source body")
                .admission_refusal()
                .expect("same serving refusal")
                .serving()
                .expect("the original serving cause") as *const _,
            serving
        );
        assert_eq!(original.arguments().expect("same input") as *const _, input);
        assert_eq!(
            original.arguments().expect("same input").models.as_ptr(),
            models
        );
    }

    #[test]
    fn actual_startup_dispatch_keeps_returned_io_body_before_diagnostics() {
        let mut original = parsed_owner(&[
            "run",
            "--model",
            "owned-input.gguf",
            "--positions",
            "32",
            "--prompt",
            "1",
        ]);
        assert!(original.resolve_original_window());
        let input = original.arguments().expect("actual input") as *const _;
        let disposed = Arc::new(AtomicUsize::new(0));
        let error = std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            OriginalFailure {
                disposed: Arc::clone(&disposed),
            },
        );
        let raw = error
            .get_ref()
            .expect("actual original error body")
            .downcast_ref::<OriginalFailure>()
            .expect("original error type") as *const _;
        assert!(!original.dispatch_original(|_, _, _| Err(error)));
        assert!(original.dispatch_entered && original.dispatch_returned);
        assert_eq!(original.first_cause, Some(StartupCause::Dispatch));
        assert_eq!(original.arguments().expect("same input") as *const _, input);
        let retained = original.io_error().expect("actual returned io error");
        assert_eq!(retained.kind(), std::io::ErrorKind::PermissionDenied);
        assert_eq!(
            retained
                .get_ref()
                .expect("retained original error body")
                .downcast_ref::<OriginalFailure>()
                .expect("same original error type") as *const _,
            raw
        );
        assert_eq!(disposed.load(Ordering::SeqCst), 0);
        assert_eq!(retained.to_string(), "original dispatch failure");
        let called = Cell::new(false);
        assert!(!original.dispatch_original(|_, _, _| {
            called.set(true);
            Ok(())
        }));
        assert!(!called.get());
        assert_eq!(disposed.load(Ordering::SeqCst), 0);
        drop(original);
        assert_eq!(disposed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn actual_startup_dispatch_keeps_panic_payload_with_original_input() {
        let mut original = parsed_owner(&[
            "run",
            "--model",
            "owned-input.gguf",
            "--positions",
            "32",
            "--prompt",
            "1",
        ]);
        assert!(original.resolve_original_window());
        let input = original.arguments().expect("actual input") as *const _;
        let models = original.arguments().expect("actual input").models.as_ptr();
        let disposed = Arc::new(AtomicUsize::new(0));
        let payload = OriginalFailure {
            disposed: Arc::clone(&disposed),
        };
        assert!(!original.dispatch_original(|_, _, _| std::panic::panic_any(payload)));
        assert_eq!(original.first_cause, Some(StartupCause::DispatchPanic));
        assert!(original.dispatch_entered && original.dispatch_returned);
        assert!(original.io_error().is_none());
        let retained = original
            .panic
            .as_ref()
            .expect("actual panic payload")
            .downcast_ref::<OriginalFailure>()
            .expect("original panic type");
        assert!(Arc::ptr_eq(&retained.disposed, &disposed));
        assert_eq!(disposed.load(Ordering::SeqCst), 0);
        assert_eq!(original.arguments().expect("same input") as *const _, input);
        assert_eq!(
            original.arguments().expect("same input").models.as_ptr(),
            models
        );
        let called = Cell::new(false);
        assert!(!original.dispatch_original(|_, _, _| {
            called.set(true);
            Ok(())
        }));
        assert!(!called.get());
        drop(original);
        assert_eq!(disposed.load(Ordering::SeqCst), 1);
    }
}
