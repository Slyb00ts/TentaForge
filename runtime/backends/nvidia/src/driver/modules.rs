// =============================================================================
// File: registry.rs
// Description: The module map: one loaded kernel per (device ordinal, kernel fingerprint,
//              JIT-options version). A load refuses a kernel whose reported registers, local
//              memory, shared memory or thread bound exceed its descriptor's bounds, and a launch
//              is checked against the descriptor before the driver sees it.
// =============================================================================
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use super::ffi::{Arg, Card, DriverError, Function, FunctionAttributes, Stream};
use crate::kernel::{
    ArgKind, JIT_OPTIONS_VERSION, LaunchConfig, LaunchRefusal, ModuleImage, PtxKernelDescriptor,
    Target,
};

/// Why a kernel was not loaded or not launched.
#[derive(Debug)]
pub enum ModuleRefusal {
    Driver(DriverError),
    /// The card is not the descriptor's target.
    TargetMismatch {
        target: Target,
        card: (u32, u32),
    },
    /// The image is not the one the descriptor was built for.
    ImageMismatch,
    LocalMemory {
        kernel: String,
        reported: u32,
        max: u32,
    },
    Registers {
        reported: u32,
        max: u32,
    },
    StaticShared {
        reported: u32,
        max: u32,
    },
    MaxThreads {
        reported: u32,
        written_for: u32,
    },
    ArgumentCount {
        given: usize,
        expected: usize,
    },
    ArgumentKind {
        index: usize,
        expected: ArgKind,
    },
    Launch(LaunchRefusal),
}

impl fmt::Display for ModuleRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ModuleRefusal {}

impl From<DriverError> for ModuleRefusal {
    fn from(error: DriverError) -> Self {
        Self::Driver(error)
    }
}

const fn target_capability(target: Target) -> (u32, u32) {
    match target {
        Target::Sm86 => (8, 6),
        Target::Sm89 => (8, 9),
        Target::Sm121a => (12, 1),
    }
}

/// A kernel loaded on one card, with the figures the driver reported for it.
/// **A diagnostic per-kernel timer** (`--diagnostics nvidia-kernel-profile`, under which no decode graph is recorded and
/// no tensor graph replayed, so every launch is seen): each launch is bracketed by two events on its stream, and [`profile::report`] sums the times by kernel
/// name. Off by default; a step then costs two event records a launch.
pub mod profile {
    use super::{Function, Stream};
    use crate::driver::{DriverError, Event};
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    static LOG: Mutex<Vec<(usize, Event, Event)>> = Mutex::new(Vec::new());
    static NAMES: Mutex<BTreeMap<usize, String>> = Mutex::new(BTreeMap::new());

    /// Remembers the name of the function behind a handle, for the report (only while profiling).
    pub(crate) fn register(handle: usize, name: &str) {
        if on() {
            NAMES
                .lock()
                .expect("profile names")
                .insert(handle, name.to_owned());
        }
    }

    fn on() -> bool {
        crate::diagnostics::kernel_profile_on()
    }

    pub(crate) fn start(
        function: &Function,
        stream: Option<&Stream>,
    ) -> Result<Option<Event>, DriverError> {
        if !on() {
            return Ok(None);
        }
        let event = function.card().create_event()?;
        event.record(stream)?;
        Ok(Some(event))
    }

    pub(crate) fn finish(
        handle: usize,
        started: Event,
        stream: Option<&Stream>,
    ) -> Result<(), DriverError> {
        let ended = started.same_card_event()?;
        ended.record(stream)?;
        LOG.lock()
            .expect("profile log")
            .push((handle, started, ended));
        Ok(())
    }

    /// Forgets what was recorded.
    pub fn reset() {
        LOG.lock().expect("profile log").clear();
    }

    /// `(kernel name, launches, milliseconds)` by total time, largest first, once the stream has finished.
    ///
    /// # Errors
    /// A driver refusal reading the events.
    pub fn report() -> Result<Vec<(String, u64, f64)>, DriverError> {
        let log = LOG.lock().expect("profile log");
        let names = NAMES.lock().expect("profile names");
        let mut by_name: BTreeMap<&str, (u64, f64)> = BTreeMap::new();
        for (handle, started, ended) in log.iter() {
            ended.synchronize()?;
            let name = names.get(handle).map_or("?", String::as_str);
            let entry = by_name.entry(name).or_default();
            entry.0 += 1;
            entry.1 += f64::from(ended.elapsed_ms_since(started)?);
        }
        let mut rows: Vec<(String, u64, f64)> = by_name
            .into_iter()
            .map(|(name, (count, ms))| (name.to_owned(), count, ms))
            .collect();
        rows.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok(rows)
    }

    /// `(kernel name, milliseconds)` of every launch in the order it was queued, once the stream has finished.
    ///
    /// # Errors
    /// A driver refusal reading the events.
    pub fn each() -> Result<Vec<(String, f64)>, DriverError> {
        let log = LOG.lock().expect("profile log");
        let names = NAMES.lock().expect("profile names");
        log.iter()
            .map(|(handle, started, ended)| {
                ended.synchronize()?;
                let name = names.get(handle).map_or("?", String::as_str);
                Ok((name.to_owned(), f64::from(ended.elapsed_ms_since(started)?)))
            })
            .collect()
    }
}

pub struct LoadedKernel {
    function: Function,
    descriptor: PtxKernelDescriptor,
    attributes: FunctionAttributes,
}

impl LoadedKernel {
    pub fn attributes(&self) -> FunctionAttributes {
        self.attributes
    }

    pub fn descriptor(&self) -> &PtxKernelDescriptor {
        &self.descriptor
    }

    /// Checks the arguments and the launch against the descriptor, then queues the launch.
    pub fn launch(
        &self,
        config: &LaunchConfig,
        args: &[Arg<'_>],
        stream: Option<&Stream>,
    ) -> Result<(), ModuleRefusal> {
        let declared = &self.descriptor.args;
        if args.len() != declared.len() {
            return Err(ModuleRefusal::ArgumentCount {
                given: args.len(),
                expected: declared.len(),
            });
        }
        for (index, (arg, declared)) in args.iter().zip(declared).enumerate() {
            let fits = matches!(
                (arg, declared.kind),
                (Arg::U32(_), ArgKind::U32 | ArgKind::F32)
                    | (Arg::U64(_), ArgKind::U64 | ArgKind::Ptr)
                    | (Arg::Ptr(_) | Arg::View(_), ArgKind::Ptr)
                    | (Arg::Map(_), ArgKind::Map)
            );
            if !fits {
                return Err(ModuleRefusal::ArgumentKind {
                    index,
                    expected: declared.kind,
                });
            }
        }
        config
            .check(&self.descriptor, self.descriptor.layout().1)
            .map_err(ModuleRefusal::Launch)?;
        self.function.launch(
            config.grid,
            config.block,
            config.dynamic_shared_bytes,
            args,
            stream,
        )?;
        Ok(())
    }
}

type Key = (u32, [u8; 32], u32);

/// The process's loaded kernels.
#[derive(Default)]
pub struct ModuleMap {
    loaded: Mutex<HashMap<Key, Arc<LoadedKernel>>>,
}

impl ModuleMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.loaded.lock().expect("registry lock").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The kernel on `card`, loaded once per (card, fingerprint).
    pub fn load(
        &self,
        card: &Arc<Card>,
        descriptor: &PtxKernelDescriptor,
        image: &ModuleImage,
    ) -> Result<Arc<LoadedKernel>, ModuleRefusal> {
        let rebuilt = PtxKernelDescriptor::new(
            descriptor.name.clone(),
            descriptor.target,
            descriptor.args.clone(),
            descriptor.bounds,
            image,
        );
        if rebuilt.fingerprint() != descriptor.fingerprint() {
            return Err(ModuleRefusal::ImageMismatch);
        }
        let key = (
            card.info().ordinal,
            descriptor.fingerprint(),
            JIT_OPTIONS_VERSION,
        );
        if let Some(found) = self.loaded.lock().expect("registry lock").get(&key) {
            return Ok(Arc::clone(found));
        }
        let capability = card.info().compute_capability;
        let runs_the_profile = capability == target_capability(descriptor.target)
            // sm_86 PTX is forward compatible: an Ada card runs the Ampere profile (see `target_of`).
            || (descriptor.target == Target::Sm86 && capability == (8, 9));
        if !runs_the_profile {
            return Err(ModuleRefusal::TargetMismatch {
                target: descriptor.target,
                card: capability,
            });
        }
        let module = card.load_ptx(image.text())?;
        let function = module.function(&descriptor.name)?;
        let attributes = function.attributes()?;
        let bounds = descriptor.bounds;
        if attributes.local_bytes > bounds.max_local_bytes {
            return Err(ModuleRefusal::LocalMemory {
                kernel: descriptor.name.clone(),
                reported: attributes.local_bytes,
                max: bounds.max_local_bytes,
            });
        }
        if let Some(max) = bounds.max_registers
            && attributes.registers > max
        {
            return Err(ModuleRefusal::Registers {
                reported: attributes.registers,
                max,
            });
        }
        if attributes.static_shared_bytes > bounds.static_shared_bytes {
            return Err(ModuleRefusal::StaticShared {
                reported: attributes.static_shared_bytes,
                max: bounds.static_shared_bytes,
            });
        }
        if attributes.max_threads_per_block < bounds.max_threads {
            return Err(ModuleRefusal::MaxThreads {
                reported: attributes.max_threads_per_block,
                written_for: bounds.max_threads,
            });
        }
        let kernel = Arc::new(LoadedKernel {
            function,
            descriptor: descriptor.clone(),
            attributes,
        });
        let mut loaded = self.loaded.lock().expect("registry lock");
        Ok(Arc::clone(loaded.entry(key).or_insert(kernel)))
    }
}
