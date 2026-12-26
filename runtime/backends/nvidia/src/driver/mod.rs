// =============================================================================
// File: mod.rs
// Description: The CUDA driver layer: dlopen of libcuda, device and context, memory, streams, peer
//              access and module loading. `ffi` is the one module with unsafe code.
// =============================================================================
pub mod arena;
pub mod audit;
pub mod ffi;
mod free_figure;
pub mod modules;

pub use arena::{Arena, ArenaFull};
pub(crate) use ffi::MappedFile;
pub(crate) use ffi::PinnedPlaces;
pub use ffi::STREAM_WAIT_STUCK;
#[cfg(test)]
pub use ffi::leaked_host_pages;
#[cfg(windows)]
pub use ffi::windows_host_memory;
pub use ffi::{
    Arg, CLASS_GRANULE, Card, CardInfo, DeviceBuffer, DeviceView, Driver, DriverError, Event,
    Function, FunctionAttributes, GrowableBuffer, HOST_PAGE, HostRange, HostRegistration,
    LoadedModule, PinnedBuffer, PinnedPageMaker, ROOM_PRECHECK_SHORT, Stream, StreamKind,
    host_available_memory, nvml_free_memory, nvml_process_used_memory, nvml_topology_levels,
    pinned_live_bytes, zeroed_host_bytes,
};
pub use modules::{LoadedKernel, ModuleMap, ModuleRefusal, profile};

/// **Which served models on one card hold a step of their own in flight** (a plain step, a chained round or a verify
/// waiting for its commit): each model writes its own key at the end of every word it runs ([`Self::set`]), so a word's
/// end can see another model's step on the same card. One a card ([`Card::steps`]); a host test's fake engine holds one
/// of its own.
#[derive(Debug, Default)]
pub(crate) struct CardSteps(std::sync::Mutex<std::collections::BTreeSet<u64>>);

impl CardSteps {
    /// Records whether the model of `key` holds a step in flight now.
    pub(crate) fn set(&self, key: u64, live: bool) {
        let mut models = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if live {
            models.insert(key);
        } else {
            models.remove(&key);
        }
    }

    /// Whether any model on the card holds a step in flight.
    #[must_use]
    pub(crate) fn any(&self) -> bool {
        !self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty()
    }
}

/// **The way a copy batch goes**: from the card to the host, or from the host to the card. Each way has its own copy
/// engine on the card and its own window ([`CopyWindow`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CopyWay {
    ToHost,
    ToCard,
}

/// **The copy batches one card holds in flight, over every model's transfer queue on it** (`done` the handle a batch is
/// read complete by: the event recorded after its copies, held weakly since the event holds the card). A batch is
/// admitted while its way's batches not yet complete hold nothing, or hold `bytes` less than the way's window, so the
/// copy engine of a way never holds more than its window queued ahead of the card's own copies that go the same way.
#[derive(Debug)]
pub(crate) struct CopyWindow<T> {
    batches: std::collections::VecDeque<(CopyWay, u64, T)>,
}

impl<T> Default for CopyWindow<T> {
    fn default() -> Self {
        Self {
            batches: std::collections::VecDeque::new(),
        }
    }
}

impl<T> CopyWindow<T> {
    /// **Forgets the batches `done` reads complete**; a batch whose state cannot be read answers its error and stays.
    ///
    /// # Errors
    /// The first error `done` answers.
    pub fn settle<E>(&mut self, mut done: impl FnMut(&T) -> Result<bool, E>) -> Result<(), E> {
        let mut kept = std::collections::VecDeque::with_capacity(self.batches.len());
        let mut failed = None;
        for batch in self.batches.drain(..) {
            match done(&batch.2) {
                Ok(true) => {}
                Ok(false) => kept.push_back(batch),
                Err(error) => {
                    failed.get_or_insert(error);
                    kept.push_back(batch);
                }
            }
        }
        self.batches = kept;
        failed.map_or(Ok(()), Err)
    }

    /// The bytes the batches going `way` hold in flight.
    #[must_use]
    pub fn held_bytes(&self, way: CopyWay) -> u64 {
        self.batches
            .iter()
            .filter(|batch| batch.0 == way)
            .map(|batch| batch.1)
            .sum()
    }

    /// The batches held in flight, both ways.
    #[must_use]
    pub fn held(&self) -> usize {
        self.batches.len()
    }

    /// **Whether a batch of `bytes` going `way` enters a window of `window` bytes that way**: always where the way holds
    /// nothing, else where the bytes held and the batch's fit the window.
    #[must_use]
    pub fn admits(&self, way: CopyWay, bytes: u64, window: u64) -> bool {
        let held = self.held_bytes(way);
        held == 0 || held.saturating_add(bytes) <= window
    }

    /// Holds a batch of `bytes` going `way`, read complete by `done`.
    pub fn hold(&mut self, way: CopyWay, bytes: u64, done: T) {
        self.batches.push_back((way, bytes, done));
    }
}
