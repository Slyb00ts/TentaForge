// =============================================================================
// File: repr.rs
// Description: Everything that crosses the boundary, in the layout it crosses in. Plain integers,
//              fixed arrays and slice descriptors — no Rust type whose layout Rust may change.
// Example: SubmissionIntentRepr { raw: 7 }
// =============================================================================

use crate::plugin::error::{PluginRefusal, PluginResult, VariantSubject};
use crate::plugin::groups::GroupFunction;
use tenta_core_types::{ContentHash, SecurityContextId, TenantId};

#[path = "repr_speech.rs"]
mod speech;
pub use speech::*;

/// An opaque handle.
///
/// Two numbers, and both of them matter. `raw` is the plugin's own identity for the thing; it means
/// nothing on this side and is never interpreted. `generation` is the core's, and it is what makes
/// a handle from a dead incarnation refusable rather than merely wrong: after a worker restarts,
/// every handle it ever issued carries a generation the core no longer accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct OpaqueHandle {
    pub raw: u64,
    pub generation: u64,
}

impl OpaqueHandle {
    pub const NULL: Self = Self {
        raw: 0,
        generation: 0,
    };

    #[must_use]
    pub const fn new(raw: u64, generation: u64) -> Self {
        Self { raw, generation }
    }

    #[must_use]
    pub const fn is_null(self) -> bool {
        self.raw == 0
    }

    /// Checks the handle against the generation that is live now.
    ///
    /// This is the fence. It is a method on the handle rather than a check at each call site for
    /// the same reason the epoch check in `tenta-plan` is a method: a check a caller has to
    /// remember is a check a caller eventually forgets.
    pub fn fenced(self, live: u64) -> PluginResult<Self> {
        if self.generation == live {
            return Ok(self);
        }
        Err(PluginRefusal::StaleGeneration {
            expected: live,
            observed: self.generation,
        })
    }
}

macro_rules! handle {
    ($($name:ident),+ $(,)?) => {
        $(
            /// An opaque handle. Its numeric value belongs to the plugin and is never interpreted
            /// on this side.
            #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
            #[repr(transparent)]
            pub struct $name(pub OpaqueHandle);

            impl $name {
                pub const NULL: Self = Self(OpaqueHandle::NULL);

                #[must_use]
                pub const fn new(raw: u64, generation: u64) -> Self {
                    Self(OpaqueHandle::new(raw, generation))
                }

                #[must_use]
                pub const fn is_null(self) -> bool {
                    self.0.is_null()
                }

                #[must_use]
                pub const fn generation(self) -> u64 {
                    self.0.generation
                }

                /// Refuses a handle from a fenced generation.
                pub fn fenced(self, live: u64) -> PluginResult<Self> {
                    self.0.fenced(live).map(Self)
                }
            }
        )+
    };
}

handle!(
    BackendHandle,
    DeviceHandle,
    QueueHandle,
    EventHandle,
    ExecutableHandle,
    StateHandle,
    StoreHandle,
    AttemptResultHandle,
    ModelLoadHandle,
    ModelHandle,
    WorkspaceHandle,
);

/// Lookup witnesses into the retained original source operation, never an independent grant.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceOperationContext {
    pub struct_size: u64,
    pub revision: u32,
    pub reserved: u32,
    pub endpoint_id: u64,
    pub parent_incarnation: u64,
    pub row_id: u64,
    pub row_incarnation: u64,
    pub transport_incarnation: u64,
    pub operation_nonce: u64,
}

impl SourceOperationContext {
    pub fn admit_header(&self, function: GroupFunction) -> PluginResult<()> {
        if self.struct_size != std::mem::size_of::<Self>() as u64
            || self.revision != 1
            || self.reserved != 0
            || self.endpoint_id == 0
            || self.parent_incarnation == 0
            || self.transport_incarnation == 0
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(())
    }

    pub fn admit_installation(&self, function: GroupFunction) -> PluginResult<()> {
        self.admit_header(function)?;
        if self.row_id != 0 || self.row_incarnation != 0 || self.operation_nonce != 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(())
    }

    pub fn admit_operation(&self, function: GroupFunction) -> PluginResult<()> {
        self.admit_header(function)?;
        if self.row_id == 0 || self.row_incarnation == 0 || self.operation_nonce == 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(())
    }
}

/// Fixed initialized source request storage; its identifiers select retained original owners.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceParentRequest {
    pub struct_size: u64,
    pub revision: u32,
    pub kind: u32,
    pub operation: SourceOperationContext,
    pub sequence: u64,
    pub site: u64,
    pub allocation_nonce: u64,
    pub owner_observation: u64,
    pub native_plan: u64,
    pub receipt: u64,
}

impl SourceParentRequest {
    pub fn admit_fields(&self, function: GroupFunction) -> PluginResult<()> {
        self.operation.admit_operation(function)?;
        if self.struct_size != std::mem::size_of::<Self>() as u64
            || self.revision != 1
            || self.sequence == 0
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let expected = match self.kind {
            1 => 4,
            2 => 1,
            3 | 4 => 7,
            5 => 21,
            6 => 12,
            7 | 8 => 20,
            9 => 28,
            _ => return Err(PluginRefusal::MalformedBuffer { function }),
        };
        let present = u8::from(self.site != 0)
            | (u8::from(self.allocation_nonce != 0) << 1)
            | (u8::from(self.owner_observation != 0) << 2)
            | (u8::from(self.native_plan != 0) << 3)
            | (u8::from(self.receipt != 0) << 4);
        if present != expected {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(())
    }
}

/// The caller retains this complete initialized reply before entering its borrowed endpoint.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceParentReply {
    pub struct_size: u64,
    pub revision: u32,
    pub status: u32,
    pub operation: SourceOperationContext,
    pub sequence: u64,
    pub phase: u32,
    pub outcome: u32,
    pub receipt: u64,
    pub reserved: u64,
}

impl SourceParentReply {
    pub fn admit_for(
        &self,
        request: &SourceParentRequest,
        returned: super::status::Status,
        function: GroupFunction,
    ) -> PluginResult<()> {
        request.admit_fields(function)?;
        let status = super::status::Status(self.status);
        let _ = status.name()?;
        if self.struct_size != std::mem::size_of::<Self>() as u64
            || self.revision != 1
            || self.reserved != 0
            || self.operation != request.operation
            || self.sequence != request.sequence
            || self.phase > 8
            || returned != status
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let valid = if status.is_ok() {
            self.receipt != 0
                && match self.outcome {
                    1 => request.kind != 2,
                    4 => request.kind == 2,
                    _ => false,
                }
        } else {
            self.receipt == 0 && matches!(self.outcome, 0 | 3)
        };
        if !valid {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(())
    }
}

/// A local borrowed endpoint whose target lifetime belongs to the original registration.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SourceParentEndpoint {
    pub struct_size: usize,
    pub revision: u32,
    pub reserved: u32,
    pub context: *mut core::ffi::c_void,
    pub callback: Option<
        extern "C" fn(
            *mut core::ffi::c_void,
            *const SourceParentRequest,
            *mut SourceParentReply,
        ) -> super::status::Status,
    >,
}

impl SourceParentEndpoint {
    pub fn admit_for_installation(
        &self,
        context: &SourceOperationContext,
        function: GroupFunction,
    ) -> PluginResult<()> {
        context.admit_installation(function)?;
        if std::mem::size_of::<usize>() != 8
            || self.struct_size != std::mem::size_of::<Self>()
            || self.revision != 1
            || self.reserved != 0
            || self.context.is_null()
            || self.callback.is_none()
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(())
    }
}

/// The security and device-incarnation context for one model-load call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ModelLoadContextRepr {
    pub struct_size: u64,
    pub security: SecurityEnvelope,
    pub device_incarnation: u64,
    pub source_operation: SourceOperationContext,
}

impl ModelLoadContextRepr {
    pub fn admit(&self, function: GroupFunction) -> PluginResult<()> {
        crate::plugin::version::admit_struct_size(
            "ModelLoadContextRepr",
            std::mem::size_of::<Self>(),
            usize::try_from(self.struct_size)
                .map_err(|_| PluginRefusal::MalformedBuffer { function })?,
        )
        .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
        self.source_operation.admit_operation(function)?;
        if self.device_incarnation == 0
            || self.security.security_context == 0
            || self.security.tenant == 0
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(())
    }
}

/// The immutable model-loading limits and profile returned by a backend.
/// This row describes model-loading limits; it does not authorize loading or execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ModelArtifactLoadCapabilityRepr {
    pub struct_size: usize,
    pub profile: ProfileRefRepr,
    pub manifest_version: u32,
    pub supported_encodings: u64,
    pub supported_schedule_classes: u64,
    pub max_chunk_bytes: u64,
    /// **ABI 18: the registry-assigned destination encodings the backend can compute** (ADR-0012
    /// amendment, 2026-10-04). Bit `b` of word `w` is code `64 + 64*w + b`, the code
    /// `tenta_core_types::encoding_code` assigns to a `NumericRegistry` identity in one of its two
    /// layouts. A set bit is a claim that a kernel exists; a manifest naming a destination outside
    /// the selected profile and this row is refused before any load.
    pub supported_registry_encodings:
        [u64; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS],
    /// **ABI 36: the most tickets a backend keeps live on one executable of this profile**
    /// (ADR-0064), or zero for a backend that declares no `async-step` group. One is a legal and
    /// useful answer (the host's work between rounds still overlaps the device step); a backend
    /// whose engine owns one set of scratch and row buffers answers one.
    pub max_in_flight: u32,
    /// **ABI 36: the most words in flight on one seat**: zero exactly when `max_in_flight` is, one
    /// otherwise, or **two (ABI 44) for an executable that chains greedy steps** (two live tickets
    /// of `enqueue_step_greedy`, the second taking its token from the first's pick); a backend
    /// answers it per loaded model and composition.
    pub max_in_flight_per_seat: u32,
}

impl ModelArtifactLoadCapabilityRepr {
    pub const MAX_MODEL_CHUNK_BYTES: u64 = 16 * 1024 * 1024;
    /// **The most bytes a receiver holds of writes that arrived ahead of their tensor's order**
    /// (ADR-0013 amendment of 2026-12-06): a tensor's bytes are written ascending, so a receiver that
    /// places each tensor as it arrives holds nothing aside from a host that keeps the contract; one
    /// that places so may hold a write that does not begin where its tensor's bytes end until the gap
    /// fills, at most this many bytes a load, and refuses one past it as `INVALID` before any effect.
    /// Not a layout word: no version moves with it.
    pub const MOST_HELD_AHEAD_BYTES: u64 = 64 * 1024 * 1024;
    /// ADR-0035: the chunk-tree manifest. Version 1 is refused at registration and by the codec.
    pub const MANIFEST_VERSION: u32 = 2;
    /// The fixed encoding codes a capability row may advertise: 0 to 9, code 9 the raw `Q8_0` a profile keeps as a GGUF
    /// file stores it (ADR-0012 amendment of 2026-12-08). Not a layout word: no version moves with it.
    pub const KNOWN_ENCODINGS: u64 = 0b11_1111_1111;
    /// The schedule classes a capability row may name: 0 the dense engine, 1 the mixed engine and
    /// 2 the encoder-decoder speech schedule (ADR-0016 amendment of 2026-10-27), 3 the voice
    /// schedule (ADR-0016 amendment of 2026-11-01), 4 the routed-experts schedule (ADR-0016
    /// amendment of 2026-11-05), 5 the routed-stream schedule, with NVIDIA's `Stream` engine, the
    /// first that computes it (ADR-0068 amendment of 2026-12-08, TF-P02-140), and 6 VoxCPM2's
    /// speech-patches schedule, with the Apple GPU's engine the first (ADR-0016 amendment of 2026-12-18,
    /// ADR-0071).
    /// Class 7 is reserved for the Nano Preview hybrid.
    pub const KNOWN_SCHEDULE_CLASSES: u64 = 0xff;
    /// The most tickets any backend may keep live on one executable (ABI 36).
    pub const MAX_IN_FLIGHT_LIMIT: u32 = 64;

    /// Whether the row declares the asynchronous-step figures (ABI 36): `max_in_flight` is not zero.
    #[must_use]
    pub const fn declares_async_step(&self) -> bool {
        self.max_in_flight != 0
    }

    pub fn validate(&self, requested: &ProfileRefRepr) -> PluginResult<()> {
        if crate::plugin::version::admit_struct_size(
            "ModelArtifactLoadCapabilityRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .is_err()
            || requested.admit().is_err()
            || self.profile.admit().is_err()
            || self.profile != *requested
            || self.manifest_version != Self::MANIFEST_VERSION
            || (self.supported_encodings == 0
                && self
                    .supported_registry_encodings
                    .iter()
                    .all(|word| *word == 0))
            || self.supported_encodings & !Self::KNOWN_ENCODINGS != 0
            || self.supported_schedule_classes == 0
            || self.supported_schedule_classes & !Self::KNOWN_SCHEDULE_CLASSES != 0
            || self.max_chunk_bytes != Self::MAX_MODEL_CHUNK_BYTES
            || !self.registry_bits_are_weight_encodings()
            || !self.async_step_figures_are_sound()
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetModelLoadCapability,
            });
        }
        Ok(())
    }

    /// **The ABI 36 figures state either no asynchronous steps (both zero) or a bounded count of
    /// tickets with one word in flight per seat (ADR-0064), or two where the executable chains
    /// greedy steps and keeps at least two tickets** (ABI 44).
    fn async_step_figures_are_sound(&self) -> bool {
        (self.max_in_flight == 0 && self.max_in_flight_per_seat == 0)
            || ((1..=Self::MAX_IN_FLIGHT_LIMIT).contains(&self.max_in_flight)
                && matches!(self.max_in_flight_per_seat, 1 | 2)
                && (self.max_in_flight_per_seat == 1 || self.max_in_flight >= 2))
    }

    /// **Every registry bit names a weight encoding** (ADR-0012 amendment; ABI 18 review
    /// MEDIUM-4): a registered identity's code, of a storage format, that no fixed code already
    /// spells. A bit for an unregistered ordinal, a codebook, grid or mask, or the registry
    /// spelling of a fixed code claims an encoding no manifest may carry.
    fn registry_bits_are_weight_encodings(&self) -> bool {
        use tenta_core_types::encoding_code::{REGISTRY_ENCODING_BASE, is_weight_encoding_code};
        self.supported_registry_encodings
            .iter()
            .enumerate()
            .all(|(word, bits)| {
                (0..64_u32).all(|bit| {
                    bits & (1 << bit) == 0
                        || u32::try_from(word).is_ok_and(|word| {
                            is_weight_encoding_code(REGISTRY_ENCODING_BASE + 64 * word + bit)
                        })
                })
            })
    }

    /// **Whether this row advertises `code`** as a destination it computes: the comparison the
    /// host makes for every destination of a manifest before it begins the load.
    #[must_use]
    pub fn advertises(&self, code: u32) -> bool {
        tenta_core_types::encoding_code::capability_advertises(
            self.supported_encodings,
            &self.supported_registry_encodings,
            code,
        )
    }
}

/// The declared dimensions and recurrence parameters of one admitted model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ModelShapeRepr {
    pub struct_size: usize,
    pub layers: u64,
    pub hidden: u64,
    pub feed_forward: u64,
    pub query_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub kv_elements: u64,
    pub rotary_dim: u64,
    pub rope_base_bits: u32,
    pub epsilon_bits: u32,
    pub context: u64,
    pub vocabulary: u64,
    pub recurrence_present: u32,
    pub recurrence_reserved: u32,
    pub recurrence_state: u64,
    pub recurrence_key_heads: u64,
    pub recurrence_value_heads: u64,
    pub recurrence_conv_kernel: u64,
    pub recurrence_full_attention_interval: u64,
    /// The routed feed-forward block (ABI 40, ADR-0066): all zero when the model has none.
    pub moe: MoeShapeRepr,
    /// The residual-stream block (ABI 47, ADR-0068): all zero when the model has none.
    pub stream: StreamShapeRepr,
    /// The key/value layers stated one by one (ABI 75, ADR-0013 amendment of 2026-12-06): all zero when every layer
    /// owns keys and values of the shape's one width.
    pub kv_layout: KvLayoutRepr,
    /// The tokens no pick of the model's own rows ever answers (ABI 85, ADR-0013 amendment of 2026-12-17): the file's
    /// `tokenizer.ggml.suppress_tokens` or a release's `generation_config.json` `suppress_tokens`; none for a file that
    /// names none.
    pub suppressed: SuppressedTokensRepr,
    /// ABI 90. Sparse layer bits, GDP value width, corrections and streams.
    /// All four words are zero for periodic and dense shapes.
    pub gdp: [u64; 4],
}

/// **The tokens a model's picks never answer** as they cross the boundary (ABI 85, ADR-0013 amendment of 2026-12-17 on a
/// model's suppressed tokens): the ids a release's generation configuration suppresses (Gemma 4's `<image|>` and
/// `<audio|>`, whose embedding rows the instruction-tuned model still scores), `count` of them in ascending order at the
/// front of `ids`, every later word zero. Every pick of a row of the model's own head, greedy, chained, sampled and
/// verify alike, reads a suppressed id's logit as negative infinity, as llama.cpp's sampler biases them; a row whose
/// every other logit is negative infinity or NaN picks no token. A model that names none carries [`Self::NONE`] and picks
/// as before. Admitted with the shape on both sides before any effect: at most [`Self::MOST`] ids, ascending and distinct,
/// each below the shape's vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SuppressedTokensRepr {
    pub count: u32,
    pub reserved: u32,
    pub ids: [u32; 16],
}

impl SuppressedTokensRepr {
    /// The most ids the block carries.
    pub const MOST: usize = 16;

    /// No suppressed token: the whole block zero.
    pub const NONE: Self = Self {
        count: 0,
        reserved: 0,
        ids: [0; 16],
    };

    /// **The block of `ids`**, sorted and deduplicated; `None` where more than [`Self::MOST`] distinct ids remain.
    #[must_use]
    pub fn of(ids: &[u32]) -> Option<Self> {
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() > Self::MOST {
            return None;
        }
        let mut block = Self::NONE;
        block.count = u32::try_from(sorted.len()).ok()?;
        for (slot, id) in block.ids.iter_mut().zip(sorted) {
            *slot = id;
        }
        Some(block)
    }

    /// The ids the block names, in ascending order (empty for a malformed count, which admission refuses).
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        self.ids.get(..self.count as usize).unwrap_or(&[])
    }

    /// **The one definition of the mask** (the review of b2ccfeac1, its High 2): each named element of `row` that is not
    /// a NaN set to negative infinity, a NaN kept (so a sampled pick refuses the row and a row of nothing but NaN names no
    /// token, as without the mask), an id past the row ignored. Every device's mask answers these bits.
    pub fn mask_row(ids: &[u32], row: &mut [f32]) {
        for id in ids {
            if let Some(value) = usize::try_from(*id).ok().and_then(|at| row.get_mut(at))
                && !value.is_nan()
            {
                *value = f32::NEG_INFINITY;
            }
        }
    }

    /// Whether the block is well formed for a vocabulary of `vocabulary` rows.
    #[must_use]
    pub fn admit(&self, vocabulary: u64) -> bool {
        let count = self.count as usize;
        let (Some(named), Some(past)) = (self.ids.get(..count), self.ids.get(count..)) else {
            return false;
        };
        self.reserved == 0
            && past.iter().all(|word| *word == 0)
            && named
                .windows(2)
                .all(|pair| matches!(pair, [low, high] if low < high))
            && named.iter().all(|id| u64::from(*id) < vocabulary)
    }
}

/// **One attention kind's figures** of a [`KvLayoutRepr`] (ABI 75), `tenta_core_types::AttentionWidths` as it crosses
/// the boundary: the elements one cache position of one layer of the kind holds (its key/value heads times its head
/// width), the head width, the rotated frequency pairs of a head, and the positions a query sees (zero for every earlier
/// position, the full kind's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct AttentionKindRepr {
    pub kv_elements: u64,
    pub head_dim: u64,
    pub rotated_pairs: u64,
    pub window: u64,
}

impl AttentionKindRepr {
    /// No kind: every word zero.
    pub const NONE: Self = Self {
        kv_elements: 0,
        head_dim: 0,
        rotated_pairs: 0,
        window: 0,
    };

    fn of(kind: tenta_core_types::AttentionWidths) -> Self {
        Self {
            kv_elements: kind.kv_elements as u64,
            head_dim: kind.head_dim as u64,
            rotated_pairs: kind.rotated_pairs as u64,
            window: kind.window.map_or(0, |window| window as u64),
        }
    }

    /// The host figures, `None` where a word does not fit `usize`.
    fn widths(&self) -> Option<tenta_core_types::AttentionWidths> {
        let word = |value: u64| usize::try_from(value).ok();
        Some(tenta_core_types::AttentionWidths {
            kv_elements: word(self.kv_elements)?,
            head_dim: word(self.head_dim)?,
            rotated_pairs: word(self.rotated_pairs)?,
            window: match self.window {
                0 => None,
                window => Some(word(window)?),
            },
        })
    }
}

/// **The key/value layers stated one by one** as they cross the boundary (ABI 75, ADR-0013 amendment of 2026-12-06):
/// `tenta_core_types::KvLayout`, fourteen little-endian words appended to the model shape. Every word is zero when
/// `layout_present` is zero (every model whose layers own keys and values of one width). When it is one: the first
/// `owning_layers` layers own their keys and values and every later layer reads the last owning layer of its kind; bit
/// `l` of `windowed_layers` (word `l / 64`, bit `l % 64`) says layer `l` is of the windowed kind, no bit past the
/// shape's layers; the windowed kind has a window and the full kind none; and the widest key/value heads and head of
/// the kinds the layers are of are the shape's own `kv_heads` and `head_dim` (Gemma 4: the 12B states 8 key heads of 512
/// where its sliding layers hold 8 of 256 and its full layers 1 of 512). A block that breaks any of it is refused before
/// any effect, on both sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct KvLayoutRepr {
    pub layout_present: u64,
    pub owning_layers: u64,
    pub windowed_layers: [u64; 4],
    pub windowed: AttentionKindRepr,
    pub full: AttentionKindRepr,
}

impl KvLayoutRepr {
    /// No layout: the whole block zero.
    pub const NONE: Self = Self {
        layout_present: 0,
        owning_layers: 0,
        windowed_layers: [0; 4],
        windowed: AttentionKindRepr::NONE,
        full: AttentionKindRepr::NONE,
    };

    /// The block of a host shape's layout (`None` is [`Self::NONE`]).
    #[must_use]
    pub fn of(layout: Option<&tenta_core_types::KvLayout>) -> Self {
        layout.map_or(Self::NONE, |layout| {
            let mut windowed_layers = [0_u64; 4];
            for layer in (0..layout.layers()).filter(|layer| layout.is_windowed(*layer)) {
                if let Some(word) = windowed_layers.get_mut(layer / 64) {
                    *word |= 1 << (layer % 64);
                }
            }
            Self {
                layout_present: 1,
                owning_layers: layout.owning_layers() as u64,
                windowed_layers,
                windowed: AttentionKindRepr::of(layout.windowed_kind()),
                full: AttentionKindRepr::of(layout.full_kind()),
            }
        })
    }

    /// **The host layout of `layers` layers this block names**, or `None` for a block with none, or one that states no
    /// layout `tenta_core_types::KvLayout::new` admits (which [`ModelShapeRepr::admit`] refuses before this is asked).
    #[must_use]
    pub fn layout(&self, layers: u64) -> Option<tenta_core_types::KvLayout> {
        if self.layout_present != 1 {
            return None;
        }
        let layers = usize::try_from(layers).ok()?;
        if layers > tenta_core_types::KV_LAYOUT_MAX_LAYERS {
            return None;
        }
        let windowed: Vec<bool> = (0..layers).map(|layer| self.windowed_bit(layer)).collect();
        tenta_core_types::KvLayout::new(
            &windowed,
            usize::try_from(self.owning_layers).ok()?,
            self.windowed.widths()?,
            self.full.widths()?,
        )
    }

    /// Whether bit `layer` of the windowed bitmap is set (`false` past the bitmap).
    fn windowed_bit(&self, layer: usize) -> bool {
        self.windowed_layers
            .get(layer / 64)
            .is_some_and(|word| (word >> (layer % 64)) & 1 == 1)
    }

    /// **Admits the block beside the shape's `layers`, `kv_heads` and `head_dim`**: none all zero; one a layout
    /// `KvLayout::new` admits, with no windowed bit past the layers, whose widest kind is the shape's. The shape refuses a
    /// present block beside a recurrence, a routed block or a stream besides ([`ModelShapeRepr::admit_for`]).
    fn admit(&self, layers: u64, kv_heads: u64, head_dim: u64) -> bool {
        match self.layout_present {
            0 => *self == Self::NONE,
            1 => {
                let past_layers = (0..tenta_core_types::KV_LAYOUT_MAX_LAYERS as u64)
                    .filter(|layer| *layer >= layers)
                    .any(|layer| self.windowed_bit(layer as usize));
                if past_layers {
                    return false;
                }
                let Some(layout) = self.layout(layers) else {
                    return false;
                };
                let (widest_heads, widest_head) = layout.widest();
                widest_heads as u64 == kv_heads && widest_head as u64 == head_dim
            }
            _ => false,
        }
    }
}

/// **The routed feed-forward of a mixture-of-experts model** as it crosses the boundary (ABI 40,
/// ADR-0066), eight little-endian words appended to the model shape. Every field is zero when
/// `moe_present` is zero; when it is one, the counts are positive, `top_k` is at most
/// `expert_count`, `moe_layers` is positive, `shared_width` is positive exactly when
/// `shared_experts` is, and `shared_gate` (ABI 47, ADR-0068 section 13.1; the reserved word of
/// ABI 40) is `0` (no shared expert, or an ungated one) or `1` (a sigmoid scalar a row scales the
/// shared expert's output), `1` only beside a shared expert. Which layers are routed (the leading dense
/// layers, a step, an arbitrary pattern) is the manifest's per-layer list, not this block's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct MoeShapeRepr {
    pub moe_present: u64,
    pub expert_count: u64,
    pub top_k: u64,
    pub expert_width: u64,
    pub shared_experts: u64,
    pub shared_width: u64,
    pub moe_layers: u64,
    pub shared_gate: u64,
}

impl MoeShapeRepr {
    /// No routed block: the whole block zero.
    pub const NONE: Self = Self {
        moe_present: 0,
        expert_count: 0,
        top_k: 0,
        expert_width: 0,
        shared_experts: 0,
        shared_width: 0,
        moe_layers: 0,
        shared_gate: 0,
    };

    /// The block of a host shape's routed feed-forward (`None` is [`Self::NONE`]).
    #[must_use]
    pub fn of(shape: Option<&tenta_core_types::MoeShape>) -> Self {
        shape.map_or(Self::NONE, |moe| Self {
            moe_present: 1,
            expert_count: moe.expert_count as u64,
            top_k: moe.top_k as u64,
            expert_width: moe.expert_width as u64,
            shared_experts: moe.shared_experts as u64,
            shared_width: moe.shared_width as u64,
            moe_layers: moe.moe_layers as u64,
            shared_gate: u64::from(moe.shared_gate),
        })
    }

    /// The host shape this block names, or `None` for a model without a routed block. Counts that
    /// do not fit `usize` are refused by [`ModelShapeRepr::admit`] before this is asked.
    #[must_use]
    pub fn shape(&self) -> Option<tenta_core_types::MoeShape> {
        (self.moe_present == 1).then_some(tenta_core_types::MoeShape {
            expert_count: self.expert_count as usize,
            top_k: self.top_k as usize,
            expert_width: self.expert_width as usize,
            shared_experts: self.shared_experts as usize,
            shared_width: self.shared_width as usize,
            moe_layers: self.moe_layers as usize,
            shared_gate: self.shared_gate == 1,
        })
    }

    fn admit(&self, layers: u64) -> bool {
        match self.moe_present {
            0 => *self == Self::NONE,
            1 => {
                self.shared_gate <= 1
                    && (self.shared_gate == 0 || self.shared_experts != 0)
                    && self.expert_count != 0
                    && self.top_k != 0
                    && self.top_k <= self.expert_count
                    && self.expert_width != 0
                    && self.moe_layers != 0
                    && self.moe_layers <= layers
                    && (self.shared_experts == 0) == (self.shared_width == 0)
                    && usize::try_from(self.expert_count).is_ok()
                    && usize::try_from(self.expert_width).is_ok()
                    && usize::try_from(self.shared_experts).is_ok()
                    && usize::try_from(self.shared_width).is_ok()
            }
            _ => false,
        }
    }
}

/// **The residual-stream block of a hyper-connected hybrid model** as it crosses the boundary (ABI
/// 47, ADR-0068 section 13.1), sixteen little-endian words appended to the model shape after the
/// routed block. Every field is zero when `stream_present` is zero (every model before
/// Qwen3.8-Flash-Next); when it is one, `branches`, `branch_rank`, the indexer's four counts, the
/// table's rows, width, heads and convolution are positive, `index_kv_heads` divides
/// `index_heads`, `table_layer` and `draft_layers` are below the model's layer count, and the
/// reserved word is zero. The block states geometry only: the n-gram multipliers, sub-table sizes
/// and offsets are manifest metadata, checked against their derivation at load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct StreamShapeRepr {
    pub stream_present: u64,
    pub branches: u64,
    pub branch_rank: u64,
    pub index_heads: u64,
    pub index_kv_heads: u64,
    pub index_head_dim: u64,
    pub index_budget: u64,
    pub index_block: u64,
    pub table_layer: u64,
    pub table_rows: u64,
    pub table_width: u64,
    pub table_heads: u64,
    pub table_conv_kernel: u64,
    pub table_conv_dilation: u64,
    pub draft_layers: u64,
    pub reserved: u64,
}

impl StreamShapeRepr {
    /// No stream block: the whole block zero.
    pub const NONE: Self = Self {
        stream_present: 0,
        branches: 0,
        branch_rank: 0,
        index_heads: 0,
        index_kv_heads: 0,
        index_head_dim: 0,
        index_budget: 0,
        index_block: 0,
        table_layer: 0,
        table_rows: 0,
        table_width: 0,
        table_heads: 0,
        table_conv_kernel: 0,
        table_conv_dilation: 0,
        draft_layers: 0,
        reserved: 0,
    };

    /// The block of a host shape's stream (`None` is [`Self::NONE`]).
    #[must_use]
    pub fn of(shape: Option<&tenta_core_types::StreamShape>) -> Self {
        shape.map_or(Self::NONE, |stream| Self {
            stream_present: 1,
            branches: stream.branches as u64,
            branch_rank: stream.branch_rank as u64,
            index_heads: stream.index_heads as u64,
            index_kv_heads: stream.index_kv_heads as u64,
            index_head_dim: stream.index_head_dim as u64,
            index_budget: stream.index_budget as u64,
            index_block: stream.index_block as u64,
            table_layer: stream.table_layer as u64,
            table_rows: stream.table_rows as u64,
            table_width: stream.table_width as u64,
            table_heads: stream.table_heads as u64,
            table_conv_kernel: stream.table_conv_kernel as u64,
            table_conv_dilation: stream.table_conv_dilation as u64,
            draft_layers: stream.draft_layers as u64,
            reserved: 0,
        })
    }

    /// The host shape this block names, or `None` for a model without a stream block. Counts that
    /// do not fit `usize` are refused by [`ModelShapeRepr::admit`] before this is asked.
    #[must_use]
    pub fn shape(&self) -> Option<tenta_core_types::StreamShape> {
        (self.stream_present == 1).then_some(tenta_core_types::StreamShape {
            branches: self.branches as usize,
            branch_rank: self.branch_rank as usize,
            index_heads: self.index_heads as usize,
            index_kv_heads: self.index_kv_heads as usize,
            index_head_dim: self.index_head_dim as usize,
            index_budget: self.index_budget as usize,
            index_block: self.index_block as usize,
            table_layer: self.table_layer as usize,
            table_rows: self.table_rows as usize,
            table_width: self.table_width as usize,
            table_heads: self.table_heads as usize,
            table_conv_kernel: self.table_conv_kernel as usize,
            table_conv_dilation: self.table_conv_dilation as usize,
            draft_layers: self.draft_layers as usize,
        })
    }

    fn admit(&self, layers: u64) -> bool {
        match self.stream_present {
            0 => *self == Self::NONE,
            1 => {
                let positive = [
                    self.branches,
                    self.branch_rank,
                    self.index_heads,
                    self.index_kv_heads,
                    self.index_head_dim,
                    self.index_budget,
                    self.index_block,
                    self.table_rows,
                    self.table_width,
                    self.table_heads,
                    self.table_conv_kernel,
                    self.table_conv_dilation,
                ];
                self.reserved == 0
                    && positive.iter().all(|count| *count != 0)
                    && self.index_heads.is_multiple_of(self.index_kv_heads)
                    && self.table_layer < layers
                    && self.draft_layers < layers
                    && positive
                        .iter()
                        .chain([&self.table_layer, &self.draft_layers])
                        .all(|count| usize::try_from(*count).is_ok())
            }
            _ => false,
        }
    }
}

impl ModelShapeRepr {
    /// Canonical ABI 90 shape. A shape match alone is insufficient to
    /// authorize a load. The profile, metadata and source bindings must agree.
    #[must_use]
    pub fn nemochonk_nano() -> Self {
        let shape = tenta_core_types::ModelShape::nemochonk_nano();
        let recurrence = shape.recurrence;
        Self {
            struct_size: std::mem::size_of::<Self>(),
            layers: shape.layers as u64,
            hidden: shape.hidden as u64,
            feed_forward: shape.feed_forward as u64,
            query_heads: shape.query_heads as u64,
            kv_heads: shape.kv_heads as u64,
            head_dim: shape.head_dim as u64,
            kv_elements: shape.kv_elements as u64,
            rotary_dim: shape.rotary_dim as u64,
            rope_base_bits: shape.rope_base.to_bits(),
            epsilon_bits: shape.epsilon.to_bits(),
            context: shape.context as u64,
            vocabulary: shape.vocabulary as u64,
            recurrence_present: u32::from(recurrence.is_some()),
            recurrence_reserved: 0,
            recurrence_state: recurrence.map_or(0, |r| r.state as u64),
            recurrence_key_heads: recurrence.map_or(0, |r| r.key_heads as u64),
            recurrence_value_heads: recurrence.map_or(0, |r| r.value_heads as u64),
            recurrence_conv_kernel: recurrence.map_or(0, |r| r.conv_kernel as u64),
            recurrence_full_attention_interval: recurrence
                .map_or(0, |r| r.full_attention_interval as u64),
            moe: MoeShapeRepr::of(shape.moe.as_ref()),
            stream: StreamShapeRepr::NONE,
            kv_layout: KvLayoutRepr::NONE,
            suppressed: SuppressedTokensRepr::NONE,
            gdp: recurrence
                .and_then(|r| r.gdp)
                .map_or([0; 4], tenta_core_types::GdpSchedule::words),
        }
    }

    /// The dedicated shape boundary for a Nano-capable consumer. Periodic
    /// engines continue to reject this shape through admit_for.
    pub fn admit_nemochonk(&self, function: GroupFunction) -> PluginResult<()> {
        if *self == Self::nemochonk_nano() {
            Ok(())
        } else {
            Err(PluginRefusal::MalformedBuffer { function })
        }
    }

    // Only the Nano placement words know this nonperiodic schedule.
    // Generic engines still require admit_for.
    pub(crate) fn admit_placement_shape(&self, function: GroupFunction) -> PluginResult<()> {
        if self.gdp != [0; 4]
            && matches!(
                function,
                GroupFunction::GetKvBlockBytes
                    | GroupFunction::PlanWorkingSetBytes
                    | GroupFunction::PlanStageWorkingSet
                    | GroupFunction::GetTensorPlacement
                    | GroupFunction::StreamingWindowBytes
            )
        {
            return self.admit_nemochonk(function);
        }
        self.admit_for(function)
    }

    /// **Whether this shape is exactly `shape`**: every dimension, the rotary base and the epsilon bits, and no recurrence or routed block. The one comparison the
    /// placement words (asked before any load, with a shape and no profile) and the host use to recognise a closed profile shape.
    #[must_use]
    pub fn is_exactly(&self, shape: &tenta_core_types::ModelShape) -> bool {
        self.gdp == [0; 4]
            && shape.recurrence.is_none()
            && shape.moe.is_none()
            && shape.stream.is_none()
            && self.recurrence_present == 0
            && [
                (shape.layers, self.layers),
                (shape.hidden, self.hidden),
                (shape.feed_forward, self.feed_forward),
                (shape.query_heads, self.query_heads),
                (shape.kv_heads, self.kv_heads),
                (shape.head_dim, self.head_dim),
                (shape.kv_elements, self.kv_elements),
                (shape.rotary_dim, self.rotary_dim),
                (shape.context, self.context),
                (shape.vocabulary, self.vocabulary),
            ]
            .iter()
            .all(|(declared, given)| *declared as u64 == *given)
            && shape.rope_base.to_bits() == self.rope_base_bits
            && shape.epsilon.to_bits() == self.epsilon_bits
            && KvLayoutRepr::of(shape.kv_layout.as_ref()) == self.kv_layout
    }

    pub fn admit(&self) -> PluginResult<()> {
        self.admit_for(GroupFunction::BeginModelLoad)
    }

    /// [`Self::admit`], with the refusal naming `function`: a shape crosses in the load's snapshot
    /// and, since ABI 14, in the two placement words that size a pool block and a working set for it
    /// before anything is loaded (ADR-0039). One rule, and the refusal says which call it guarded.
    pub fn admit_for(&self, function: GroupFunction) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer { function };
        crate::plugin::version::admit_struct_size(
            "ModelShapeRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.layers == 0
            || self.hidden == 0
            || self.feed_forward == 0
            || self.query_heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.kv_elements == 0
            || self.context == 0
            || self.vocabulary == 0
            // No rotary embedding (the speech profile's shape) states no base either.
            || (self.rotary_dim == 0 && self.rope_base_bits != 0)
            || self.rotary_dim > self.head_dim
            || !self.rotary_dim.is_multiple_of(2)
            || !self.query_heads.is_multiple_of(self.kv_heads)
            || !f32::from_bits(self.rope_base_bits).is_finite()
            || !f32::from_bits(self.epsilon_bits).is_finite()
            || f32::from_bits(self.epsilon_bits) <= 0.0
            || self
                .kv_heads
                .checked_mul(self.head_dim)
                .is_none_or(|kv_elements| kv_elements != self.kv_elements)
            // The common placement paths price only periodic or dense shapes.
            // A GDP implementation must use dedicated profile admission.
            || self.gdp != [0; 4]
            || self.recurrence_present > 1
            || self.recurrence_reserved != 0
        {
            return Err(malformed());
        }
        if self.recurrence_present == 0 {
            if self.recurrence_state != 0
                || self.recurrence_key_heads != 0
                || self.recurrence_value_heads != 0
                || self.recurrence_conv_kernel != 0
                || self.recurrence_full_attention_interval != 0
            {
                return Err(malformed());
            }
        } else if self.recurrence_state == 0
            || self.recurrence_key_heads == 0
            || self.recurrence_value_heads == 0
            || self.recurrence_conv_kernel == 0
            || self.recurrence_full_attention_interval == 0
            || self.recurrence_full_attention_interval > self.layers
            || self.recurrence_key_heads == 0
            || !self
                .recurrence_value_heads
                .is_multiple_of(self.recurrence_key_heads)
        {
            return Err(malformed());
        }
        if !self.moe.admit(self.layers)
            || !self.stream.admit(self.layers)
            || !self.suppressed.admit(self.vocabulary)
            || !self
                .kv_layout
                .admit(self.layers, self.kv_heads, self.head_dim)
            // a layout of attention kinds states every layer's attention and is read by dense engines alone: no
            // recurrence, routed block or stream beside it
            || (self.kv_layout.layout_present == 1
                && (self.recurrence_present == 1
                    || self.moe.moe_present == 1
                    || self.stream.stream_present == 1))
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// The complete immutable identity of an admitted model load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ModelSnapshotRepr {
    pub struct_size: usize,
    pub source_artifact_hash: ContentHashRepr,
    pub source_artifact_length: u64,
    pub profile: ProfileRefRepr,
    pub shape_hash: ContentHashRepr,
    pub shape: ModelShapeRepr,
    pub pinned_model_hash: ContentHashRepr,
    pub pinned_processors_hash: ContentHashRepr,
    pub pinned_configuration_hash: ContentHashRepr,
    pub snapshot_hash: ContentHashRepr,
}

impl ModelSnapshotRepr {
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::BeginModelLoad,
        };
        crate::plugin::version::admit_struct_size(
            "ModelSnapshotRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let source = self
            .source_artifact_hash
            .to_hash()
            .map_err(|_| malformed())?;
        let shape = self.shape_hash.to_hash().map_err(|_| malformed())?;
        let snapshot = self.snapshot_hash.to_hash().map_err(|_| malformed())?;
        if self.source_artifact_length == 0
            || self.profile.admit().is_err()
            || self.pinned_model_hash.to_hash().is_err()
            || self.pinned_processors_hash.to_hash().is_err()
            || self.pinned_configuration_hash.to_hash().is_err()
        {
            return Err(malformed());
        }
        // This checks the wire envelope only. The receiver still authenticates
        // the profile and reconstructs the member identities from metadata.
        if self.profile.name().map_err(|_| malformed())? == "nemochonk-nano" {
            let source_version = match source.domain().name() {
                "gguf-artifact" | "gguf-set" => tenta_core_types::SchemaId::SOURCE_DIGEST_VERSION,
                // the original safetensors release (ADR-0016 amendment of 2026-12-31)
                "nemochonk-release" => 1,
                _ => return Err(malformed()),
            };
            if self.profile.version != 1
                || source.domain().version() != source_version
                || shape.domain().name() != "model-shape"
                || shape.domain().version() != 2
                || snapshot.domain().name() != "model-snapshot"
                || snapshot.domain().version() != 2
            {
                return Err(malformed());
            }
            self.shape.admit_nemochonk(GroupFunction::BeginModelLoad)
        } else {
            self.shape.admit().map_err(|_| malformed())
        }
    }
}

/// The requested workspace policy. It describes a request and never grants placement authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct WorkspacePolicyRepr {
    pub struct_size: usize,
    pub pool_kind: u32,
    pub pool_reserved: u32,
    pub pool_value: u64,
    pub weights_on_card_kind: u32,
    pub weights_on_card_value: u64,
    pub kv_in_host: u64,
    pub seats: u32,
    pub seats_reserved: u32,
    pub selected_context: u64,
    pub prefill_chunk_tokens: u64,
}

impl WorkspacePolicyRepr {
    pub const POOL_WHOLE: u32 = 0;
    pub const POOL_POSITIONS: u32 = 1;
    pub const POOL_FIT_DEVICE: u32 = 2;
    pub const POOL_FIT_BUDGET: u32 = 3;
    /// **One byte budget for everything a sequence holds** (ABI 50, the memory plan of 2026-11-14): `pool_value` is `P`, the
    /// bytes of device memory the load leaves for KV blocks, recurrent states, verify records, rings and snapshot records,
    /// drawn from as requests need them and given back; `seats` is the largest seat id plus one and never memory. Written
    /// only to a backend that declares the `one-budget-pool` predicate.
    pub const POOL_ONE_BUDGET: u32 = 4;
    pub const WEIGHTS_FIT: u32 = 0;
    pub const WEIGHTS_WHOLE: u32 = 1;
    pub const WEIGHTS_AT_MOST: u32 = 2;

    pub fn admit(&self) -> PluginResult<()> {
        self.admit_for(GroupFunction::BeginModelLoad)
    }

    pub fn admit_for(&self, function: GroupFunction) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer { function };
        crate::plugin::version::admit_struct_size(
            "WorkspacePolicyRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.pool_reserved != 0
            || self.seats_reserved != 0
            || self.pool_kind > Self::POOL_ONE_BUDGET
            || self.weights_on_card_kind > Self::WEIGHTS_AT_MOST
            || (matches!(self.pool_kind, Self::POOL_WHOLE | Self::POOL_FIT_DEVICE)
                && self.pool_value != 0)
            || (matches!(
                self.pool_kind,
                Self::POOL_POSITIONS | Self::POOL_FIT_BUDGET | Self::POOL_ONE_BUDGET
            ) && self.pool_value == 0)
            || (matches!(
                self.weights_on_card_kind,
                Self::WEIGHTS_FIT | Self::WEIGHTS_WHOLE
            ) && self.weights_on_card_value != 0)
            || (self.weights_on_card_kind == Self::WEIGHTS_AT_MOST
                && self.weights_on_card_value == 0)
            || self.seats == 0
            || self.selected_context == 0
            || self.prefill_chunk_tokens == 0
            || u64::from(self.seats)
                .checked_mul(self.selected_context)
                .is_none()
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// The load and workspace handles returned together by Begin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ModelLoadWorkspacePairRepr {
    pub struct_size: usize,
    pub load: ModelLoadHandle,
    pub workspace: WorkspaceHandle,
}

impl ModelLoadWorkspacePairRepr {
    pub fn admit(&self) -> PluginResult<()> {
        if crate::plugin::version::admit_struct_size(
            "ModelLoadWorkspacePairRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .is_err()
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            });
        }
        if self.load.is_null() || self.workspace.is_null() {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            });
        }
        Ok(())
    }
}

/// The bounded capacity observed for one workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct WorkspaceCapacityRepr {
    pub struct_size: usize,
    pub served_window: u64,
    pub seats: u32,
    pub seats_reserved: u32,
    pub admission_padding: u64,
    pub pool_blocks: u64,
}

impl WorkspaceCapacityRepr {
    pub fn admit(&self) -> PluginResult<()> {
        if crate::plugin::version::admit_struct_size(
            "WorkspaceCapacityRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .is_err()
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetWorkspaceCapacity,
            });
        }
        if self.seats_reserved != 0 {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetWorkspaceCapacity,
            });
        }
        Ok(())
    }
}

/// **One seat's identity in a workspace (ADR-0034 Stage 2).**
///
/// A slot id is the core's and a seat is the backend's index into the same workspace; they are the
/// same number and the struct carries the core's spelling, because the conversion is the one place
/// a seat can be named wrongly and it belongs to whoever owns the workspace.
///
/// It carries a [`SecurityEnvelope`] that must be unchanged on return and no token: this is a
/// binding, never an authorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SeatContextRepr {
    pub struct_size: usize,
    pub security: SecurityEnvelope,
    pub device_incarnation: u64,
    pub model: ModelHandle,
    pub workspace: WorkspaceHandle,
    /// `RequestSlotId::get()`.
    pub slot: u32,
    /// **The requests queued for a seat of this model behind the one the word is for** (ABI 95), in `reserve_seat` and zero in
    /// every other word. A device may answer such a promise short, with nothing taken, where it would take the idle memory those
    /// requests need for their seats. The host then gives of what it caches, and asks once more with none waiting before it
    /// calls the request short. A promise granted with a count is one granted with none, and no text and no bit follows it.
    pub waiting: u32,
}

impl SeatContextRepr {
    /// The most requests a word may say wait; one that says more is refused. A host that queues more says this many.
    pub const MOST_WAITING: u32 = 1_024;

    pub fn admit(&self, function: GroupFunction) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer { function };
        crate::plugin::version::admit_struct_size(
            "SeatContextRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if (self.waiting != 0 && function != GroupFunction::ReserveSeat)
            || self.waiting > Self::MOST_WAITING
            || self.device_incarnation == 0
            || self.security.security_context == 0
            || self.security.tenant == 0
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// What a reservation answered. `granted == 0` means the shortfall fields are meaningful.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SeatReservationRepr {
    pub struct_size: usize,
    /// `1` promised, `0` refused with a shortfall.
    pub granted: u32,
    /// **The rows of the seat's prompt word the granted promise was made for** (ABI 77, ADR-0013 amendment of
    /// 2026-12-08): the host cuts the request's prompt into chunks of at most this many rows. Zero for no word of the
    /// seat's own (the composition's chunk, every pool of one word) and on every refusal.
    pub prompt_word: u32,
    pub blocks_wanted: u64,
    pub blocks_available: u64,
}

impl SeatReservationRepr {
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::ReserveSeat,
        };
        crate::plugin::version::admit_struct_size(
            "SeatReservationRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.granted > 1 || (self.granted == 0 && self.prompt_word != 0) {
            return Err(malformed());
        }
        Ok(())
    }
}

/// What a seat and its pool hold now. Descriptive; never an authorization.
///
/// `pool_blocks` uses `u64::MAX` for "this backend has no pool" rather than zero, because zero is a
/// real answer — an exhausted pool — and the host maps the two to `Some(0)` and `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SeatCapacityRepr {
    pub struct_size: usize,
    pub held_blocks: u64,
    /// `u64::MAX` means this backend has no pool.
    pub pool_blocks: u64,
    /// `0` means this backend does not say, and the configured chunk is used.
    pub minimum_prefill_chunk: u64,
    /// What one block of a parked prefix costs, in bytes: key and value of every layer.
    ///
    /// **Per block and not per position**, because a prefix is a whole number of the cache's own
    /// blocks and one position of a block is not a size this cache can hold: a figure per position
    /// is either a rounding or a zero, and a zero here made every prefix read an empty one.
    /// Zero, together with `prefix_block_positions`, means this backend holds no prefix store.
    pub prefix_bytes_per_block: u64,
    /// How many positions one block of a parked prefix holds. Zero exactly when
    /// `prefix_bytes_per_block` is zero.
    pub prefix_block_positions: u64,
    pub parked_prefix_capacity: u64,
    /// The widest parked prefix this store can hold, in bytes. One name for this field, here and
    /// in the caller: it is how a `read_parked_prefix` buffer is sized.
    pub widest_parked_prefix_bytes: u64,
}

impl SeatCapacityRepr {
    pub const NO_POOL: u64 = u64::MAX;

    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetSeatCapacity,
        };
        crate::plugin::version::admit_struct_size(
            "SeatCapacityRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        // A block with no size, or a size with no block, is not a prefix store and not the absence
        // of one: reading it either way would invent a figure.
        if (self.prefix_bytes_per_block == 0) != (self.prefix_block_positions == 0) {
            return Err(malformed());
        }
        Ok(())
    }

    /// **What a prefix of `positions` positions occupies, in bytes, or zero.**
    ///
    /// Zero for a backend with no store and for a count that is not a whole number of blocks — a
    /// prefix that shape cannot be parked, and a budget that priced it would be pricing nothing.
    /// The one place the multiplication lives, so the host and a backend cannot disagree about it.
    #[must_use]
    pub fn prefix_bytes(&self, positions: u64) -> u64 {
        if self.prefix_block_positions == 0
            || positions == 0
            || !positions.is_multiple_of(self.prefix_block_positions)
        {
            return 0;
        }
        (positions / self.prefix_block_positions).saturating_mul(self.prefix_bytes_per_block)
    }
}

/// **The placement and fit of the workspace's pool, for the operator's line.**
///
/// Every field is what the binary already prints; nothing here is derived on the host side, which
/// is the point: `card_free_present == 0` is the exact condition under which the line says the
/// card's own memory counter could not be read and the pool was fitted to KFD's figure alone.
///
/// It answers what a backend reports. It is descriptive and is never an authorization, a quota or a
/// permission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PlacementReportRepr {
    pub struct_size: usize,
    pub blocks: u64,
    pub free: u64,
    pub cache_bytes: u64,
    /// One of [`WorkspacePolicyRepr::POOL_WHOLE`], `POOL_POSITIONS`, `POOL_FIT_DEVICE`,
    /// `POOL_FIT_BUDGET`, `POOL_ONE_BUDGET`.
    pub asked_kind: u32,
    /// Must be zero.
    pub asked_reserved: u32,
    /// Positions, or the `FitBudget` bytes; zero for the other two kinds.
    pub asked_value: u64,
    /// `1` when the pool was fitted to a card reading.
    pub fitted_present: u32,
    /// `1` when the card's own counter was read.
    pub card_free_present: u32,
    pub kfd_available: u64,
    /// Zero when `card_free_present` is zero.
    pub card_free: u64,
    pub fitted_to_present: u32,
    /// Must be zero.
    pub reserved: u32,
    /// The bytes the fit was made to, before the headroom.
    pub fitted_to: u64,
    /// **The blocks of the model's host key/value store** (ABI 61, beside ABI 50's `kv-host-store` plan role): the pool's
    /// blocks past the card's, so the capacity's `pool_blocks` is `blocks` plus these; zero for a pool with no store.
    pub store_blocks: u64,
    /// **The store's blocks no block of the pool occupies now** (ABI 61): what a spill of a cached prefix or a seat, or an
    /// import's lead, can still take there; at most `store_blocks`, zero with no store. `blocks` and `free` stay the
    /// card's.
    pub store_free: u64,
    /// **The card blocks of the spill jobs the host's own words asked for room, planned and not yet committed, failed or
    /// voided** (ABI 62): the blocks a spill a word answered as planned (`spill_prefix`, `spill_seat`) still has on the
    /// card, which `free` gains as each job commits. **Never a seat's spill for its own next step**: that room is
    /// already claimed, and counted here it would be waited for as room on its way. Zero for a backend whose spills land
    /// inside the word, and with no store. At most `blocks`. The host counts a spill as room on its way exactly while
    /// this is nonzero.
    pub leaving: u64,
}

impl PlacementReportRepr {
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetSeatCapacity,
        };
        crate::plugin::version::admit_struct_size(
            "PlacementReportRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.asked_reserved != 0
            || self.reserved != 0
            || self.asked_kind > WorkspacePolicyRepr::POOL_ONE_BUDGET
            || self.fitted_present > 1
            || self.card_free_present > 1
            || self.fitted_to_present > 1
            || (self.card_free_present == 0 && self.card_free != 0)
            || (self.fitted_to_present == 0 && self.fitted_to != 0)
            || self.store_free > self.store_blocks
            || self.leaving > self.blocks
            || (matches!(
                self.asked_kind,
                WorkspacePolicyRepr::POOL_WHOLE | WorkspacePolicyRepr::POOL_FIT_DEVICE
            ) && self.asked_value != 0)
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// One parked prefix, by the handle the serving core owns.
///
/// The split the serving core's own contract states: this layer owns the **bytes** and the core
/// owns the **record** — which tokens a handle holds, whose they are and which is worth keeping.
/// `was_at` and `at` are ADR-0010's graft and are zero everywhere else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PrefixContextRepr {
    pub struct_size: usize,
    pub security: SecurityEnvelope,
    pub device_incarnation: u64,
    pub model: ModelHandle,
    pub workspace: WorkspaceHandle,
    /// `RequestSlotId::get()` of the seat the operation reads or writes: the seat a park captures,
    /// an unpark, restore or graft writes into. The store itself is the workspace's and not a
    /// seat's, so `drop_parked_prefix`, `read_parked_prefix` and `admit_parked_prefix` still name a
    /// seat — one the workspace holds — and the backend ignores which.
    pub slot: u32,
    /// Must be zero.
    pub reserved: u32,
    /// The core's record key; the backend owns bytes only.
    pub handle: u64,
    pub positions: u64,
    /// ADR-0010 graft: where the span was computed; else zero.
    pub was_at: u64,
    /// ADR-0010 graft: where it now sits; else zero.
    pub at: u64,
}

impl PrefixContextRepr {
    pub fn admit(&self, function: GroupFunction) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer { function };
        crate::plugin::version::admit_struct_size(
            "PrefixContextRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.reserved != 0
            || self.device_incarnation == 0
            || self.security.security_context == 0
            || self.security.tenant == 0
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **One word of group 28 `CacheSharing` (ABI 26, ADR-0052): a prefix handle, the seat it is
/// published from or attached to, and the request it is published or attached for.**
///
/// The first five fields are a group 15 word's: the workspace's envelope (which never names a
/// request), its device incarnation, model and workspace. `owner_tenant` and `owner_context` name
/// the **request** — the one that publishes, or the one that asks to attach — so the backend can
/// hold an attach to the scope the handle was published under, a second time after the host's own
/// tree has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PrefixShareRepr {
    pub struct_size: usize,
    pub security: SecurityEnvelope,
    pub device_incarnation: u64,
    pub model: ModelHandle,
    pub workspace: WorkspaceHandle,
    /// `RequestSlotId::get()` of the seat published from or attached to; `drop_prefix` names a seat
    /// the workspace holds, and the backend ignores which.
    pub slot: u32,
    /// Who may attach a published handle: [`Self::SCOPE_CONTEXT`], [`Self::SCOPE_TENANT`] or
    /// [`Self::SCOPE_ALL`]. Read at publication; an attach and a drop carry the request's own.
    pub scope: u32,
    /// The host's number for the handle. Never zero.
    pub handle: u64,
    /// The positions published or attached, a positive whole number of the backend's blocks; zero
    /// for `drop_prefix`, `get_prefix_holding` and `spill_prefix`.
    pub positions: u64,
    /// The tenant of the request publishing or attaching. Never zero.
    pub owner_tenant: u64,
    /// The security context of the request publishing or attaching. Never zero.
    pub owner_context: u64,
}

/// **What `get_prefix_holding` answers** (ABI 26 group 28, ADR-0052): how many blocks giving back
/// the named handle would return to the free list, and how many cutting the named seat to nothing
/// would — the blocks each is the **last holder** of. What a host's eviction counts before it
/// gives anything back, so a cached prefix whose blocks a seat still maps, or a seat whose blocks a
/// handle still holds, is never counted as room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PrefixHoldingRepr {
    pub struct_size: usize,
    /// The card's room a drop of the handle gives back: the blocks only it holds, and on a pool of rings what the live
    /// rings' take of the card shrinks by (ABI 81, `BlockTable::prefix_room_given`); zero for a handle the backend does
    /// not hold.
    pub handle_freeable: u64,
    /// Blocks only the seat's row holds.
    pub seat_freeable: u64,
}

impl PrefixHoldingRepr {
    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        handle_freeable: u64::MAX,
        seat_freeable: u64::MAX,
    };

    /// The answer's own admission: its size, and both counts written.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetPrefixHolding,
        };
        crate::plugin::version::admit_struct_size(
            "PrefixHoldingRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.handle_freeable == u64::MAX || self.seat_freeable == u64::MAX {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **What `get_snapshot_store` answers** (ABI 27 group 29, ADR-0053): the shape of a workspace's
/// recurrent snapshot store — what one page costs, how many the budget holds, how many live prefix
/// handles hold now, and the grid a seat is snapshotted on.
///
/// A prefix of a seat that folds a recurrence is only a hit together with the seat's state at
/// exactly the handle's positions, so the host's tree must know which publications the store can
/// take before it plans one: a store with no free page makes every such publication a miss, and a
/// position off the grid is never one. The host writes [`Self::UNWRITTEN`] before the call and
/// holds the answer to [`Self::admit`] on both sides, so an answer the backend never wrote, or one
/// whose counts contradict each other, is refused rather than read as an empty store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SnapshotStoreRepr {
    pub struct_size: usize,
    /// The bytes one snapshot page holds, summed over every card of the model: on a tensor group
    /// every rank holds the page of its own share.
    pub page_bytes: u64,
    /// The pages the budget holds; zero when the budget is off.
    pub pages: u64,
    /// The pages live prefix handles hold now; never more than `pages`.
    pub held: u64,
    /// A seat is snapshotted only at a positive multiple of this: the engine's prompt pass.
    pub grid_positions: u64,
    /// Where the pages live: [`Self::RESIDENCE_DEVICE`] or [`Self::RESIDENCE_HOST`].
    pub residence: u32,
    /// [`Self::FLAG_IN_PASS_SNAPSHOTS`] (ABI 34) and [`Self::FLAG_STANDING_CUT_EXACT`] (ABI 63), each or both or
    /// neither; any other bit is refused.
    pub flags: u32,
}

impl SnapshotStoreRepr {
    /// **A seat may be snapshotted at every multiple of [`Self::grid_positions`] inside the last
    /// prompt pass it ran** (ABI 34, ADR-0013 amendment of 2026-10-31): after `prefill_rows` ran
    /// rows `[start, end)` on a seat, `publish_prefix` is valid for each such multiple in
    /// `(start, end]` until the seat's next state-changing word. A store without the flag is
    /// snapshotted only where a pass ended, so its grid is the pass.
    ///
    /// **On a shape with a GDP recurrence a store declares both flags and keeps one snapshot inside a pass alone**: at
    /// `tenta_schedule::nemochonk::kept_snapshot` of the prompt's `prompt_end`, in whichever call of the prompt it lies. It is
    /// kept past later calls, until it is published, the seat takes another prompt or is given back. Every other multiple
    /// inside a pass is a miss.
    pub const FLAG_IN_PASS_SNAPSHOTS: u32 = 1;

    /// **For this load, a prompt cut at any multiple of [`Self::grid_positions`] answers the uncut prompt's bits,
    /// row for row** (ABI 63, ADR-0013 amendment of 2026-11-20). The backend's explicit promise, made per load
    /// (a load whose prompt mode or cache does not hold it answers without the bit) and only with a grid of whole
    /// sixteen-position blocks. Under it, and only under it, a host may end a prompt's last chunk on the grid
    /// instead of the chunk grid and publish the prompt's snapshot there: whether it does depends on load, so
    /// without the promise the cut would move bits by load. **Stating a grid finer than the prompt pass promises
    /// nothing by itself**: backends stated one before this bit existed.
    ///
    /// **What proves it, the same test in every backend that sets the bit**: a permanent test of this backend
    /// that a prompt cut at the chunk grid and the same prompt cut at its last grid point under its end, the tail
    /// its own pass, answer the same rows, alone and in a batch.
    ///
    /// **On a shape with a GDP recurrence it also says that a prompt may start at any position a seat holds** (such a
    /// recurrence folds its rows one by one; a delta recurrence's groups start on an origin): a warm seat goes on where its
    /// last answer ended, and the same test starts a prompt off the grid too.
    ///
    /// Legal beside [`Self::FLAG_IN_PASS_SNAPSHOTS`], where a host needs no cut to snapshot on the grid and reads
    /// nothing from it.
    pub const FLAG_STANDING_CUT_EXACT: u32 = 2;

    /// The positions of one block of a backend's cache: the unit a grid that promises exact cuts is whole in.
    pub const CUT_GRID_BLOCK_POSITIONS: u64 = 16;

    /// The pages live in the card's memory (reserved for a backend that keeps them there).
    pub const RESIDENCE_DEVICE: u32 = 0;
    /// The pages live in host memory the backend allocated.
    pub const RESIDENCE_HOST: u32 = 1;

    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        page_bytes: u64::MAX,
        pages: u64::MAX,
        held: u64::MAX,
        grid_positions: u64::MAX,
        residence: u32::MAX,
        flags: 0,
    };

    /// **The answer's own admission, on both sides of the boundary**: its size, every count
    /// written, a known residence, only known flag bits, the promise of exact cuts only with a grid of whole
    /// sixteen-position blocks, no more pages held than the budget holds,
    /// a page of some bytes wherever the budget holds one, and a grid of some positions.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetSnapshotStore,
        };
        crate::plugin::version::admit_struct_size(
            "SnapshotStoreRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let unwritten =
            [self.page_bytes, self.pages, self.held, self.grid_positions].contains(&u64::MAX);
        if unwritten
            || !matches!(
                self.residence,
                Self::RESIDENCE_DEVICE | Self::RESIDENCE_HOST
            )
            || self.flags & !(Self::FLAG_IN_PASS_SNAPSHOTS | Self::FLAG_STANDING_CUT_EXACT) != 0
            || (self.flags & Self::FLAG_STANDING_CUT_EXACT != 0
                && !self
                    .grid_positions
                    .is_multiple_of(Self::CUT_GRID_BLOCK_POSITIONS))
            || self.held > self.pages
            || (self.pages > 0 && self.page_bytes == 0)
            || self.grid_positions == 0
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **What `acquire_seat` answers** (ABI 41 group 38, ADR-0067): the seat taken, or the pool that
/// could not give one.
///
/// A status cannot say which pool is empty, and the host reports the refusal by name, so the
/// backend answers `OK` with this record whether it took a seat or not: a taken seat has
/// [`Self::EXHAUSTED_NONE`] and an id, a refused one has the pool's code and no id, and **nothing
/// was taken** in the second case. A plain `BUSY` status stays legal for a refusal with nothing to
/// say. The host writes [`Self::UNWRITTEN`] before the call and holds the answer to
/// [`Self::admit`] on both sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SeatAcquireRepr {
    pub struct_size: usize,
    /// The seat id taken, a slot of the workspace; [`Self::NO_SEAT`] when a pool refused.
    pub seat: u32,
    /// [`Self::EXHAUSTED_NONE`] or the code of the pool that could not give.
    pub exhausted: u32,
}

impl SeatAcquireRepr {
    /// No seat was taken.
    pub const NO_SEAT: u32 = u32::MAX;
    /// A seat was taken.
    pub const EXHAUSTED_NONE: u32 = 0;
    /// Every id of the workspace's range is taken.
    pub const EXHAUSTED_SEAT_IDS: u32 = 1;
    /// The key/value block pool cannot give the seat its block-table row.
    pub const EXHAUSTED_BLOCKS: u32 = 2;
    /// The recurrent-state page pool has no page.
    pub const EXHAUSTED_STATE_PAGES: u32 = 3;
    /// The drafter ring pool has no ring.
    pub const EXHAUSTED_DRAFTER_RING: u32 = 4;
    /// The per-sequence metadata (pending, ropes, cursors) cannot be taken.
    pub const EXHAUSTED_METADATA: u32 = 5;

    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        seat: u32::MAX,
        exhausted: u32::MAX,
    };

    /// The pool's name, for the refusal the host reports; `None` for a code nobody defined.
    #[must_use]
    pub const fn pool_name(code: u32) -> Option<&'static str> {
        match code {
            Self::EXHAUSTED_SEAT_IDS => Some("seat-ids"),
            Self::EXHAUSTED_BLOCKS => Some("kv-blocks"),
            Self::EXHAUSTED_STATE_PAGES => Some("state-pages"),
            Self::EXHAUSTED_DRAFTER_RING => Some("drafter-ring"),
            Self::EXHAUSTED_METADATA => Some("seat-metadata"),
            _ => None,
        }
    }

    /// **The answer's own admission, on both sides of the boundary**: its size, a known code, an id
    /// exactly when nothing is exhausted.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::AcquireSeat,
        };
        crate::plugin::version::admit_struct_size(
            "SeatAcquireRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let taken = self.exhausted == Self::EXHAUSTED_NONE;
        if (!taken && Self::pool_name(self.exhausted).is_none())
            || (taken && self.seat == Self::NO_SEAT)
            || (!taken && self.seat != Self::NO_SEAT)
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **What `get_seat_supply` answers** (ABI 41 group 38, ADR-0067): how many more seats the
/// workspace can take right now, the bound of its id range, and what a seat costs at acquire.
///
/// **Advisory**: the figures feed the host's promise and are never authority; `acquire_seat` is
/// the only word that takes a seat, and it may refuse after this said yes. The host writes
/// [`Self::UNWRITTEN`] before the call and holds the answer to [`Self::admit`] on both sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SeatSupplyRepr {
    pub struct_size: usize,
    /// The seats `acquire_seat` could take now; never more than `id_bound`.
    pub free_seats: u64,
    /// The seat ids run `0..id_bound` (the workspace policy's `seats`): the soft cap's backing,
    /// not a reservation. At least one, and a seat id is a `u32`.
    pub id_bound: u64,
    /// The bytes one seat costs at acquire, over every card of the model.
    pub seat_acquire_bytes: u64,
    /// Must be zero.
    pub reserved: u64,
}

impl SeatSupplyRepr {
    /// The most bytes a seat may be said to cost (1 PiB): a figure past it is a broken answer.
    pub const MAX_SEAT_ACQUIRE_BYTES: u64 = 1 << 50;

    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        free_seats: u64::MAX,
        id_bound: u64::MAX,
        seat_acquire_bytes: u64::MAX,
        reserved: u64::MAX,
    };

    /// **The answer's own admission, on both sides of the boundary**: its size, every figure
    /// written, an id range of at least one id that a `u32` addresses, no more free seats than ids,
    /// a cost that is not absurd and a zero reserved word.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetSeatSupply,
        };
        crate::plugin::version::admit_struct_size(
            "SeatSupplyRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.id_bound == 0
            || self.id_bound > u64::from(u32::MAX)
            || self.free_seats > self.id_bound
            || self.seat_acquire_bytes > Self::MAX_SEAT_ACQUIRE_BYTES
            || self.reserved != 0
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **Why the last refusal on a device happened** (ABI 42 group 39, ADR-0013 amendment of
/// 2026-11-04): a closed code and a bounded UTF-8 detail text.
///
/// The status of a refused word cannot say which rule refused (a self-test of the matrix units, a
/// format the engine does not serve, a layout probe, memory), and the host reports the refusal to
/// the operator and the client. The record is one per device: the **last** refusal overwrites it,
/// it lives in this fixed buffer so the refusal path allocates nothing, and [`Self::NONE`] says
/// nothing was refused since the device opened. The host writes [`Self::UNWRITTEN`] before the call
/// and holds the answer to [`Self::admit`] on both sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RefusalReasonRepr {
    pub struct_size: usize,
    /// One of the `Self::` codes below.
    pub code: u32,
    /// The bytes of [`Self::detail`] that are text, at most [`Self::DETAIL_BYTES`].
    pub detail_len: u32,
    /// UTF-8 text in the first `detail_len` bytes; every later byte is zero.
    pub detail: [u8; RefusalReasonRepr::DETAIL_BYTES],
}

impl RefusalReasonRepr {
    /// The most bytes of detail a record carries.
    pub const DETAIL_BYTES: usize = 256;
    /// Nothing was refused since the device opened; the detail is empty.
    pub const NONE: u32 = 0;
    /// The open-time known-answer self-test of a matrix-unit kernel failed on this device.
    pub const SELF_TEST: u32 = 1;
    /// A weight or cache format the engine does not serve.
    pub const UNSUPPORTED_FORMAT: u32 = 2;
    /// A width (columns, head, state) no kernel of the engine serves.
    pub const UNSUPPORTED_WIDTH: u32 = 3;
    /// A cache or activation encoding the engine does not serve.
    pub const UNSUPPORTED_ENCODING: u32 = 4;
    /// The matrix-unit layout probe answered a layout the kernels cannot be mapped to.
    pub const LAYOUT_PROBE: u32 = 5;
    /// The device does not have the memory the request needs.
    pub const MEMORY: u32 = 6;
    /// A head width the engine does not serve.
    pub const HEAD_WIDTH: u32 = 7;
    /// A refusal that fits no other code; the detail says what.
    pub const OTHER: u32 = 8;

    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        code: u32::MAX,
        detail_len: u32::MAX,
        detail: [0; Self::DETAIL_BYTES],
    };

    /// A record of `code` with `detail`, cut at a character boundary to fit the buffer.
    #[must_use]
    pub fn new(code: u32, detail: &str) -> Self {
        let mut end = detail.len().min(Self::DETAIL_BYTES);
        while !detail.is_char_boundary(end) {
            end -= 1;
        }
        let mut record = Self {
            struct_size: std::mem::size_of::<Self>(),
            code,
            detail_len: 0,
            detail: [0; Self::DETAIL_BYTES],
        };
        if let (Some(target), Some(source)) =
            (record.detail.get_mut(..end), detail.as_bytes().get(..end))
        {
            target.copy_from_slice(source);
        }
        record.detail_len = end as u32;
        record
    }

    /// The record of a device that refused nothing.
    #[must_use]
    pub fn none() -> Self {
        Self::new(Self::NONE, "")
    }

    /// The code's name, for the refusal the host reports; `None` for a code nobody defined.
    #[must_use]
    pub const fn code_name(code: u32) -> Option<&'static str> {
        match code {
            Self::NONE => Some("none"),
            Self::SELF_TEST => Some("self-test"),
            Self::UNSUPPORTED_FORMAT => Some("unsupported-format"),
            Self::UNSUPPORTED_WIDTH => Some("unsupported-width"),
            Self::UNSUPPORTED_ENCODING => Some("unsupported-encoding"),
            Self::LAYOUT_PROBE => Some("layout-probe"),
            Self::MEMORY => Some("memory"),
            Self::HEAD_WIDTH => Some("head-width"),
            Self::OTHER => Some("other"),
            _ => None,
        }
    }

    /// The detail text, or `None` when the record is not admissible.
    #[must_use]
    pub fn text(&self) -> Option<&str> {
        let length = usize::try_from(self.detail_len).ok()?;
        std::str::from_utf8(self.detail.get(..length)?).ok()
    }

    /// **The answer's own admission, on both sides of the boundary**: its size, a defined code, a
    /// length within the buffer, UTF-8 text, zero after the text, and no text beside
    /// [`Self::NONE`].
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetRefusalReason,
        };
        crate::plugin::version::admit_struct_size(
            "RefusalReasonRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if Self::code_name(self.code).is_none() || self.text().is_none() {
            return Err(malformed());
        }
        let length = self.detail_len as usize;
        let Some(tail) = self.detail.get(length..) else {
            return Err(malformed());
        };
        if tail.iter().any(|byte| *byte != 0) || (self.code == Self::NONE && length != 0) {
            return Err(malformed());
        }
        Ok(())
    }
}

impl PrefixShareRepr {
    /// A handle published under this scope is attached only for the same security context.
    pub const SCOPE_CONTEXT: u32 = 0;
    /// A handle published under this scope is attached only for the same tenant.
    pub const SCOPE_TENANT: u32 = 1;
    /// A handle published under this scope is attached for any request the deployment admits.
    pub const SCOPE_ALL: u32 = 2;

    /// **The rule every holder of a handle applies to an attach**: whether a handle published by
    /// `(tenant, context)` under `scope` may be attached for `(asking_tenant, asking_context)`.
    #[must_use]
    pub const fn scope_admits(scope: u32, published: (u64, u64), asking: (u64, u64)) -> bool {
        match scope {
            Self::SCOPE_CONTEXT => published.0 == asking.0 && published.1 == asking.1,
            Self::SCOPE_TENANT => published.0 == asking.0,
            Self::SCOPE_ALL => true,
            _ => false,
        }
    }

    /// **The one admission of a group 28 word, on both sides of the boundary**: the struct size, the
    /// envelope and incarnation a group 15 word needs, a known scope, a nonzero handle and owner,
    /// and positions that are positive for `publish_prefix` and `attach_prefix` (and for the
    /// share a group 30 `export_prefix` or `import_prefix` names) and zero for `drop_prefix`, `get_prefix_holding` and
    /// `spill_prefix` (ABI 59).
    pub fn admit(&self, function: GroupFunction) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer { function };
        crate::plugin::version::admit_struct_size(
            "PrefixShareRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let positions_ok = match function {
            GroupFunction::PublishPrefix
            | GroupFunction::AttachPrefix
            | GroupFunction::ExportPrefix
            | GroupFunction::ImportPrefix
            | GroupFunction::EnqueueExportPrefix
            | GroupFunction::EnqueueImportPrefix => self.positions > 0,
            GroupFunction::DropPrefix
            | GroupFunction::GetPrefixHolding
            | GroupFunction::SpillPrefix => self.positions == 0,
            _ => false,
        };
        if !positions_ok
            || self.device_incarnation == 0
            || self.security.security_context == 0
            || self.security.tenant == 0
            || self.scope > Self::SCOPE_ALL
            || self.handle == 0
            || self.owner_tenant == 0
            || self.owner_context == 0
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **The window a host moves a prefix transfer image in** (ABI 28 group 30, ADR-0054): 32 MiB.
///
/// Below the worker bridge's payload cap with room for the reply's own words, so one window of
/// either word crosses a worker in one frame; an image of any length up to
/// [`PrefixTransferRepr::MAX_IMAGE_BYTES`] crosses in pieces.
pub const PREFIX_TRANSFER_WINDOW_BYTES: usize = 32 << 20;

const _: () = assert!(
    PREFIX_TRANSFER_WINDOW_BYTES + 4096 < crate::plugin::bridge::MAX_FRAME_PAYLOAD,
    "a prefix transfer window must cross the worker bridge in one frame"
);

/// **What a group 30 word names** (ABI 28, ADR-0054): a group 28 share, where this call's window
/// starts in the transfer image, and the whole image's length.
///
/// The image is the backend's own bytes for one prefix handle — its key/value blocks and, for a
/// model that folds a recurrence, the snapshot kept with the handle — opaque to the host. **A pool
/// whose sliding layers are rings** (ADR-0013 amendment of 2026-12-05) holds each windowed lane's
/// blocks from its head, the tile of the handle's end less the window, as a recurrent image holds
/// the state page at its end; the full lanes hold every position. It moves
/// in windows ([`PREFIX_TRANSFER_WINDOW_BYTES`]) because one image can be far larger than a worker
/// frame: a 2,048-position hybrid prefix is about 280 MB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PrefixTransferRepr {
    pub struct_size: usize,
    /// The group 28 word this transfer is about: for export the published handle (its slot names
    /// any seat of the workspace), for import the empty seat the image is written into (its handle
    /// is the host's number for the entry, nonzero, informational).
    pub share: PrefixShareRepr,
    /// Where in the transfer image this call's window starts.
    pub offset: u64,
    /// The whole image's bytes: zero on the export query, the image's length on every later export
    /// call and on every import call.
    pub image_bytes: u64,
}

impl PrefixTransferRepr {
    /// The largest image either word names: 1 TiB, a bound no real prefix approaches and one that
    /// keeps every offset sum far from overflow.
    pub const MAX_IMAGE_BYTES: u64 = 1 << 40;

    /// **The one admission of a group 30 word, on both sides of the boundary**: the struct size,
    /// the nested share under group 28's rules (positive positions), a window start inside the
    /// image, an image no larger than [`Self::MAX_IMAGE_BYTES`], an export query that starts at
    /// zero, and an import that names its image's length.
    pub fn admit(&self, function: GroupFunction) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer { function };
        crate::plugin::version::admit_struct_size(
            "PrefixTransferRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        self.share.admit(function)?;
        let shaped = match function {
            GroupFunction::ExportPrefix => self.image_bytes != 0 || self.offset == 0,
            GroupFunction::ImportPrefix => self.image_bytes > 0,
            // an asynchronous export may be a window of the image (ABI 55), and an import too (ABI 60): the model's
            // limits say whether its imports take windows (`max_import_windows_per_seat`)
            GroupFunction::EnqueueExportPrefix | GroupFunction::EnqueueImportPrefix => {
                self.image_bytes > 0 && self.offset < self.image_bytes
            }
            _ => false,
        };
        if !shaped || self.offset > self.image_bytes || self.image_bytes > Self::MAX_IMAGE_BYTES {
            return Err(malformed());
        }
        Ok(())
    }

    /// **The word's admission with its window, on both sides of the boundary**: [`Self::admit`],
    /// then an export query's empty destination, an export read's window inside the image, and an
    /// import's non-empty window inside the image. `window` is the destination's or the source's
    /// length.
    pub fn admit_window(&self, function: GroupFunction, window: usize) -> PluginResult<()> {
        self.admit(function)?;
        let malformed = || PluginRefusal::MalformedBuffer { function };
        let window = u64::try_from(window).map_err(|_| malformed())?;
        let inside = self
            .offset
            .checked_add(window)
            .is_some_and(|end| end <= self.image_bytes);
        let fits = match function {
            GroupFunction::ExportPrefix if self.image_bytes == 0 => window == 0,
            GroupFunction::ExportPrefix => inside,
            GroupFunction::ImportPrefix => window > 0 && inside,
            _ => false,
        };
        if fits { Ok(()) } else { Err(malformed()) }
    }

    /// **Whether an `OK` answer to this admitted word and window is one the contract allows**: an
    /// export query's image length (or 0) no larger than [`Self::MAX_IMAGE_BYTES`]; an export
    /// read's `image_bytes` or 0; an import's 0 on every window but the completing one, whose
    /// answer is `share.positions` or 0. Any other answer breaks a bound, and the host fences.
    #[must_use]
    pub fn answer_in_bounds(&self, function: GroupFunction, window: usize, answer: u64) -> bool {
        let completes = u64::try_from(window)
            .ok()
            .and_then(|window| self.offset.checked_add(window))
            == Some(self.image_bytes);
        match function {
            GroupFunction::ExportPrefix if self.image_bytes == 0 => answer <= Self::MAX_IMAGE_BYTES,
            GroupFunction::ExportPrefix => answer == 0 || answer == self.image_bytes,
            GroupFunction::ImportPrefix if completes => {
                answer == 0 || answer == self.share.positions
            }
            GroupFunction::ImportPrefix => answer == 0,
            _ => false,
        }
    }
}

/// **What a group 43 transfer word names** (ABI 49, ADR-0013 amendment of 2026-11-14 on seat
/// images): one seat, the range of its positions the image is of, where this call's window starts
/// in the image, and the whole image's length.
///
/// The image is the backend's own bytes for the positions `[start, start + len)` of the seat: group
/// 30's layout (a header naming the engine, the range and every card's layout; the key/value blocks
/// with their scales; for a model that folds a recurrence, the state page at the range's end), then
/// a drafter section a backend may leave empty. **The windowed lanes' exception** (ADR-0013
/// amendment of 2026-12-05): where the seat's sliding layers are rings, each windowed lane holds its
/// blocks from its head to the range's end, not every position of the range, and the header names
/// the lanes and heads. Opaque to the host; it moves in windows of
/// [`PREFIX_TRANSFER_WINDOW_BYTES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SeatImageRepr {
    pub struct_size: usize,
    /// The seat: its model, workspace, envelope and slot. For export the seat read; for import the
    /// acquired seat written, standing at `start` when the completing window lands.
    pub seat: SeatContextRepr,
    /// The first position of the range.
    pub start: u64,
    /// The range's positions; at least one.
    pub len: u64,
    /// Where in the image this call's window starts.
    pub offset: u64,
    /// The whole image's bytes: zero on the export query, the image's length on every later export
    /// call and on every import call.
    pub image_bytes: u64,
    /// [`Self::FLAG_WITH_DRAFTER`] or zero; every other bit is refused.
    pub flags: u32,
    /// Must be zero.
    pub reserved: u32,
}

impl SeatImageRepr {
    /// The largest image either word names: group 30's bound.
    pub const MAX_IMAGE_BYTES: u64 = PrefixTransferRepr::MAX_IMAGE_BYTES;
    /// Export writes the drafter section where the backend has one; import ignores the bit.
    pub const FLAG_WITH_DRAFTER: u32 = 1;

    /// The position one past the range, when it can be named.
    #[must_use]
    pub const fn end(&self) -> Option<u64> {
        self.start.checked_add(self.len)
    }

    /// **The one admission of a group 43 transfer word, on both sides of the boundary**: the
    /// struct size, the seat under group 15's rules, a known flag word and a zero reserved word, a
    /// range of at least one position whose end can be named, a window start inside the image, an
    /// image no larger than [`Self::MAX_IMAGE_BYTES`], an export query that starts at zero, and an
    /// import that names its image's length.
    pub fn admit(&self, function: GroupFunction) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer { function };
        crate::plugin::version::admit_struct_size(
            "SeatImageRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        self.seat.admit(function)?;
        let shaped = match function {
            GroupFunction::ExportSeat => self.image_bytes != 0 || self.offset == 0,
            GroupFunction::ImportSeat => self.image_bytes > 0,
            // an asynchronous move may be a window of the image: an export since ABI 55, an import since ABI 60
            GroupFunction::EnqueueExportSeat | GroupFunction::EnqueueImportSeat => {
                self.image_bytes > 0 && self.offset < self.image_bytes
            }
            _ => false,
        };
        if !shaped
            || self.flags & !Self::FLAG_WITH_DRAFTER != 0
            || self.reserved != 0
            || self.len == 0
            || self.end().is_none()
            || self.offset > self.image_bytes
            || self.image_bytes > Self::MAX_IMAGE_BYTES
        {
            return Err(malformed());
        }
        Ok(())
    }

    /// **The word's admission with its window, on both sides of the boundary**: [`Self::admit`],
    /// then an export query's empty destination, an export read's window inside the image, and an
    /// import's non-empty window inside the image. `window` is the destination's or the source's
    /// length.
    pub fn admit_window(&self, function: GroupFunction, window: usize) -> PluginResult<()> {
        self.admit(function)?;
        let malformed = || PluginRefusal::MalformedBuffer { function };
        let window = u64::try_from(window).map_err(|_| malformed())?;
        let inside = self
            .offset
            .checked_add(window)
            .is_some_and(|end| end <= self.image_bytes);
        let fits = match function {
            GroupFunction::ExportSeat if self.image_bytes == 0 => window == 0,
            GroupFunction::ExportSeat => inside,
            GroupFunction::ImportSeat => window > 0 && inside,
            _ => false,
        };
        if fits { Ok(()) } else { Err(malformed()) }
    }

    /// Whether an import window of `window` bytes is the image's last.
    #[must_use]
    pub fn completes(&self, window: usize) -> bool {
        u64::try_from(window)
            .ok()
            .and_then(|window| self.offset.checked_add(window))
            == Some(self.image_bytes)
    }

    /// **Whether an `OK` answer to this admitted export and window is one the contract allows**:
    /// a query's image length (or 0) no larger than [`Self::MAX_IMAGE_BYTES`]; a read's
    /// `image_bytes` or 0. Any other answer breaks a bound, and the host fences.
    #[must_use]
    pub const fn export_answer_in_bounds(&self, answer: u64) -> bool {
        if self.image_bytes == 0 {
            answer <= Self::MAX_IMAGE_BYTES
        } else {
            answer == 0 || answer == self.image_bytes
        }
    }

    /// **Whether an `OK` answer to this admitted import and window is one the contract allows**:
    /// its own size and a zero reserved word; on every window but the completing one nothing
    /// (positions and exhausted both zero); on the completing one the seat standing at
    /// `start + len` with nothing exhausted, a miss (both zero), or a pool's code with no
    /// positions. A pool code beside positions, an unknown code, or positions anywhere else break
    /// a bound, and the host fences.
    #[must_use]
    pub fn import_answer_in_bounds(&self, window: usize, answer: &SeatImageAnswerRepr) -> bool {
        if answer.struct_size != std::mem::size_of::<SeatImageAnswerRepr>() || answer.reserved != 0
        {
            return false;
        }
        if !self.completes(window) {
            return answer.positions == 0 && answer.exhausted == SeatAcquireRepr::EXHAUSTED_NONE;
        }
        match answer.exhausted {
            SeatAcquireRepr::EXHAUSTED_NONE => {
                answer.positions == 0 || Some(answer.positions) == self.end()
            }
            code => answer.positions == 0 && SeatAcquireRepr::pool_name(code).is_some(),
        }
    }
}

/// **What an `import_seat` window answers** (ABI 49 group 43): where the seat stands after the
/// completing window, and the pool that could not give when it took nothing.
///
/// The host writes [`Self::UNWRITTEN`] before the call and holds the answer to
/// [`SeatImageRepr::import_answer_in_bounds`] on both sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SeatImageAnswerRepr {
    pub struct_size: usize,
    /// The completing window's `start + len`, the seat standing there; zero on every other window,
    /// on a miss and when a pool could not give.
    pub positions: u64,
    /// [`SeatAcquireRepr::EXHAUSTED_NONE`], or on the completing window the code of the pool that
    /// could not give (a [`SeatAcquireRepr`] `EXHAUSTED_*` code), nothing taken.
    pub exhausted: u32,
    /// Must be zero.
    pub reserved: u32,
}

impl SeatImageAnswerRepr {
    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        positions: u64::MAX,
        exhausted: u32::MAX,
        reserved: u32::MAX,
    };

    /// The answer of a window that completes nothing, or of a miss.
    #[must_use]
    pub const fn nothing() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            positions: 0,
            exhausted: SeatAcquireRepr::EXHAUSTED_NONE,
            reserved: 0,
        }
    }
}

/// **What `get_seat_image_limits` answers** (ABI 49 group 43): what a seat image of this model can
/// be, for the host's tiers.
///
/// The host writes [`Self::UNWRITTEN`] before the call and holds the answer to [`Self::admit`] on
/// both sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SeatImageLimitsRepr {
    pub struct_size: usize,
    /// The window the host moves an image in: [`PREFIX_TRANSFER_WINDOW_BYTES`].
    pub window_bytes: u64,
    /// The largest image a seat of this model gives; at most [`SeatImageRepr::MAX_IMAGE_BYTES`].
    pub max_image_bytes: u64,
    /// `1` when a seat moves by any block-aligned range (it can rewind), `0` when only whole.
    pub ranged: u32,
    /// `1` when export writes a drafter section under [`SeatImageRepr::FLAG_WITH_DRAFTER`].
    pub carries_drafter: u32,
    /// `1` when a window is ordered behind the seat's last writer without a device-wide wait; `0`
    /// when the host exports only while the device is quiet.
    pub seat_reads_unfenced: u32,
    /// `1` when an image parked in host memory frees device memory; `0` on a unified-memory device,
    /// where the host offers the image to disk only.
    pub host_tier_reachable: u32,
    /// Must be zero.
    pub reserved: u64,
}

impl SeatImageLimitsRepr {
    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        window_bytes: u64::MAX,
        max_image_bytes: u64::MAX,
        ranged: u32::MAX,
        carries_drafter: u32::MAX,
        seat_reads_unfenced: u32::MAX,
        host_tier_reachable: u32::MAX,
        reserved: u64::MAX,
    };

    /// **The answer's own admission, on both sides of the boundary**: its size, group 30's window,
    /// an image bound no larger than [`SeatImageRepr::MAX_IMAGE_BYTES`], every flag zero or one and
    /// a zero reserved word.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetSeatImageLimits,
        };
        crate::plugin::version::admit_struct_size(
            "SeatImageLimitsRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let flags = [
            self.ranged,
            self.carries_drafter,
            self.seat_reads_unfenced,
            self.host_tier_reachable,
        ];
        if self.window_bytes != PREFIX_TRANSFER_WINDOW_BYTES as u64
            || self.max_image_bytes > SeatImageRepr::MAX_IMAGE_BYTES
            || flags.iter().any(|flag| *flag > 1)
            || self.reserved != 0
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **One part of an asynchronous move (ABI 54, group 44)**: `length` bytes at `offset` of the registered region `region`.
/// A move's segments, concatenated in order, are its whole image.
///
/// ```text
/// offset  width  field
/// 0       8      region
/// 8       8      offset
/// 16      8      length
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct TransferSegmentRepr {
    pub region: u64,
    pub offset: u64,
    pub length: u64,
}

/// A transfer that has not finished (ABI 54).
pub const TRANSFER_PENDING: u32 = 0;
/// A transfer that finished and moved its whole image.
pub const TRANSFER_DONE: u32 = 1;
/// A transfer that failed, or was cancelled, and is rolled back at its collect.
pub const TRANSFER_FAILED: u32 = 2;

/// **Where an asynchronous move stands (ABI 54, group 44)**: its state, the failing status's code (zero unless failed)
/// and the bytes moved so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct TransferStateRepr {
    pub struct_size: usize,
    pub state: u32,
    pub code: u32,
    pub bytes_moved: u64,
    /// Must be zero.
    pub reserved: u64,
}

impl TransferStateRepr {
    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        state: u32::MAX,
        code: u32::MAX,
        bytes_moved: u64::MAX,
        reserved: u64::MAX,
    };

    /// A transfer in `state` with `bytes_moved` moved (`code` the failing status's, zero unless failed).
    #[must_use]
    pub const fn of(state: u32, code: u32, bytes_moved: u64) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            state,
            code,
            bytes_moved,
            reserved: 0,
        }
    }

    /// **The answer's own admission, on both sides of the boundary**: its size, a defined state, a zero code unless failed
    /// (and then a nonzero one), the bytes moved within the move's `window` (its segments' bytes: the whole image, or since
    /// ABI 55 an export's window of it), all of it when done, and a zero reserved word.
    pub fn admit(&self, window: u64) -> PluginResult<()> {
        let image_bytes = window;
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::PollTransfer,
        };
        crate::plugin::version::admit_struct_size(
            "TransferStateRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let code_holds = match self.state {
            TRANSFER_PENDING | TRANSFER_DONE => self.code == 0,
            TRANSFER_FAILED => self.code != 0,
            _ => false,
        };
        if !code_holds
            || self.bytes_moved > image_bytes
            || (self.state == TRANSFER_DONE && self.bytes_moved != image_bytes)
            || self.reserved != 0
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// An export's answer (ABI 54).
pub const TRANSFER_KIND_EXPORT: u32 = 0;
/// An import's answer.
pub const TRANSFER_KIND_IMPORT: u32 = 1;

/// **What a collected move did (ABI 54, group 44)**: its kind, whether it landed (`1`: an export's segments hold the image,
/// an import's seat stands at `positions`; `0`: failed or cancelled, rolled back), its image's bytes and, for an import, the
/// positions the seat stands at. **An import window short of the image's end** (ABI 60) lands with no positions: the seat
/// stands at the image's positions only at the collect of the chain's last window, and a window that did not land ends
/// the chain with the seat given back empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct TransferAnswerRepr {
    pub struct_size: usize,
    pub kind: u32,
    pub landed: u32,
    /// The whole image's bytes.
    pub image_bytes: u64,
    pub positions: u64,
    /// **The window the move covered** (ABI 55): where it starts in the image and its bytes (the whole image for an
    /// import and for an export of all of it).
    pub offset: u64,
    pub length: u64,
    /// Must be zero.
    pub reserved: u64,
}

impl TransferAnswerRepr {
    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        kind: u32::MAX,
        landed: u32::MAX,
        image_bytes: u64::MAX,
        positions: u64::MAX,
        offset: u64::MAX,
        length: u64::MAX,
        reserved: u64::MAX,
    };

    /// **The answer's own admission, on both sides of the boundary**: its size, the kind its ticket was enqueued as, a
    /// landed flag of zero or one, the ticket's whole image bytes and window (`offset`, `length`), no positions for an
    /// export or a move that did not land, and a zero reserved word.
    pub fn admit(&self, kind: u32, image_bytes: u64, offset: u64, length: u64) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::CollectTransfer,
        };
        crate::plugin::version::admit_struct_size(
            "TransferAnswerRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let positions_hold =
            self.positions == 0 || (kind == TRANSFER_KIND_IMPORT && self.landed == 1);
        if self.kind != kind
            || self.landed > 1
            || self.image_bytes != image_bytes
            || self.offset != offset
            || self.length != length
            || !positions_hold
            || self.reserved != 0
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **The most segments one move names**, whatever a backend answers (ABI 54).
pub const TRANSFER_MAX_SEGMENTS: u64 = 64;

/// **A region the backend lent the host (ABI 76, group 49)**: `lend_region`'s answer, the region's id (a group 44 id from
/// then on), the host address of its first byte and its bytes.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       8      region
/// 16      8      address
/// 24      8      bytes
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct LentRegionRepr {
    pub struct_size: usize,
    pub region: u64,
    pub address: u64,
    pub bytes: u64,
}

impl LentRegionRepr {
    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        region: u64::MAX,
        address: 0,
        bytes: 0,
    };

    /// **The answer's own admission, on both sides of the boundary**: its size, a nonzero address that is a multiple of
    /// `alignment` (group 44's, a power of two) and of a transfer page, and exactly the `asked` bytes.
    pub fn admit(&self, asked: u64, alignment: u64) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::LendRegion,
        };
        crate::plugin::version::admit_struct_size(
            "LentRegionRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let page = crate::plugin::ffi::TRANSFER_PAGE_BYTES as u64;
        if self.address == 0
            || alignment == 0
            || !self.address.is_multiple_of(alignment)
            || !self.address.is_multiple_of(page)
            || self.bytes != asked
            || self.address.checked_add(self.bytes).is_none()
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **The most bytes one `stage_side_rows` carries** (ABI 78, group 50): 64 MiB, the worker bridge's frame less its 4 KiB
/// of prefix. A routed-stream model's widest pass takes 128 rows of 16 `IQ4_NL` rows of 72 B, about 147 KB.
pub const STEP_SIDE_ROWS_MAX_BYTES: u64 = 64 << 20;

/// **The most rows one `stage_side_rows` names** (ABI 78): the rows of the widest step word a host issues, a prompt
/// chunk run's included.
pub const STEP_SIDE_ROWS_MAX_ROWS: u64 = 1 << 16;

/// **The most side rows a step row carries** (ABI 78): an n-gram table's heads, `tenta_ngram::MAX_HEADS`.
pub const STEP_SIDE_ROWS_MAX_HEADS: u32 = 64;

/// **The most bytes one side row takes** (ABI 78).
pub const STEP_SIDE_ROWS_MAX_ROW_BYTES: u32 = 1 << 16;

/// **The host's side rows of the next step word (ABI 78, group 50)**: for every row of that word, keyed by its slot,
/// token and position, `heads` rows of `row_bytes` bytes each, back to back in row order (a routed-stream model's
/// n-gram table rows, head after head). The device answers a step with the rows staged for its keys and refuses one
/// whose rows were not staged.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       16     rows: SliceRepr<BatchedStepRepr>
/// 24      16     bytes: SliceRepr<u8>
/// 40      4      heads
/// 44      4      row_bytes
/// ```
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct StepSideRowsRepr {
    pub struct_size: usize,
    pub rows: SliceRepr<BatchedStepRepr>,
    pub bytes: SliceRepr<u8>,
    pub heads: u32,
    pub row_bytes: u32,
}

impl StepSideRowsRepr {
    /// **The word's own admission, on both sides of the boundary, before any pointer is read**: its size, one to
    /// [`STEP_SIDE_ROWS_MAX_ROWS`] rows, one to [`STEP_SIDE_ROWS_MAX_HEADS`] heads of one to
    /// [`STEP_SIDE_ROWS_MAX_ROW_BYTES`] bytes, and exactly `rows · heads · row_bytes` bytes, at most
    /// [`STEP_SIDE_ROWS_MAX_BYTES`].
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::StageSideRows,
        };
        crate::plugin::version::admit_struct_size(
            "StepSideRowsRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        admit_side_shape(self.rows.len, self.heads, self.row_bytes, self.bytes.len)
            .ok_or_else(malformed)
    }
}

/// The shape rules of a stage, shared by the representation and the owned payload: the expected byte count, `None` for
/// a shape past a bound.
fn admit_side_shape(rows: usize, heads: u32, row_bytes: u32, bytes: usize) -> Option<()> {
    let expected = u64::try_from(rows)
        .ok()?
        .checked_mul(u64::from(heads))?
        .checked_mul(u64::from(row_bytes))?;
    (rows > 0
        && rows as u64 <= STEP_SIDE_ROWS_MAX_ROWS
        && (1..=STEP_SIDE_ROWS_MAX_HEADS).contains(&heads)
        && (1..=STEP_SIDE_ROWS_MAX_ROW_BYTES).contains(&row_bytes)
        && expected <= STEP_SIDE_ROWS_MAX_BYTES
        && expected == bytes as u64)
        .then_some(())
}

/// **One step row a side payload is keyed by** (ABI 78): the slot, the token fed and its position, as the step word
/// names the row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SideRowKey {
    pub slot: u32,
    pub token: u32,
    pub position: u64,
}

impl SideRowKey {
    /// The key as a step's row crosses (`BatchedStepRepr`).
    #[must_use]
    pub const fn step(&self) -> BatchedStepRepr {
        BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot: self.slot,
            token: self.token,
            position: self.position,
        }
    }
}

/// **A step's side rows, owned (ABI 78)**: the one payload type the host writes and every backend reads
/// ([`crate::plugin::ffi::read_step_side_rows`] on the device's side of the word, [`Self::repr`] on the host's). Each
/// key's `heads · row_bytes` bytes are [`Self::row`]; a key names a seat's position once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepSideRows {
    keys: Vec<SideRowKey>,
    heads: u32,
    row_bytes: u32,
    bytes: Vec<u8>,
}

impl StepSideRows {
    /// **The payload of `keys`**, each with `heads` rows of `row_bytes` bytes in `bytes`, key after key.
    ///
    /// # Errors
    ///
    /// A shape past [`StepSideRowsRepr::admit`]'s bounds, or a seat's position named twice (`MalformedBuffer` of
    /// `stage_side_rows`).
    pub fn new(
        keys: Vec<SideRowKey>,
        heads: u32,
        row_bytes: u32,
        bytes: Vec<u8>,
    ) -> PluginResult<Self> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::StageSideRows,
        };
        admit_side_shape(keys.len(), heads, row_bytes, bytes.len()).ok_or_else(malformed)?;
        let mut seen: Vec<(u32, u64)> = keys.iter().map(|key| (key.slot, key.position)).collect();
        seen.sort_unstable();
        if seen.array_windows::<2>().any(|[a, b]| a == b) {
            return Err(malformed());
        }
        Ok(Self {
            keys,
            heads,
            row_bytes,
            bytes,
        })
    }

    /// The rows' keys, in the payload's order.
    #[must_use]
    pub fn keys(&self) -> &[SideRowKey] {
        &self.keys
    }

    /// Side rows a step row carries.
    #[must_use]
    pub const fn heads(&self) -> u32 {
        self.heads
    }

    /// Bytes of one side row.
    #[must_use]
    pub const fn row_bytes(&self) -> u32 {
        self.row_bytes
    }

    /// Bytes one step row takes: `heads · row_bytes`.
    #[must_use]
    pub const fn step_bytes(&self) -> usize {
        self.heads as usize * self.row_bytes as usize
    }

    /// Every byte, key after key.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// **The bytes of the `index`-th key**, its heads in order.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<&[u8]> {
        let width = self.step_bytes();
        self.bytes.get(index * width..(index + 1) * width)
    }

    /// **The bytes staged for `key`**, `None` where no row of the payload is that key.
    #[must_use]
    pub fn row_of(&self, key: SideRowKey) -> Option<&[u8]> {
        let index = self.keys.iter().position(|staged| *staged == key)?;
        self.row(index)
    }

    /// **The bytes of `keys`, in that order** (a pass of the device's own cut of the step word), or the first key no
    /// row of the payload is.
    ///
    /// # Errors
    ///
    /// The first key that was not staged.
    pub fn rows_in_order(
        &self,
        keys: impl IntoIterator<Item = SideRowKey>,
    ) -> Result<Vec<u8>, SideRowKey> {
        let mut out = Vec::new();
        for key in keys {
            out.extend_from_slice(self.row_of(key).ok_or(key)?);
        }
        Ok(out)
    }

    /// The keys as the word's rows cross (`BatchedStepRepr`, each sized).
    #[must_use]
    pub fn steps(&self) -> Vec<BatchedStepRepr> {
        self.keys.iter().map(SideRowKey::step).collect()
    }

    /// **The word's representation over `steps`** ([`Self::steps`], which the caller keeps alive across the call) and
    /// this payload's bytes.
    #[must_use]
    pub fn repr(&self, steps: &[BatchedStepRepr]) -> StepSideRowsRepr {
        StepSideRowsRepr {
            struct_size: std::mem::size_of::<StepSideRowsRepr>(),
            rows: SliceRepr::of(steps),
            bytes: SliceRepr::of(&self.bytes),
            heads: self.heads,
            row_bytes: self.row_bytes,
        }
    }

    /// **The payload read from a word's rows and bytes** (each step admitted by its size), as both ends of the bridge
    /// and [`crate::plugin::ffi::read_step_side_rows`] read it.
    ///
    /// # Errors
    ///
    /// A step of another size, or what [`Self::new`] refuses.
    pub fn from_parts(
        steps: &[BatchedStepRepr],
        heads: u32,
        row_bytes: u32,
        bytes: Vec<u8>,
    ) -> PluginResult<Self> {
        let mut keys = Vec::with_capacity(steps.len());
        for step in steps {
            crate::plugin::version::admit_struct_size(
                "BatchedStepRepr",
                std::mem::size_of::<BatchedStepRepr>(),
                step.struct_size,
            )
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::StageSideRows,
            })?;
            keys.push(SideRowKey {
                slot: step.slot,
                token: step.token,
                position: step.position,
            });
        }
        Self::new(keys, heads, row_bytes, bytes)
    }
}

/// **What a model's asynchronous moves may be (ABI 54, group 44)**: the transfers in flight at once (at least two: one each
/// way), the alignment of a region's address and length (a power of two, at least 4 KiB), the segments a move names (at most
/// [`TRANSFER_MAX_SEGMENTS`]), the largest segment, the most bytes registered at once and (ABI 60) the windows of one import
/// a seat may have in flight.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       8      max_in_flight
/// 16      8      alignment
/// 24      8      max_segments
/// 32      8      max_segment_bytes
/// 40      8      max_registered_bytes
/// 48      8      max_import_windows_per_seat
/// 56      8      reserved
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct TransferAsyncLimitsRepr {
    pub struct_size: usize,
    pub max_in_flight: u64,
    pub alignment: u64,
    pub max_segments: u64,
    pub max_segment_bytes: u64,
    pub max_registered_bytes: u64,
    /// **The windows of one import a seat may have in flight at once** (ABI 60, ADR-0013 amendment of 2026-11-18 on
    /// windowed asynchronous imports): zero where this model's imports are whole only (an import names its whole image,
    /// as under ABI 54), one or more where an import may come in a chain of windows, at most `max_in_flight`.
    pub max_import_windows_per_seat: u64,
    /// Must be zero.
    pub reserved: u64,
}

impl TransferAsyncLimitsRepr {
    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        max_in_flight: u64::MAX,
        alignment: u64::MAX,
        max_segments: u64::MAX,
        max_segment_bytes: u64::MAX,
        max_registered_bytes: u64::MAX,
        max_import_windows_per_seat: u64::MAX,
        reserved: u64::MAX,
    };

    /// **The answer's own admission, on both sides of the boundary**: its size, at least two transfers in flight, a
    /// power-of-two alignment of at least 4 KiB, one to [`TRANSFER_MAX_SEGMENTS`] segments, a nonzero aligned segment
    /// bound, registered bytes of at least one segment, import windows a seat of zero (whole imports only) up to the
    /// transfers in flight, and a zero reserved word.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetTransferAsyncLimits,
        };
        crate::plugin::version::admit_struct_size(
            "TransferAsyncLimitsRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.max_in_flight < 2
            || !self.alignment.is_power_of_two()
            || self.alignment < 4096
            || self.max_segments == 0
            || self.max_segments > TRANSFER_MAX_SEGMENTS
            || self.max_segment_bytes == 0
            || !self.max_segment_bytes.is_multiple_of(self.alignment)
            || self.max_registered_bytes < self.max_segment_bytes
            || self.max_import_windows_per_seat > self.max_in_flight
            || self.reserved != 0
        {
            return Err(malformed());
        }
        Ok(())
    }

    /// **The window an import's `segments` carry from `offset` of an image of `image_bytes`, where this model takes it**
    /// (ABI 60): under `max_import_windows_per_seat` zero the whole image only (offset zero, the segments every byte); past
    /// it a window of a chain, its offset at the alignment below `image_bytes`, its segments under
    /// [`Self::admits_segments`]' rules carrying between one byte and the rest of the image, and its end at the alignment
    /// unless it is the image's end. Whether the window is the chain's next is the backend's, which holds the chain.
    #[must_use]
    pub fn admits_import_window(
        &self,
        segments: &[TransferSegmentRepr],
        offset: u64,
        image_bytes: u64,
    ) -> Option<u64> {
        if self.max_import_windows_per_seat == 0 {
            return (offset == 0 && self.admits_segments(segments, image_bytes))
                .then_some(image_bytes);
        }
        if offset >= image_bytes || !offset.is_multiple_of(self.alignment) {
            return None;
        }
        let window = self.admits_window(segments, image_bytes - offset)?;
        let end = offset.checked_add(window)?;
        (end == image_bytes || end.is_multiple_of(self.alignment)).then_some(window)
    }

    /// **Whether `segments` are a move this model takes**: one to `max_segments`, each nonzero, aligned and at most
    /// `max_segment_bytes`, summing to `image_bytes`, no region and offset named twice.
    #[must_use]
    pub fn admits_segments(&self, segments: &[TransferSegmentRepr], image_bytes: u64) -> bool {
        self.admits_window(segments, image_bytes) == Some(image_bytes)
    }

    /// **The window `segments` carry, where they are a move this model takes past at most `most` bytes** (ABI 55, an
    /// export's window): [`Self::admits_segments`]' rules, the bytes summing to between one and `most`.
    #[must_use]
    pub fn admits_window(&self, segments: &[TransferSegmentRepr], most: u64) -> Option<u64> {
        if segments.is_empty() || segments.len() as u64 > self.max_segments {
            return None;
        }
        let mut total = 0_u64;
        for (index, segment) in segments.iter().enumerate() {
            if segment.length == 0
                || segment.length > self.max_segment_bytes
                || !segment.offset.is_multiple_of(self.alignment)
                || segments.iter().take(index).any(|earlier| {
                    earlier.region == segment.region && earlier.offset == segment.offset
                })
            {
                return None;
            }
            total = total.checked_add(segment.length)?;
        }
        (total > 0 && total <= most).then_some(total)
    }
}

/// **One step of a batched decode.**
///
/// It mirrors the serving core's `BatchedStep` field for field, and it may not be widened: the
/// three fields are the whole of what the device needs and the whole of what the row is keyed on —
/// a row prepared for this triple is handed to a `decode` naming this triple and to no other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct BatchedStepRepr {
    pub struct_size: usize,
    /// `RequestSlotId::get()`.
    pub slot: u32,
    pub token: u32,
    pub position: u64,
}

impl BatchedStepRepr {
    pub fn admit(&self) -> PluginResult<()> {
        crate::plugin::version::admit_struct_size(
            "BatchedStepRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| PluginRefusal::MalformedBuffer {
            function: GroupFunction::DecodeBatched,
        })
    }
}

/// The `output` code of an [`EncodeInputRepr`] asking for the last position's final hidden
/// state, after the model's output normalization and before its vocabulary head (ADR-0043). The
/// destination is exactly the model's hidden width.
pub const ENCODE_OUTPUT_HIDDEN: u32 = 1;

/// The `output` code of an [`EncodeInputRepr`] asking for the last position's logits at the
/// token ids its `select` names, in that order (ADR-0043). The destination is exactly
/// `select.len()` wide.
pub const ENCODE_OUTPUT_SELECTED_LOGITS: u32 = 2;

/// The `output` code of an [`EncodeInputRepr`] asking for the **average over every position**
/// of the input of its final hidden state, after the model's output normalization (ABI 19, ADR-0043
/// amendment of 2026-10-06): a mean-pooling embedder's answer, and a mean-pooling reranker's input
/// to its score row. The destination is exactly the model's hidden width and `select` is empty. A
/// backend answers it only if it declares the `model-encode-mean` predicate; one that does not
/// refuses it before any work.
pub const ENCODE_OUTPUT_MEAN_HIDDEN: u32 = 3;

/// The `output` code of an [`EncodeInputRepr`] asking for the **first position's** final hidden state, after the
/// model's output normalization (ABI 68, ADR-0013 amendment of 2026-12-01): a sequence classifier's input, read
/// from the `<s>` it was trained to summarize the sequence into. The destination is exactly the model's hidden
/// width and `select` is empty. A backend answers it only if it declares the `model-encode-first` predicate; one
/// that does not refuses it before any work.
pub const ENCODE_OUTPUT_FIRST_HIDDEN: u32 = 4;

/// The most inputs one `encode` names (ADR-0043): a bound on a call, not on a deployment.
pub const ENCODE_MAX_INPUTS: usize = 1024;

/// The most token ids one selected-logits input names (ADR-0043). A reranker needs two.
pub const ENCODE_MAX_SELECTED: usize = 16;

/// **One input of a non-generating forward pass (ADR-0043, group 20).**
///
/// The whole input: its first token occupies position zero, on a seat that holds no positions
/// before or after the call. `output` says what is answered for it — [`ENCODE_OUTPUT_HIDDEN`],
/// [`ENCODE_OUTPUT_SELECTED_LOGITS`] or (ABI 19) [`ENCODE_OUTPUT_MEAN_HIDDEN`] — and `select` names
/// the token ids of the second, and is empty for the other two.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       16     tokens: SliceRepr<u32>
/// 24      4      output
/// 28      4      reserved (zero)
/// 32      16     select: SliceRepr<u32>
/// ```
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct EncodeInputRepr {
    pub struct_size: usize,
    pub tokens: SliceRepr<u32>,
    pub output: u32,
    pub reserved: u32,
    pub select: SliceRepr<u32>,
}

impl EncodeInputRepr {
    /// Admits the fields that can be read without following a pointer: the size, a known output
    /// code, the zero reserved word, a non-empty input and the selection's count for its code.
    ///
    /// A backend still owes its own checks against what only it knows — the width of the hidden
    /// state, the vocabulary every token and selected id must fall inside, and the context the
    /// input must fit — before any work.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::Encode,
        };
        crate::plugin::version::admit_struct_size(
            "EncodeInputRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.reserved != 0 || self.tokens.len == 0 || self.tokens.ptr.is_null() {
            return Err(malformed());
        }
        match self.output {
            ENCODE_OUTPUT_HIDDEN | ENCODE_OUTPUT_MEAN_HIDDEN | ENCODE_OUTPUT_FIRST_HIDDEN
                if self.select.len == 0 =>
            {
                Ok(())
            }
            ENCODE_OUTPUT_SELECTED_LOGITS
                if (1..=ENCODE_MAX_SELECTED).contains(&self.select.len)
                    && !self.select.ptr.is_null() =>
            {
                Ok(())
            }
            _ => Err(malformed()),
        }
    }
}

/// **Whether any of `inputs` asks for the first position** (ABI 68): a backend that does not declare
/// `model-encode-first` answers such a call `UNSUPPORTED` before any work, and this is the one test it makes.
#[must_use]
pub fn names_first_hidden(inputs: &[EncodeInputRepr]) -> bool {
    inputs
        .iter()
        .any(|input| input.output == ENCODE_OUTPUT_FIRST_HIDDEN)
}

/// **What one input of an `encode` asks for**, as the host spells it (ADR-0043).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeOutput<'a> {
    /// The last position's final hidden state: one destination of the model's hidden width.
    Hidden,
    /// The last position's logits at these token ids, in this order.
    SelectedLogits(&'a [u32]),
    /// The average over every position of the final hidden state (ABI 19): one destination of the
    /// model's hidden width.
    MeanHidden,
    /// The first position's final hidden state (ABI 68): one destination of the model's hidden width.
    FirstHidden,
}

/// **One input of an `encode`, borrowed**: the host's spelling of an [`EncodeInputRepr`].
///
/// Both hosting modes take this and not the representation, so the in-process arm builds the
/// pointers from storage it holds for the whole call and the bridge arm never sees a pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeInput<'a> {
    pub tokens: &'a [u32],
    pub output: EncodeOutput<'a>,
}

impl EncodeInput<'_> {
    /// The representation of this input, pointing into the storage it borrows.
    #[must_use]
    pub fn repr(&self) -> EncodeInputRepr {
        let (output, select) = match self.output {
            EncodeOutput::Hidden => (ENCODE_OUTPUT_HIDDEN, SliceRepr::empty()),
            EncodeOutput::MeanHidden => (ENCODE_OUTPUT_MEAN_HIDDEN, SliceRepr::empty()),
            EncodeOutput::FirstHidden => (ENCODE_OUTPUT_FIRST_HIDDEN, SliceRepr::empty()),
            EncodeOutput::SelectedLogits(ids) => {
                (ENCODE_OUTPUT_SELECTED_LOGITS, SliceRepr::of(ids))
            }
        };
        EncodeInputRepr {
            struct_size: std::mem::size_of::<EncodeInputRepr>(),
            tokens: SliceRepr::of(self.tokens),
            output,
            reserved: 0,
            select,
        }
    }

    /// The output code this input crosses with.
    #[must_use]
    pub const fn output_code(&self) -> u32 {
        match self.output {
            EncodeOutput::Hidden => ENCODE_OUTPUT_HIDDEN,
            EncodeOutput::MeanHidden => ENCODE_OUTPUT_MEAN_HIDDEN,
            EncodeOutput::FirstHidden => ENCODE_OUTPUT_FIRST_HIDDEN,
            EncodeOutput::SelectedLogits(_) => ENCODE_OUTPUT_SELECTED_LOGITS,
        }
    }

    /// The token ids a selected-logits input names; empty for a hidden-state one.
    #[must_use]
    pub const fn selected(&self) -> &[u32] {
        match self.output {
            EncodeOutput::Hidden | EncodeOutput::MeanHidden | EncodeOutput::FirstHidden => &[],
            EncodeOutput::SelectedLogits(ids) => ids,
        }
    }
}

/// **The load of a tensor graph (ADR-0045, group 21)**: what `begin_graph_load` takes in place of a
/// decoder's snapshot and workspace policy.
///
/// The artifact itself crosses as the `ArtifactRepr` beside it, exactly as a decoder's manifest
/// does. `signature_hash` binds the two port lists and `snapshot_hash` the load's identity; both
/// have canonical preimages, which both sides recompute — see [`crate::plugin::graph`].
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       72     source_artifact_hash
/// 80      8      source_artifact_length
/// 88      184    profile
/// 272     72     signature_hash
/// 344     72     snapshot_hash
/// 416     4      seats (1..=64)
/// 420     4      max_requests (1..=256)
/// 424     4      weights_on_card_kind (WorkspacePolicyRepr's WEIGHTS_* codes)
/// 428     4      reserved (zero)
/// 432     8      weights_on_card_value
/// 440     16     inputs: SliceRepr<GraphPortRepr> (1..=32)
/// 456     16     outputs: SliceRepr<GraphPortRepr> (1..=32)
/// ```
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct GraphLoadRepr {
    pub struct_size: usize,
    pub source_artifact_hash: ContentHashRepr,
    pub source_artifact_length: u64,
    pub profile: ProfileRefRepr,
    pub signature_hash: ContentHashRepr,
    pub snapshot_hash: ContentHashRepr,
    pub seats: u32,
    pub max_requests: u32,
    pub weights_on_card_kind: u32,
    pub reserved: u32,
    pub weights_on_card_value: u64,
    pub inputs: SliceRepr<GraphPortRepr>,
    pub outputs: SliceRepr<GraphPortRepr>,
}

/// **What `begin_graph_load` answers (ADR-0045)**: the load and workspace handles, as
/// [`ModelLoadWorkspacePairRepr`] holds them, and the bytes one seat's activation arena takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct GraphLoadAnswerRepr {
    pub struct_size: usize,
    pub load: ModelLoadHandle,
    pub workspace: WorkspaceHandle,
    pub arena_bytes_per_seat: u64,
    pub reserved: u64,
}

impl GraphLoadAnswerRepr {
    /// The zeroed answer a call is made with: a backend that wrote nothing is told apart from one
    /// that answered, because every answered field is non-zero.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        load: ModelLoadHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        arena_bytes_per_seat: 0,
        reserved: 0,
    };
}

/// **One input or output port of a tensor graph (ADR-0045)**: its role, its state partner, its
/// dtype (a registry `RowMajor` code), its rank, the `[min, max]` bound of every dimension, the
/// symbol each dimension shares, and which output dimensions depend on input values.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      role (1 data, 2 state-in, 3 state-out)
/// 12      4      pair (a state port's partner in the other list; zero for data)
/// 16      4      dtype
/// 20      4      rank (0..=8)
/// 24      64     min[8]
/// 88      64     max[8]
/// 152     32     symbol[8] (0 free)
/// 184     4      value_dependent (bit d: dimension d depends on input values; outputs only)
/// 188     4      reserved (zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct GraphPortRepr {
    pub struct_size: usize,
    pub role: u32,
    pub pair: u32,
    pub dtype: u32,
    pub rank: u32,
    pub min: [u64; 8],
    pub max: [u64; 8],
    pub symbol: [u32; 8],
    pub value_dependent: u32,
    pub reserved: u32,
}

/// **One request of a `run_graph` call (ADR-0045)**: one tensor per input port and one
/// caller-owned output per output port, both in port order.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct GraphRequestRepr {
    pub struct_size: usize,
    pub inputs: SliceRepr<GraphTensorRepr>,
    pub outputs: MutSliceRepr<GraphOutputRepr>,
}

/// **One input tensor (ADR-0045)**: row-major, little-endian bytes of exactly
/// `product(shape) × width`, borrowed for the call.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct GraphTensorRepr {
    pub struct_size: usize,
    pub port: u32,
    pub dtype: u32,
    pub rank: u32,
    pub reserved: u32,
    pub shape: [u64; 8],
    pub bytes: SliceRepr<u8>,
}

/// **One output tensor (ADR-0045)**: caller-owned capacity the backend writes into, and the
/// `rank`, `shape` and `written` it answers.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct GraphOutputRepr {
    pub struct_size: usize,
    pub port: u32,
    pub dtype: u32,
    pub rank: u32,
    pub reserved: u32,
    pub shape: [u64; 8],
    pub bytes: MutSliceRepr<u8>,
    pub written: u64,
}

/// The most tokens one run of a `verify_rows` names (ABI 20, group 22): one seat's proposals.
pub const SPECULATIVE_VERIFY_MAX_TOKENS: u64 = 32;

/// **The rows one verify call takes on a model whose `verify_call_rows` answers zero** (ABI 20's bound, the default
/// since ABI 84): a bound on a call, so a worker reply of that many vocabulary-wide rows is bounded by the shape alone.
/// It is also the most runs or commits one call names, since every run answers at least one row. A worker-hosted plugin
/// never takes more, whatever its plugin answers: the bridge's frame holds no wider reply.
pub const SPECULATIVE_VERIFY_DEFAULT_ROWS: u64 = 64;

/// **The most rows any model's verify call may take** (ABI 84, ADR-0013 amendment of 2026-12-15): the serving pass
/// ceiling. A `verify_call_rows` answer past it, or between zero and [`SPECULATIVE_VERIFY_DEFAULT_ROWS`], is refused.
pub const SPECULATIVE_VERIFY_MOST_ROWS: u64 = 128;

/// **The rows one verify call of a model takes, from its `verify_call_rows` answer** (ABI 84, group 22): zero is
/// [`SPECULATIVE_VERIFY_DEFAULT_ROWS`], an answer from it to [`SPECULATIVE_VERIFY_MOST_ROWS`] is itself, and anything
/// else is not an answer (`None`). The one reading of the word, on both sides of every hosting mode. The same bound holds
/// the runs or commits one call of every verify word names (`verify_rows`, `verify_greedy`, `verify_sampled`,
/// `verify_speculative`, `commit_verified`).
#[must_use]
pub const fn verify_call_rows_of(answer: u64) -> Option<u64> {
    match answer {
        0 => Some(SPECULATIVE_VERIFY_DEFAULT_ROWS),
        SPECULATIVE_VERIFY_DEFAULT_ROWS..=SPECULATIVE_VERIFY_MOST_ROWS => Some(answer),
        _ => None,
    }
}

/// **One seat's proposed tokens in a batched `verify_rows` (ABI 20, group 22).**
///
/// `tokens[i]` sits at position `first_position + i` of seat `slot`, which must hold exactly
/// `first_position` positions. The row answered for it is bit for bit the logits row a single
/// `step_rows` of `(slot, tokens[i], first_position + i)` answers after the earlier tokens were
/// stepped one at a time — whatever the other runs of the call are. A run of one token is an
/// ordinary decode step for its seat.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      slot
/// 12      4      reserved (zero)
/// 16      8      first_position
/// 24      16     tokens: SliceRepr<u32>
/// ```
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct VerifyRunRepr {
    pub struct_size: usize,
    /// `RequestSlotId::get()`.
    pub slot: u32,
    /// Must be zero.
    pub reserved: u32,
    pub first_position: u64,
    pub tokens: SliceRepr<u32>,
}

impl VerifyRunRepr {
    /// Admits what can be read without following a pointer: the size, the zero reserved word and
    /// one to [`SPECULATIVE_VERIFY_MAX_TOKENS`] tokens behind a non-null pointer, at positions that
    /// do not overflow. The seat's own state — its positions, a pending verify, its reservation and
    /// the vocabulary — is the backend's to check.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::VerifyRows,
        };
        crate::plugin::version::admit_struct_size(
            "VerifyRunRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.reserved != 0
            || self.tokens.len == 0
            || self.tokens.len as u64 > SPECULATIVE_VERIFY_MAX_TOKENS
            || self.tokens.ptr.is_null()
            || self
                .first_position
                .checked_add(self.tokens.len as u64)
                .is_none()
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **One seat's run of a `verify_rows`, borrowed**: the host's spelling of a [`VerifyRunRepr`].
///
/// Both hosting modes take this and not the representation, so the in-process arm builds the
/// pointers from storage it holds for the whole call and the bridge arm never sees a pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyRunInput<'a> {
    pub slot: u32,
    pub first_position: u64,
    pub tokens: &'a [u32],
}

impl VerifyRunInput<'_> {
    /// The representation of this run, pointing into the storage it borrows.
    #[must_use]
    pub fn repr(&self) -> VerifyRunRepr {
        VerifyRunRepr {
            struct_size: std::mem::size_of::<VerifyRunRepr>(),
            slot: self.slot,
            reserved: 0,
            first_position: self.first_position,
            tokens: SliceRepr::of(self.tokens),
        }
    }
}

/// **One seat's end of a pending verify in a batched `commit_verified` (ABI 20, group 22).**
///
/// Seat `slot` must be verify-pending with `n` verified tokens and `kept <= n`, `kept == 1` when
/// `n == 1` (a run of one token is an ordinary step, kept as it ran); after the call it
/// holds `first_position + kept` positions and is no longer pending.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      slot
/// 12      4      reserved (zero)
/// 16      8      kept
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CommitVerifiedRepr {
    pub struct_size: usize,
    /// `RequestSlotId::get()`.
    pub slot: u32,
    /// Must be zero.
    pub reserved: u32,
    pub kept: u64,
}

impl CommitVerifiedRepr {
    /// The commit of `kept` tokens on `slot`.
    #[must_use]
    pub const fn new(slot: u32, kept: u64) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            slot,
            reserved: 0,
            kept,
        }
    }

    /// Admits the size and the zero reserved word; the pending verify is the backend's to check.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::CommitVerified,
        };
        crate::plugin::version::admit_struct_size(
            "CommitVerifiedRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.reserved != 0 {
            return Err(malformed());
        }
        Ok(())
    }
}

/// The most chunks one `prefill_rows` names (ABI 30, group 31): one a seat, and the most rows it
/// answers, so a worker reply of that many vocabulary-wide rows is bounded by the shape alone, as
/// `verify_rows`'s is ([`SPECULATIVE_VERIFY_DEFAULT_ROWS`]).
pub const BATCHED_PREFILL_MAX_CHUNKS: u64 = 64;

/// The most tokens one chunk of a `prefill_rows` carries (ABI 30): the widest prompt pass a model's
/// plan may name, so a chunk is never more than the ordinary prefill of one chunk would carry.
pub const BATCHED_PREFILL_MAX_CHUNK_TOKENS: u64 = 8_192;

/// The most tokens one `prefill_rows` carries across its chunks (ABI 30): a bound on the call's
/// token bytes on both sides of the worker bridge, far below its frame.
pub const BATCHED_PREFILL_MAX_TOKENS: u64 = 1 << 17;

const _: () = assert!(
    (BATCHED_PREFILL_MAX_TOKENS as usize) * 4 + 4096 < crate::plugin::bridge::MAX_FRAME_PAYLOAD
);

/// **One seat's prompt chunk in a batched `prefill_rows` (ABI 30, group 31, ADR-0058).**
///
/// `tokens[i]` sits at position `first_position + i` of seat `slot`, which must hold exactly
/// `first_position` positions, not be verify-pending, and have `first_position + len` inside its
/// reservation. Every chunk of a call names its own seat. After the call the seat holds
/// `first_position + len` positions, and its cache and recurrent state are bit for bit what the
/// ordinary prefill of this chunk — an `execute` with the seat step payload of the same tokens at
/// the same first position — leaves, whatever the call's other chunks are. `decides` is a flags
/// word (ABI 65): bit 0 ([`PREFILL_CHUNK_DECIDES`]) is set for a chunk that ends its prompt, and
/// the call then writes the logits row of its last position, bit for bit that prefill's row, into
/// the chunk's destination; it is clear for every other chunk, which answers no row. **A deciding
/// chunk of one token is a decode step of its seat where it is marked one** (bit 1,
/// [`PREFILL_CHUNK_DECODE_ROW`]: a mixed round's decode row), **and otherwise its prompt's last
/// token** (ADR-0013 amendment of 2026-11-21): a backend whose prompt and decode rows run different
/// algorithms (the recurrent delta rule's prompt and decode forms) reads a row's class from the
/// mark, never from its width. The mark is admitted only on a deciding chunk of one token (whose
/// `prompt_end` is then its end); any other bit is refused on both sides.
///
/// **Bits 16 to 31 are the call's cut budget in milliseconds** (ABI 80,
/// [`PREFILL_CHUNK_CUT_SHIFT`], ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its
/// layers): zero runs the pass whole, as before. Any other figure *permits* the backend to stop the
/// call's pass after about that long, at a layer's end or behind an operator inside it (note of
/// 2026-12-24 there), with nothing committed: it answers the ordinary `BUSY` recorded `OTHER` with
/// the whole sentence [`PROMPT_PASS_CUT`], every seat standing where it stood, and the next
/// `prefill_rows` naming exactly the same chunks goes on with the pass from there. Every row of a pass so cut, and every seat's cache, is bit for bit the
/// uncut pass's: the cut only lets other words (another seat's decode step) run between two of its
/// layers. A backend may ignore the budget and run the pass whole. Every chunk of a call carries the
/// same budget, never on a chunk marked a decode row. **A call of
/// several prompt chunks may be cut too** (ABI 82, ADR-0013 amendment of 2026-12-11 on a packed
/// call's cut): its one pass of every chunk stops at a layer's end with nothing committed for any
/// of its seats, and only the same chunks in the same order go on with it; any other word naming
/// one of its seats gives the cut up. **A `prefill_chunk_run` may be cut as well** (ABI 93, ADR-0013
/// amendment of 2026-12-25 on a run held between its layers): its answer counts no chunk, its seat
/// stands where the run began, the same chunks go on with it, and any word that does not name its
/// seat runs between two of its segments and moves no bit of it.
///
/// **`prompt_end` is where the chunk's prompt ends** (ABI 48): the absolute position one past the
/// prompt's last token, so `first_position + len` for the deciding chunk and at least that for
/// every other. It moves no bit of any row or of the seat's cache and recurrent state; it lets a
/// backend leave out work whose result the prompt's end cannot observe — a drafter's context of
/// positions its window will no longer hold there. A host that then does not carry the prompt to
/// `prompt_end` (a cancelled request, a seat cut back) costs only the drafter's acceptance, never
/// an answer.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      slot
/// 12      4      decides (flags: bit 0 deciding, bit 1 decode row; bits 16..32 cut budget, ms)
/// 16      8      first_position
/// 24      16     tokens: SliceRepr<u32>
/// 40      8      prompt_end
/// ```
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PrefillChunkRepr {
    pub struct_size: usize,
    /// `RequestSlotId::get()`.
    pub slot: u32,
    /// The chunk's flags (ABI 65): [`PREFILL_CHUNK_DECIDES`] for the chunk that ends its prompt and
    /// answers a row, beside it [`PREFILL_CHUNK_DECODE_ROW`] for a one-token decode row.
    pub decides: u32,
    pub first_position: u64,
    pub tokens: SliceRepr<u32>,
    /// The absolute position one past the prompt's last token (ABI 48).
    pub prompt_end: u64,
}

/// **Bit 0 of [`PrefillChunkRepr::decides`]**: the chunk ends its prompt and answers its last
/// position's row.
pub const PREFILL_CHUNK_DECIDES: u32 = 1;

/// **Bit 1 of [`PrefillChunkRepr::decides`]** (ABI 65): the chunk is a decode step of its seat, not
/// a prompt's last token. Admitted only beside [`PREFILL_CHUNK_DECIDES`] on a chunk of one token.
pub const PREFILL_CHUNK_DECODE_ROW: u32 = 1 << 1;

/// **Where [`PrefillChunkRepr::decides`] carries the call's cut budget** (ABI 80): bits 16 to 31,
/// milliseconds, zero for a pass run whole ([`PrefillChunkRepr::cut_ms`]).
pub const PREFILL_CHUNK_CUT_SHIFT: u32 = 16;

/// **The record of a prompt pass a backend cut** (ABI 80): the whole sentence an ordinary `BUSY`
/// of a `prefill_rows` carrying a cut budget is recorded with (`OTHER`), where the pass ran part of
/// its layers and committed nothing; the same call goes on with it.
pub const PROMPT_PASS_CUT: &str = "a step is in flight: a-prompt-pass-cut";

/// Every bit [`PrefillChunkRepr::decides`] may carry.
const PREFILL_CHUNK_FLAGS: u32 =
    PREFILL_CHUNK_DECIDES | PREFILL_CHUNK_DECODE_ROW | (0xFFFF << PREFILL_CHUNK_CUT_SHIFT);

/// **The flags word of a chunk** (ABI 65, ABI 80): its deciding and decode-row bits and the call's
/// cut budget in milliseconds (zero for none).
#[must_use]
pub const fn prefill_chunk_flags(decides: bool, decode_row: bool, cut_ms: u16) -> u32 {
    (decides as u32 * PREFILL_CHUNK_DECIDES)
        | (decode_row as u32 * PREFILL_CHUNK_DECODE_ROW)
        | ((cut_ms as u32) << PREFILL_CHUNK_CUT_SHIFT)
}

/// **The decode-row mark against its chunk** (ABI 65): unmarked, or marked on a deciding chunk of
/// one token. `None` otherwise. (A deciding chunk's `prompt_end` is its end, [`admit_prompt_end`].)
#[must_use]
pub const fn admit_decode_row(decides: bool, decode_row: bool, tokens: u64) -> Option<()> {
    if decode_row && !(decides && tokens == 1) {
        return None;
    }
    Some(())
}

impl PrefillChunkRepr {
    /// Whether the chunk ends its prompt and answers a row (bit 0 of the flags).
    #[must_use]
    pub const fn deciding(&self) -> bool {
        self.decides & PREFILL_CHUNK_DECIDES != 0
    }

    /// Whether the chunk is marked a decode step of its seat (bit 1 of the flags, ABI 65).
    #[must_use]
    pub const fn decode_row(&self) -> bool {
        self.decides & PREFILL_CHUNK_DECODE_ROW != 0
    }

    /// The call's cut budget in milliseconds (bits 16 to 31 of the flags, ABI 80), zero for a pass
    /// run whole.
    #[must_use]
    pub const fn cut_ms(&self) -> u16 {
        (self.decides >> PREFILL_CHUNK_CUT_SHIFT) as u16
    }

    /// Admits what can be read without following a pointer: the size, flags of no bit past
    /// [`PREFILL_CHUNK_DECIDES`] and [`PREFILL_CHUNK_DECODE_ROW`] with the mark only on a deciding
    /// chunk of one token ([`admit_decode_row`]), one to [`BATCHED_PREFILL_MAX_CHUNK_TOKENS`]
    /// tokens behind a non-null pointer, at positions that do not overflow, and a `prompt_end` at
    /// or past the chunk's end, equal to it for a deciding chunk (ABI 48). The seat's own state —
    /// its positions, a pending verify, its reservation and the vocabulary — is the backend's to
    /// check.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::PrefillRows,
        };
        crate::plugin::version::admit_struct_size(
            "PrefillChunkRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.decides & !PREFILL_CHUNK_FLAGS != 0
            || self.tokens.len == 0
            || self.tokens.len as u64 > BATCHED_PREFILL_MAX_CHUNK_TOKENS
            || self.tokens.ptr.is_null()
        {
            return Err(malformed());
        }
        admit_decode_row(self.deciding(), self.decode_row(), self.tokens.len as u64)
            .ok_or_else(malformed)?;
        if self.decode_row() && self.cut_ms() != 0 {
            return Err(malformed());
        }
        admit_prompt_end(
            self.first_position,
            self.tokens.len as u64,
            self.deciding(),
            self.prompt_end,
        )
        .ok_or_else(malformed)
    }
}

/// **A chunk's `prompt_end` against its own positions** (ABI 48): the chunk's end does not
/// overflow, `prompt_end` is at or past it, and equal to it when the chunk decides. `None` when
/// any of these fails.
#[must_use]
pub const fn admit_prompt_end(
    first_position: u64,
    tokens: u64,
    decides: bool,
    prompt_end: u64,
) -> Option<()> {
    let Some(end) = first_position.checked_add(tokens) else {
        return None;
    };
    if prompt_end < end || (decides && prompt_end != end) {
        return None;
    }
    Some(())
}

/// **One seat's chunk of a `prefill_rows`, borrowed**: the host's spelling of a
/// [`PrefillChunkRepr`], as [`VerifyRunInput`] is a verify run's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillChunkInput<'a> {
    pub slot: u32,
    pub decides: bool,
    /// The chunk is a decode step of its seat (ABI 65, [`PREFILL_CHUNK_DECODE_ROW`]): only beside
    /// `decides` on a chunk of one token.
    pub decode_row: bool,
    pub first_position: u64,
    pub tokens: &'a [u32],
    /// The absolute position one past the prompt's last token (ABI 48).
    pub prompt_end: u64,
}

impl PrefillChunkInput<'_> {
    /// The representation of this chunk, pointing into the storage it borrows.
    #[must_use]
    pub fn repr(&self) -> PrefillChunkRepr {
        PrefillChunkRepr {
            struct_size: std::mem::size_of::<PrefillChunkRepr>(),
            slot: self.slot,
            decides: prefill_chunk_flags(self.decides, self.decode_row, 0),
            first_position: self.first_position,
            tokens: SliceRepr::of(self.tokens),
            prompt_end: self.prompt_end,
        }
    }
}

/// **What both sides of the boundary hold a `prefill_rows` call to before it crosses** (ABI 30):
/// one to [`BATCHED_PREFILL_MAX_CHUNKS`] chunks, each admitted ([`PrefillChunkRepr::admit`]),
/// no seat named twice, at most [`BATCHED_PREFILL_MAX_TOKENS`] tokens in all, and exactly one
/// destination per deciding chunk, each `vocabulary` wide. Answers the number of rows the call
/// owes. Every refusal is `MalformedBuffer` naming the function, before any work.
pub fn admit_prefill_rows(
    chunks: &[PrefillChunkRepr],
    rows: &[usize],
    vocabulary: Option<usize>,
) -> PluginResult<u64> {
    let malformed = || PluginRefusal::MalformedBuffer {
        function: GroupFunction::PrefillRows,
    };
    let deciding = admit_prefill_chunk_reprs(chunks, GroupFunction::PrefillRows)?;
    if rows.len() as u64 != deciding {
        return Err(malformed());
    }
    if let Some(width) = vocabulary
        && rows.iter().any(|row| *row != width)
    {
        return Err(malformed());
    }
    Ok(deciding)
}

/// **What both sides of the boundary hold a `prefill_chunk_run` call to before it crosses** (ABI 72, group 48): one to
/// [`BATCHED_PREFILL_MAX_CHUNKS`] chunks, each admitted ([`PrefillChunkRepr::admit`]), all of **one slot**, each
/// beginning where the one before it ends, all of one `prompt_end` and one cut budget (ABI 93), none but the last deciding,
/// none marked a decode row,
/// at most [`BATCHED_PREFILL_MAX_TOKENS`] tokens in all, and one destination, `vocabulary` wide when given, exactly when
/// the last chunk decides. Answers the number of rows the run owes (zero or one). Every refusal is `MalformedBuffer`
/// naming the word, before any work.
pub fn admit_prefill_chunk_run(
    chunks: &[PrefillChunkRepr],
    rows: &[usize],
    vocabulary: Option<usize>,
) -> PluginResult<u64> {
    let malformed = || PluginRefusal::MalformedBuffer {
        function: GroupFunction::PrefillChunkRun,
    };
    let (Some(first), Some(last)) = (chunks.first(), chunks.last()) else {
        return Err(malformed());
    };
    if chunks.len() as u64 > BATCHED_PREFILL_MAX_CHUNKS {
        return Err(malformed());
    }
    let mut total = 0_u64;
    let mut next = first.first_position;
    for (index, chunk) in chunks.iter().enumerate() {
        chunk.admit().map_err(|_| malformed())?;
        let is_last = index + 1 == chunks.len();
        if chunk.slot != first.slot
            || chunk.first_position != next
            || chunk.prompt_end != first.prompt_end
            || chunk.decode_row()
            || chunk.cut_ms() != first.cut_ms()
            || (chunk.deciding() && !is_last)
        {
            return Err(malformed());
        }
        let len = chunk.tokens.len as u64;
        next = next.checked_add(len).ok_or_else(malformed)?;
        total = total.checked_add(len).ok_or_else(malformed)?;
    }
    if total > BATCHED_PREFILL_MAX_TOKENS {
        return Err(malformed());
    }
    let deciding = u64::from(last.deciding());
    if rows.len() as u64 != deciding {
        return Err(malformed());
    }
    if let Some(width) = vocabulary
        && rows.iter().any(|row| *row != width)
    {
        return Err(malformed());
    }
    if rows.contains(&0) {
        return Err(malformed());
    }
    Ok(deciding)
}

/// **A run's answer against the run** (ABI 72, group 48): on `OK` every chunk was written (`completed == chunks`); on
/// any refusal fewer than the run (`completed < chunks`), so a run stopped short never counts its deciding chunk, which
/// answers its row only on `OK`. `None` where the answer breaks that bound (the in-process adapter fences and the count is
/// read as zero).
#[must_use]
pub const fn admit_chunk_run_answer(chunks: u64, completed: u64, ok: bool) -> Option<()> {
    let holds = if ok {
        completed == chunks
    } else {
        completed < chunks
    };
    if holds { Some(()) } else { None }
}

/// [`admit_prefill_rows`]'s rules for the chunks alone, refused as `function`'s; answers how many
/// decide.
fn admit_prefill_chunk_reprs(
    chunks: &[PrefillChunkRepr],
    function: GroupFunction,
) -> PluginResult<u64> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if chunks.is_empty() || chunks.len() as u64 > BATCHED_PREFILL_MAX_CHUNKS {
        return Err(malformed());
    }
    let mut total = 0_u64;
    let mut deciding = 0_u64;
    for (index, chunk) in chunks.iter().enumerate() {
        chunk.admit().map_err(|_| malformed())?;
        if chunks
            .get(..index)
            .is_some_and(|earlier| earlier.iter().any(|other| other.slot == chunk.slot))
        {
            return Err(malformed());
        }
        // (ABI 80) one cut budget a call, on its prompt chunks: a decode row carries none
        if !chunk.decode_row()
            && chunks
                .iter()
                .find(|other| !other.decode_row())
                .is_some_and(|other| other.cut_ms() != chunk.cut_ms())
        {
            return Err(malformed());
        }
        total = total
            .checked_add(chunk.tokens.len as u64)
            .ok_or_else(malformed)?;
        deciding += u64::from(chunk.deciding());
    }
    if total > BATCHED_PREFILL_MAX_TOKENS {
        return Err(malformed());
    }
    Ok(deciding)
}

/// The flags and destinations of a greedy call against its entries: every flag `0` or `1`, one
/// row an entry flagged `0` (each `vocabulary` wide when given, and of one width), one record an
/// entry flagged `1`.
fn admit_greedy_flags(
    flags: impl Iterator<Item = u8>,
    rows: &[usize],
    answers: usize,
    vocabulary: Option<usize>,
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    let mut flagged = 0_usize;
    let mut unflagged = 0_usize;
    for flag in flags {
        match flag {
            0 => unflagged += 1,
            1 => flagged += 1,
            _ => return Err(malformed()),
        }
    }
    let width = vocabulary.or_else(|| rows.first().copied());
    if flagged != answers
        || unflagged != rows.len()
        || rows.iter().any(|row| *row == 0 || Some(*row) != width)
    {
        return Err(malformed());
    }
    Ok(())
}

/// **What a plugin holds a `step_greedy` call's flags and destinations to (ABI 32, group 33)**,
/// beside `step_rows`'s rules for the steps themselves: one flag a step, each `0` or `1`; one row
/// a step flagged `0`, each `vocabulary` wide when the plugin knows it (all of one non-zero width
/// otherwise); one record a step flagged `1`. Every refusal is `MalformedBuffer` naming the word.
pub fn admit_step_greedy(
    steps: usize,
    picks: &[u8],
    rows: &[usize],
    answers: usize,
    vocabulary: Option<usize>,
) -> PluginResult<()> {
    let function = GroupFunction::StepGreedy;
    if steps == 0 || picks.len() != steps {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    admit_greedy_flags(picks.iter().copied(), rows, answers, vocabulary, function)
}

/// **What a plugin holds a `prefill_greedy` call to (ABI 32, group 33)**: every rule
/// [`admit_prefill_rows`] holds the chunks to, one flag a chunk, each `0` or `1` and `1` only on a
/// deciding chunk, one row a deciding chunk flagged `0` (each `vocabulary` wide when given) and one
/// record a deciding chunk flagged `1`. Answers the number of deciding chunks. Every refusal is
/// `MalformedBuffer` naming the word.
pub fn admit_prefill_greedy(
    chunks: &[PrefillChunkRepr],
    picks: &[u8],
    rows: &[usize],
    answers: usize,
    vocabulary: Option<usize>,
) -> PluginResult<u64> {
    let function = GroupFunction::PrefillGreedy;
    let malformed = || PluginRefusal::MalformedBuffer { function };
    let deciding = admit_prefill_chunk_reprs(chunks, function)?;
    if picks.len() != chunks.len()
        || chunks
            .iter()
            .zip(picks)
            .any(|(chunk, flag)| !chunk.deciding() && *flag != 0)
    {
        return Err(malformed());
    }
    let flags = chunks
        .iter()
        .zip(picks)
        .filter(|(chunk, _)| chunk.deciding())
        .map(|(_, flag)| *flag);
    admit_greedy_flags(flags, rows, answers, vocabulary, function)?;
    Ok(deciding)
}

/// **What a plugin holds a `verify_greedy` call to (ABI 33, group 33)**: every rule `verify_rows`
/// holds the runs to (one to `most_rows` runs, each of one to
/// [`SPECULATIVE_VERIFY_MAX_TOKENS`] tokens, no seat twice, at most `most_rows` rows in all: the model's
/// [`verify_call_rows_of`]), one flag a run, each `0` or `1`, one row a token of a run flagged `0` (each
/// `vocabulary` wide when given, and of one width) and one record a token of a run flagged `1`.
/// Answers the number of rows the call owes, flagged or not. Every refusal is `MalformedBuffer`
/// naming the word.
pub fn admit_verify_greedy(
    runs: &[VerifyRunRepr],
    picks: &[u8],
    rows: &[usize],
    answers: usize,
    vocabulary: Option<usize>,
    most_rows: u64,
) -> PluginResult<u64> {
    let function = GroupFunction::VerifyGreedy;
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if runs.is_empty() || runs.len() as u64 > most_rows || picks.len() != runs.len() {
        return Err(malformed());
    }
    let mut total = 0_u64;
    for (index, run) in runs.iter().enumerate() {
        run.admit().map_err(|_| malformed())?;
        if runs
            .get(..index)
            .is_some_and(|earlier| earlier.iter().any(|other| other.slot == run.slot))
        {
            return Err(malformed());
        }
        total += run.tokens.len as u64;
    }
    if total > most_rows {
        return Err(malformed());
    }
    let flags = runs
        .iter()
        .zip(picks)
        .flat_map(|(run, flag)| std::iter::repeat_n(*flag, run.tokens.len));
    admit_greedy_flags(flags, rows, answers, vocabulary, function)?;
    Ok(total)
}

/// The kinds and destinations of a sampled call against its entries (ABI 45): every kind `0`, `1`
/// or `2`; the parameters of a kind `0` or `1` entry all zero ([`SamplingParamsRepr::is_zero`]),
/// those of a kind `2` entry admitted against the vocabulary ([`SamplingParamsRepr::admit`]: the
/// given one, else the rows' width, else `u32::MAX`); one row a row of kind `0` (each `vocabulary`
/// wide when given, and of one non-zero width), one greedy record a row of kind `1` and one sampled
/// record a row of kind `2`. `lengths` is the rows each entry stands for.
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own buffers, as the C table spells them"
)]
fn admit_sampled_kinds(
    kinds: &[u8],
    params: &[SamplingParamsRepr],
    lengths: impl Iterator<Item = usize>,
    rows: &[usize],
    greedy: usize,
    sampled: usize,
    vocabulary: Option<usize>,
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if params.len() != kinds.len() {
        return Err(malformed());
    }
    let width = vocabulary.or_else(|| rows.first().copied());
    let bound = width.map_or(u32::MAX, |width| u32::try_from(width).unwrap_or(u32::MAX));
    let (mut answered_rows, mut greedy_records, mut sampled_records) = (0_usize, 0_usize, 0_usize);
    for ((kind, entry), length) in kinds.iter().zip(params).zip(lengths) {
        match *kind {
            SAMPLED_KIND_ROW | SAMPLED_KIND_GREEDY if !entry.is_zero() => return Err(malformed()),
            SAMPLED_KIND_ROW => answered_rows += length,
            SAMPLED_KIND_GREEDY => greedy_records += length,
            SAMPLED_KIND_SAMPLED => {
                entry.admit(bound).map_err(|_| malformed())?;
                sampled_records += length;
            }
            _ => return Err(malformed()),
        }
    }
    if greedy_records != greedy
        || sampled_records != sampled
        || answered_rows != rows.len()
        || rows.iter().any(|row| *row == 0 || Some(*row) != width)
    {
        return Err(malformed());
    }
    Ok(())
}

/// **What a plugin holds a `step_sampled` call's kinds, parameters and destinations to (ABI 45,
/// group 42)**, beside `step_rows`'s rules for the steps themselves: one kind and one parameter
/// record a step, the rules of the kinds (a kind past `2` refused, the parameters of a kind `0` or
/// `1` step all zero, those of a kind `2` step admitted against the vocabulary), one row a step of
/// kind `0`, each `vocabulary` wide when the plugin knows it (all of one non-zero width otherwise),
/// one greedy record a step of kind `1` and one sampled record a step of kind `2`. Every refusal is
/// `MalformedBuffer` naming the word.
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own buffers, as the C table spells them"
)]
pub fn admit_step_sampled(
    steps: usize,
    kinds: &[u8],
    params: &[SamplingParamsRepr],
    rows: &[usize],
    greedy: usize,
    sampled: usize,
    vocabulary: Option<usize>,
) -> PluginResult<()> {
    let function = GroupFunction::StepSampled;
    if steps == 0 || kinds.len() != steps {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    admit_sampled_kinds(
        kinds,
        params,
        std::iter::repeat_n(1, steps),
        rows,
        greedy,
        sampled,
        vocabulary,
        function,
    )
}

/// **What a plugin holds a `verify_sampled` call to (ABI 45, group 42)**: every rule `verify_rows`
/// holds the runs to (as [`admit_verify_greedy`] states them), one kind and one parameter record a
/// run under the rules of the kinds, one row a token of a run of kind `0` (each `vocabulary` wide
/// when given, and of one width), one greedy record a token of a run of kind `1` and one sampled
/// record a token of a run of kind `2`. Answers the number of rows the call owes, of every kind.
/// Every refusal is `MalformedBuffer` naming the word.
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own buffers, as the C table spells them"
)]
pub fn admit_verify_sampled(
    runs: &[VerifyRunRepr],
    kinds: &[u8],
    params: &[SamplingParamsRepr],
    rows: &[usize],
    greedy: usize,
    sampled: usize,
    vocabulary: Option<usize>,
    most_rows: u64,
) -> PluginResult<u64> {
    let function = GroupFunction::VerifySampled;
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if runs.is_empty() || runs.len() as u64 > most_rows || kinds.len() != runs.len() {
        return Err(malformed());
    }
    let mut total = 0_u64;
    for (index, run) in runs.iter().enumerate() {
        run.admit().map_err(|_| malformed())?;
        if runs
            .get(..index)
            .is_some_and(|earlier| earlier.iter().any(|other| other.slot == run.slot))
        {
            return Err(malformed());
        }
        total += run.tokens.len as u64;
    }
    if total > most_rows {
        return Err(malformed());
    }
    admit_sampled_kinds(
        kinds,
        params,
        runs.iter().map(|run| run.tokens.len),
        rows,
        greedy,
        sampled,
        vocabulary,
        function,
    )?;
    Ok(total)
}

/// **The kinds, parameters, proposals and destinations of a `verify_speculative` call (ABI 46,
/// group 42)**, on both sides of the boundary: every kind `0` to `3`; kinds `0` to `2` exactly as
/// [`admit_verify_sampled`] holds them; a run of kind `3` with parameters admitted against the
/// vocabulary, `len - 1` proposal records in run order, record `r` admitted by
/// [`DraftProposalRepr::admit`] under the parameters of row `r` (undrawn: the verify word does not
/// know the drafter's counter) and naming the run's token `r + 1`, and `len` speculative records.
/// `run_tokens` is each run's tokens; `rows` each kind-`0` destination's width. Answers the rows
/// the call owes, of every kind. Every refusal is `MalformedBuffer` naming `function`.
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own buffers, as the C table spells them"
)]
pub fn admit_speculative_kinds(
    kinds: &[u8],
    params: &[SamplingParamsRepr],
    run_tokens: &[&[u32]],
    proposals: &[DraftProposalRepr],
    rows: &[usize],
    greedy: usize,
    sampled: usize,
    speculative: usize,
    vocabulary: Option<usize>,
    function: GroupFunction,
) -> PluginResult<u64> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if params.len() != kinds.len() || run_tokens.len() != kinds.len() || kinds.is_empty() {
        return Err(malformed());
    }
    let width = vocabulary.or_else(|| rows.first().copied());
    let bound = width.map_or(u32::MAX, |width| u32::try_from(width).unwrap_or(u32::MAX));
    let (mut greedy_rows, mut sampled_rows, mut speculative_rows, mut answered_rows) =
        (0_usize, 0_usize, 0_usize, 0_usize);
    let mut next = proposals.iter();
    let mut total = 0_u64;
    for ((kind, entry), tokens) in kinds.iter().zip(params).zip(run_tokens) {
        let length = tokens.len();
        if length == 0 {
            return Err(malformed());
        }
        total += length as u64;
        match *kind {
            SAMPLED_KIND_ROW | SAMPLED_KIND_GREEDY if !entry.is_zero() => return Err(malformed()),
            SAMPLED_KIND_ROW | SAMPLED_KIND_GREEDY => {}
            SAMPLED_KIND_SAMPLED => entry.admit(bound).map_err(|_| malformed())?,
            SAMPLED_KIND_SPECULATIVE => {
                entry.admit(bound).map_err(|_| malformed())?;
                for (row, token) in tokens.iter().enumerate().skip(1) {
                    let proposal = next.next().ok_or_else(malformed)?;
                    proposal
                        .admit(bound, &entry.at_row(row as u64 - 1), false)
                        .map_err(|_| malformed())?;
                    if proposal.token != *token {
                        return Err(malformed());
                    }
                }
            }
            _ => return Err(malformed()),
        }
        *match *kind {
            SAMPLED_KIND_GREEDY => &mut greedy_rows,
            SAMPLED_KIND_SAMPLED => &mut sampled_rows,
            SAMPLED_KIND_SPECULATIVE => &mut speculative_rows,
            _ => &mut answered_rows,
        } += length;
    }
    if next.next().is_some()
        || greedy_rows != greedy
        || sampled_rows != sampled
        || speculative_rows != speculative
        || answered_rows != rows.len()
        || rows.iter().any(|row| *row == 0 || Some(*row) != width)
    {
        return Err(malformed());
    }
    Ok(total)
}

/// **The draft token each speculative record of a `verify_speculative` call judged** (ABI 46), in
/// record order: the run's token `r + 1` for its row `r`, `None` for its last row; what
/// [`SpeculativePickRepr::admit`] holds each answered record to.
#[must_use]
pub fn speculative_drafts(kinds: &[u8], run_tokens: &[&[u32]]) -> Vec<Option<u32>> {
    kinds
        .iter()
        .zip(run_tokens)
        .filter(|(kind, _)| **kind == SAMPLED_KIND_SPECULATIVE)
        .flat_map(|(_, tokens)| (0..tokens.len()).map(move |row| tokens.get(row + 1).copied()))
        .collect()
}

/// **What both sides hold a `draft_sampled` call to (ABI 46, group 42)**: parameters a sampled
/// entry's (admitted against `u32::MAX`, the vocabulary being the backend's), and one to
/// [`SPECULATIVE_VERIFY_MAX_TOKENS`] proposal records. Every refusal is `MalformedBuffer` naming
/// the word.
pub fn admit_draft_sampled(params: &SamplingParamsRepr, proposals: usize) -> PluginResult<()> {
    let function = GroupFunction::DraftSampled;
    if params.admit(u32::MAX).is_err()
        || proposals == 0
        || proposals as u64 > SPECULATIVE_VERIFY_MAX_TOKENS
    {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **What a `draft_sampled` may answer (ABI 46)**: at most the records it was given, each answered
/// record a drawn proposal ([`DraftProposalRepr::admit`] with `drawn`) under the parameters of its
/// own row against `vocabulary`.
pub fn admit_draft_sampled_answer(
    answered: u64,
    params: &SamplingParamsRepr,
    proposals: &[DraftProposalRepr],
    vocabulary: u32,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer {
        function: GroupFunction::DraftSampled,
    };
    let answered = usize::try_from(answered).map_err(|_| malformed())?;
    let Some(records) = proposals.get(..answered) else {
        return Err(malformed());
    };
    for (row, record) in records.iter().enumerate() {
        record
            .admit(vocabulary, &params.at_row(row as u64), true)
            .map_err(|_| malformed())?;
    }
    Ok(())
}

/// The most mel bins one feature window carries (ABI 31, group 32): Whisper's largest model.
pub const FEATURE_WINDOW_MAX_BINS: u32 = 128;

/// The most frames one feature window carries (ABI 31): thirty seconds at a ten millisecond hop.
pub const FEATURE_WINDOW_MAX_FRAMES: u32 = 3_000;

/// The most values one feature window carries (ABI 31): `bins x frames` at the two maxima, a bound
/// on the call's bytes on both sides of the worker bridge far below its frame.
pub const FEATURE_WINDOW_MAX_VALUES: usize =
    FEATURE_WINDOW_MAX_BINS as usize * FEATURE_WINDOW_MAX_FRAMES as usize;

const _: () =
    assert!(FEATURE_WINDOW_MAX_VALUES * 4 + 4096 < crate::plugin::bridge::MAX_FRAME_PAYLOAD);

/// `FeatureWindowRepr::flags` bit 0 (ABI 37, ADR-0065): the window is one image's patch rows,
/// `frames` patches of `bins` values each, patch-major, on a `grid_width x grid_height` grid.
pub const FEATURE_WINDOW_FLAG_IMAGE_PATCHES: u32 = 1;

/// **Where [`FeatureWindowRepr::flags`] carries an image window's cut budget** (ABI 91, ADR-0013 amendment of 2026-12-23
/// on a tower pass cut at a block's end): bits 16 to 31, milliseconds, zero for a window run whole
/// ([`FeatureWindowRepr::cut_ms`]).
pub const FEATURE_WINDOW_CUT_SHIFT: u32 = 16;

/// **The record of an image window a tower stopped in** (ABI 91): the whole sentence an ordinary `BUSY` of an
/// `encode_features` carrying a cut budget is recorded with (`OTHER`), where the tower ran part of its blocks and
/// committed nothing; the same window goes on from there.
pub const TOWER_PASS_CUT: &str = "a step is in flight: a-tower-pass-cut";

/// The most values one image patch carries (ABI 37, ADR-0065): one patch's flattened
/// `channels x temporal x patch x patch` values.
pub const FEATURE_WINDOW_IMAGE_MAX_BINS: u32 = 1_024;

/// The most patches one image window carries (ABI 37, ADR-0065): the patch grid before any spatial
/// merge, the model's pixel budget.
pub const FEATURE_WINDOW_IMAGE_MAX_FRAMES: u32 = 16_384;

/// The most values one image window carries (ABI 37, ADR-0065): 768-value patch vectors at the
/// most patches, a bound on the call's bytes on both sides of the worker bridge below its frame.
pub const FEATURE_WINDOW_IMAGE_MAX_VALUES: usize = 768 * FEATURE_WINDOW_IMAGE_MAX_FRAMES as usize;

const _: () =
    assert!(FEATURE_WINDOW_IMAGE_MAX_VALUES * 4 + 4096 < crate::plugin::bridge::MAX_FRAME_PAYLOAD);

/// The most values a window of either kind carries: the bound the worker bridge holds a claimed
/// count to before it allocates.
pub const FEATURE_WINDOW_ANY_MAX_VALUES: usize =
    if FEATURE_WINDOW_IMAGE_MAX_VALUES > FEATURE_WINDOW_MAX_VALUES {
        FEATURE_WINDOW_IMAGE_MAX_VALUES
    } else {
        FEATURE_WINDOW_MAX_VALUES
    };

/// **One window for `encode_features` (ABI 31 group 32, ADR-0060; image patches since ABI 37,
/// ADR-0065).**
///
/// With `flags = 0` it is a window of speech features: `frames_data` holds `bins x frames` values,
/// bin-major (all frames of bin 0, then of bin 1, ...), and both grid fields are zero. The host
/// zero-pads a short window to the model's frame count before the call, so `frames` is 3000 for
/// every Whisper model; the field exists so another feature encoder can set its own.
///
/// With [`FEATURE_WINDOW_FLAG_IMAGE_PATCHES`] it is one image: `frames_data` holds `frames` patch
/// vectors of `bins` values each (patch-major rows), `frames = grid_width x grid_height` (the patch
/// grid before any spatial merge), in the model's merge order.
///
/// **Bits 16 to 31 beside that flag are the window's cut budget in milliseconds** (ABI 91,
/// [`FEATURE_WINDOW_CUT_SHIFT`]): zero runs the window whole. Any other figure *permits* the tower to stop after about
/// that long, at a block's end, with nothing committed: it answers the ordinary `BUSY` recorded `OTHER` with the whole
/// sentence [`TOWER_PASS_CUT`], the seat holding the rows it held, and the same window on the same seat goes on from that
/// block. Its rows are bit for bit the rows of a window run whole. Another window on the tower, `drop_cross`, a
/// reservation of zero, a release and `attach_tower` give the part it ran up; words of text seats do not. A tower may
/// run the window whole. `enqueue_encode_features` carries no budget.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      bins
/// 12      4      frames
/// 16      16     frames_data: SliceRepr<f32>
/// 32      4      flags (bit 0 FLAG_IMAGE_PATCHES; bits 16..32 beside it cut budget, ms; every other bit zero)
/// 36      2      grid_width (zero without FLAG_IMAGE_PATCHES)
/// 38      2      grid_height (zero without FLAG_IMAGE_PATCHES)
/// ```
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FeatureWindowRepr {
    pub struct_size: usize,
    /// Mel bins, or values a patch; the model's own count is the backend's to check.
    pub bins: u32,
    /// Frames, one to [`FEATURE_WINDOW_MAX_FRAMES`]; patches, one to
    /// [`FEATURE_WINDOW_IMAGE_MAX_FRAMES`].
    pub frames: u32,
    pub frames_data: SliceRepr<f32>,
    /// Zero, or [`FEATURE_WINDOW_FLAG_IMAGE_PATCHES`] with the window's cut budget.
    pub flags: u32,
    /// Patches across the image's grid; zero for a mel window.
    pub grid_width: u16,
    /// Patches down the image's grid; zero for a mel window.
    pub grid_height: u16,
}

impl FeatureWindowRepr {
    /// Whether the window is one image's patches, whatever its cut budget.
    #[must_use]
    pub const fn is_image(&self) -> bool {
        self.flags & !(0xFFFF << FEATURE_WINDOW_CUT_SHIFT) == FEATURE_WINDOW_FLAG_IMAGE_PATCHES
    }

    /// The window's cut budget in milliseconds (ABI 91), zero for a window run whole.
    #[must_use]
    pub const fn cut_ms(&self) -> u16 {
        (self.flags >> FEATURE_WINDOW_CUT_SHIFT) as u16
    }

    /// Admits what can be read without following a pointer: the size, a known flag word, and
    /// exactly `bins x frames` values behind a non-null pointer. A mel window (`flags = 0`) has one
    /// to [`FEATURE_WINDOW_MAX_BINS`] bins, one to [`FEATURE_WINDOW_MAX_FRAMES`] frames and zero
    /// grid fields; an image window has one to [`FEATURE_WINDOW_IMAGE_MAX_BINS`] values a patch,
    /// one to [`FEATURE_WINDOW_IMAGE_MAX_FRAMES`] patches, a grid of at least one patch each way
    /// that multiplies to `frames`, and at most [`FEATURE_WINDOW_IMAGE_MAX_VALUES`] values. Whether
    /// the model takes this many bins is the backend's to check.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::EncodeFeatures,
        };
        crate::plugin::version::admit_struct_size(
            "FeatureWindowRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let values = (self.bins as usize).checked_mul(self.frames as usize);
        let shaped = match (self.flags, self.is_image()) {
            (0, _) => {
                (1..=FEATURE_WINDOW_MAX_BINS).contains(&self.bins)
                    && (1..=FEATURE_WINDOW_MAX_FRAMES).contains(&self.frames)
                    && self.grid_width == 0
                    && self.grid_height == 0
            }
            (_, true) => {
                (1..=FEATURE_WINDOW_IMAGE_MAX_BINS).contains(&self.bins)
                    && (1..=FEATURE_WINDOW_IMAGE_MAX_FRAMES).contains(&self.frames)
                    && self.grid_width >= 1
                    && self.grid_height >= 1
                    && u32::from(self.grid_width) * u32::from(self.grid_height) == self.frames
                    && values.is_some_and(|values| values <= FEATURE_WINDOW_IMAGE_MAX_VALUES)
            }
            (_, false) => false,
        };
        if !shaped || self.frames_data.ptr.is_null() || values != Some(self.frames_data.len) {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **One feature window, borrowed**: the host's spelling of a [`FeatureWindowRepr`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureWindowInput<'a> {
    pub bins: u32,
    pub frames: u32,
    /// `bins x frames` values: bin-major for a mel window, patch-major for an image window.
    pub values: &'a [f32],
    /// Zero, or [`FEATURE_WINDOW_FLAG_IMAGE_PATCHES`] with the window's cut budget ([`Self::within`]).
    pub flags: u32,
    /// Patches across an image's grid; zero for a mel window.
    pub grid_width: u16,
    /// Patches down an image's grid; zero for a mel window.
    pub grid_height: u16,
}

impl<'a> FeatureWindowInput<'a> {
    /// A mel window of `bins x frames` values, bin-major (`flags = 0`, no grid).
    #[must_use]
    pub fn mel(bins: u32, frames: u32, values: &'a [f32]) -> Self {
        Self {
            bins,
            frames,
            values,
            flags: 0,
            grid_width: 0,
            grid_height: 0,
        }
    }

    /// One image's patch rows: `grid_width x grid_height` patches of `bins` values each,
    /// patch-major ([`FEATURE_WINDOW_FLAG_IMAGE_PATCHES`]). `frames` is the grid's product.
    #[must_use]
    pub fn image(grid_width: u16, grid_height: u16, bins: u32, values: &'a [f32]) -> Self {
        Self {
            bins,
            frames: u32::from(grid_width) * u32::from(grid_height),
            values,
            flags: FEATURE_WINDOW_FLAG_IMAGE_PATCHES,
            grid_width,
            grid_height,
        }
    }

    /// **This window with a cut budget of `cut_ms` milliseconds** (ABI 91), zero for a window run whole.
    #[must_use]
    pub const fn within(self, cut_ms: u16) -> Self {
        let kind = self.flags & !(0xFFFF << FEATURE_WINDOW_CUT_SHIFT);
        Self {
            flags: kind | ((cut_ms as u32) << FEATURE_WINDOW_CUT_SHIFT),
            ..self
        }
    }
}

impl FeatureWindowInput<'_> {
    /// [`FeatureWindowRepr::is_image`] of this window.
    #[must_use]
    pub fn is_image(&self) -> bool {
        self.repr().is_image()
    }

    /// [`FeatureWindowRepr::cut_ms`] of this window.
    #[must_use]
    pub fn cut_ms(&self) -> u16 {
        self.repr().cut_ms()
    }

    /// The representation of this window, pointing into the storage it borrows.
    #[must_use]
    pub fn repr(&self) -> FeatureWindowRepr {
        FeatureWindowRepr {
            struct_size: std::mem::size_of::<FeatureWindowRepr>(),
            bins: self.bins,
            frames: self.frames,
            frames_data: SliceRepr::of(self.values),
            flags: self.flags,
            grid_width: self.grid_width,
            grid_height: self.grid_height,
        }
    }

    /// What both sides of the boundary hold an `encode_features` window to before it crosses.
    pub fn admit(&self) -> PluginResult<()> {
        self.repr().admit()
    }
}

/// `CrossRegionRepr::flags` bit 0 (ABI 37, ADR-0013 amendment of 2026-11-01): the region holds
/// embedding rows of `row_width` elements that substitute the embedding of the model's pad tokens,
/// not cross keys and values.
pub const CROSS_REGION_FLAG_EMBEDDING_ROWS: u32 = 1;

/// `CrossRegionRepr::flags` bit 1 (ABI 37, ADR-0065): several windows fill one region, each
/// appending its rows; only together with [`CROSS_REGION_FLAG_EMBEDDING_ROWS`].
pub const CROSS_REGION_FLAG_MULTI_WINDOW: u32 = 2;

/// `CrossRegionRepr::flags` bit 2 (ABI 37, ADR-0065): the encoder takes image windows
/// ([`FEATURE_WINDOW_FLAG_IMAGE_PATCHES`]), so `bins` and `frames` are an image window's bounds;
/// only together with [`CROSS_REGION_FLAG_EMBEDDING_ROWS`].
pub const CROSS_REGION_FLAG_IMAGE_WINDOWS: u32 = 4;

/// Every `CrossRegionRepr::flags` bit ABI 37 defines.
const CROSS_REGION_KNOWN_FLAGS: u32 = CROSS_REGION_FLAG_EMBEDDING_ROWS
    | CROSS_REGION_FLAG_MULTI_WINDOW
    | CROSS_REGION_FLAG_IMAGE_WINDOWS;

/// The widest embedding row a region may declare (ABI 37): a bound on a model's hidden width.
pub const CROSS_REGION_MAX_ROW_WIDTH: u32 = 16_384;

/// The most rows a region of image windows may declare (ABI 37, ADR-0065).
pub const CROSS_REGION_IMAGE_MAX_POSITIONS: u32 = 4_096;

/// The most positions any region declares, so the most one `encode_features` may answer: the bound
/// the worker bridge holds an answer to.
pub const CROSS_REGION_ANY_MAX_POSITIONS: u32 =
    if CROSS_REGION_IMAGE_MAX_POSITIONS > FEATURE_WINDOW_MAX_FRAMES {
        CROSS_REGION_IMAGE_MAX_POSITIONS
    } else {
        FEATURE_WINDOW_MAX_FRAMES
    };

/// **What `get_cross_region` answers** (ABI 31 group 32, ADR-0060): whether the model needs a seat to
/// hold an encoder product, how many cross positions that is, the bytes a seat holds for it (the
/// figure placement charges) and the feature shape its encoder takes. A model that needs none
/// answers `needs_cross = 0` and zero for the rest.
///
/// Since ABI 37 the region has a kind: `flags = 0` is ABI 31's cross keys and values for the
/// decoder's cross-attention layers (`row_width` zero); [`CROSS_REGION_FLAG_EMBEDDING_ROWS`] is a
/// region of embedding rows of `row_width` elements (`cross_positions` the most rows, `bytes` what
/// a seat holds for them), [`CROSS_REGION_FLAG_MULTI_WINDOW`] lets several windows fill it, and
/// [`CROSS_REGION_FLAG_IMAGE_WINDOWS`] says the encoder takes image windows, so `bins` and `frames`
/// are an image window's bounds.
///
/// The host writes [`Self::UNWRITTEN`] before the call and holds the answer to [`Self::admit`] on both
/// sides, so an answer the backend never wrote, or one that contradicts itself, is refused rather
/// than read as a model that needs no region.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      needs_cross (0 or 1)
/// 12      4      bins
/// 16      4      frames
/// 20      4      cross_positions
/// 24      8      bytes
/// 32      4      flags (bit 0 EMBEDDING_ROWS, bit 1 MULTI_WINDOW, bit 2 IMAGE_WINDOWS)
/// 36      4      row_width (elements a row with EMBEDDING_ROWS, else zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CrossRegionRepr {
    pub struct_size: usize,
    pub needs_cross: u32,
    /// Mel bins (values a patch for image windows) the encoder expects; zero when no region is
    /// needed.
    pub bins: u32,
    /// Frames (patches for image windows) the encoder expects; zero when no region is needed.
    pub frames: u32,
    /// Cross positions (rows) a window leaves in the seat; zero when no region is needed.
    pub cross_positions: u32,
    /// Bytes a seat holds for the region; zero when none is needed.
    pub bytes: u64,
    /// The region's kind: zero (cross keys and values) or [`CROSS_REGION_FLAG_EMBEDDING_ROWS`],
    /// optionally with [`CROSS_REGION_FLAG_MULTI_WINDOW`] and [`CROSS_REGION_FLAG_IMAGE_WINDOWS`].
    pub flags: u32,
    /// Elements one embedding row holds (the model's hidden width); zero without
    /// [`CROSS_REGION_FLAG_EMBEDDING_ROWS`].
    pub row_width: u32,
}

impl CrossRegionRepr {
    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        needs_cross: u32::MAX,
        bins: u32::MAX,
        frames: u32::MAX,
        cross_positions: u32::MAX,
        bytes: u64::MAX,
        flags: u32::MAX,
        row_width: u32::MAX,
    };

    /// A model that needs no cross region.
    pub const NONE: Self = Self {
        struct_size: std::mem::size_of::<Self>(),
        needs_cross: 0,
        bins: 0,
        frames: 0,
        cross_positions: 0,
        bytes: 0,
        flags: 0,
        row_width: 0,
    };

    /// **The answer's own admission, on both sides of the boundary**: its size, every field written,
    /// a flag of zero or one, all zeros when no region is needed, and when one is: bins, frames,
    /// positions and bytes of some size inside the window's bounds.
    ///
    /// With `flags = 0` (cross keys and values) `row_width` is zero, the window is a mel window and
    /// there are no more cross positions than frames. With [`CROSS_REGION_FLAG_EMBEDDING_ROWS`] the
    /// region is needed, `row_width` is one to [`CROSS_REGION_MAX_ROW_WIDTH`] and the rows are
    /// bounded by the window's kind: at most [`FEATURE_WINDOW_MAX_FRAMES`] for a mel window, at most
    /// [`CROSS_REGION_IMAGE_MAX_POSITIONS`] for image windows ([`CROSS_REGION_FLAG_IMAGE_WINDOWS`],
    /// whose bins and frames are the image window's bounds). [`CROSS_REGION_FLAG_MULTI_WINDOW`] and
    /// [`CROSS_REGION_FLAG_IMAGE_WINDOWS`] stand only beside the rows flag; any other bit, or a
    /// width without the rows flag, is refused. A width above the model's hidden width is the
    /// backend's and the host's to check.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetCrossRegion,
        };
        crate::plugin::version::admit_struct_size(
            "CrossRegionRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let unwritten = [
            self.needs_cross,
            self.bins,
            self.frames,
            self.cross_positions,
            self.flags,
            self.row_width,
        ]
        .contains(&u32::MAX)
            || self.bytes == u64::MAX;
        if unwritten || self.flags & !CROSS_REGION_KNOWN_FLAGS != 0 {
            return Err(malformed());
        }
        let rows = self.flags & CROSS_REGION_FLAG_EMBEDDING_ROWS != 0;
        let image = self.flags & CROSS_REGION_FLAG_IMAGE_WINDOWS != 0;
        if !rows && (self.flags != 0 || self.row_width != 0) {
            return Err(malformed());
        }
        let window = if image {
            (1..=FEATURE_WINDOW_IMAGE_MAX_BINS).contains(&self.bins)
                && (1..=FEATURE_WINDOW_IMAGE_MAX_FRAMES).contains(&self.frames)
        } else {
            (1..=FEATURE_WINDOW_MAX_BINS).contains(&self.bins)
                && (1..=FEATURE_WINDOW_MAX_FRAMES).contains(&self.frames)
        };
        let sound = match (self.needs_cross, rows) {
            (0, false) => {
                self.bins == 0 && self.frames == 0 && self.cross_positions == 0 && self.bytes == 0
            }
            (1, false) => {
                window && (1..=self.frames).contains(&self.cross_positions) && self.bytes > 0
            }
            (1, true) => {
                let most_rows = if image {
                    CROSS_REGION_IMAGE_MAX_POSITIONS
                } else {
                    FEATURE_WINDOW_MAX_FRAMES
                };
                window
                    && (1..=CROSS_REGION_MAX_ROW_WIDTH).contains(&self.row_width)
                    && (1..=most_rows).contains(&self.cross_positions)
                    && self.bytes > 0
            }
            _ => false,
        };
        if sound { Ok(()) } else { Err(malformed()) }
    }
}

/// `poll_step`: the ticket's word has not finished (ABI 36).
pub const STEP_STATE_PENDING: u32 = 0;
/// `poll_step`: the ticket's word finished and `collect_step` will answer it (ABI 36).
pub const STEP_STATE_DONE: u32 = 1;
/// `poll_step`: the ticket's word failed; `code` is the status `collect_step` will answer (ABI 36).
pub const STEP_STATE_FAILED: u32 = 2;

/// **Where a ticket stands (ABI 36, group 35, ADR-0064).**
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      state (0 pending, 1 done, 2 failed)
/// 12      4      code  (the failing Status code; zero unless failed)
/// ```
///
/// A `DONE` poll does not retire the ticket: only `collect_step` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct StepStateRepr {
    pub struct_size: usize,
    pub state: u32,
    pub code: u32,
}

impl StepStateRepr {
    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        state: u32::MAX,
        code: u32::MAX,
    };

    /// A pending ticket.
    #[must_use]
    pub const fn pending() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            state: STEP_STATE_PENDING,
            code: 0,
        }
    }

    /// A finished ticket.
    #[must_use]
    pub const fn done() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            state: STEP_STATE_DONE,
            code: 0,
        }
    }

    /// A failed ticket carrying the status its collect will answer.
    #[must_use]
    pub const fn failed(code: u32) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            state: STEP_STATE_FAILED,
            code,
        }
    }

    /// **The answer's own admission, on both sides of the boundary**: its size, a defined state,
    /// a zero code unless failed and, when failed, a defined status other than `OK`.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::PollStep,
        };
        crate::plugin::version::admit_struct_size(
            "StepStateRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let sound = match self.state {
            STEP_STATE_PENDING | STEP_STATE_DONE => self.code == 0,
            STEP_STATE_FAILED => {
                self.code != crate::plugin::status::Status::OK.0
                    && crate::plugin::status::Status(self.code).name().is_ok()
            }
            _ => false,
        };
        if sound { Ok(()) } else { Err(malformed()) }
    }
}

/// The longest id sequence a voice request may carry, whatever a voice declares (ABI 35).
pub const SYNTHESIS_MAX_IDS: u32 = 4_096;

/// The most frames one id may last, whatever a voice declares (ABI 35).
pub const SYNTHESIS_MAX_FRAMES_PER_ID: u32 = 256;

/// The most samples one request may answer, whatever a voice declares (ABI 35): five minutes at 48 kHz.
pub const SYNTHESIS_MAX_SAMPLES_PER_REQUEST: u64 = 48_000 * 300;

/// **What a loaded voice is (ABI 35, group 34, ADR-0013 amendment of 2026-11-01).**
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      sample_rate          (Hz)
/// 12      4      id_count             (valid ids are 0 .. id_count - 1)
/// 16      4      max_ids              (longest id sequence one request may carry)
/// 20      4      max_frames_per_id    (the duration clamp, on the integer frame count)
/// 24      4      hop                  (samples per frame)
/// 28      4      max_in_flight
/// 32      8      working_set_bytes    (device bytes one in-flight request needs at the maxima)
/// 40      4      noise_scale_default  (f32)
/// 44      4      length_scale_default (f32)
/// 48      4      noise_w_default      (f32)
/// 52      4      length_scale_min     (f32)
/// 56      4      length_scale_max     (f32)
/// 60      4      reserved (zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct VoiceInfoRepr {
    pub struct_size: usize,
    pub sample_rate: u32,
    pub id_count: u32,
    pub max_ids: u32,
    pub max_frames_per_id: u32,
    pub hop: u32,
    pub max_in_flight: u32,
    pub working_set_bytes: u64,
    pub noise_scale_default: f32,
    pub length_scale_default: f32,
    pub noise_w_default: f32,
    pub length_scale_min: f32,
    pub length_scale_max: f32,
    /// Zero.
    pub reserved: u32,
}

impl VoiceInfoRepr {
    /// What the host writes before the call, so an answer the backend never wrote is refused.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        sample_rate: u32::MAX,
        id_count: u32::MAX,
        max_ids: u32::MAX,
        max_frames_per_id: u32::MAX,
        hop: u32::MAX,
        max_in_flight: u32::MAX,
        working_set_bytes: u64::MAX,
        noise_scale_default: f32::NAN,
        length_scale_default: f32::NAN,
        noise_w_default: f32::NAN,
        length_scale_min: f32::NAN,
        length_scale_max: f32::NAN,
        reserved: 0,
    };

    /// **The most samples a request of `ids` ids may answer**: `ids x max_frames_per_id x hop`.
    #[must_use]
    pub fn samples_bound(&self, ids: usize) -> Option<u64> {
        (ids as u64)
            .checked_mul(u64::from(self.max_frames_per_id))?
            .checked_mul(u64::from(self.hop))
    }

    /// **The answer's own admission, on both sides of the boundary**: its size, every field
    /// written, a zero reserved word, every count inside its bound, finite scales with the default
    /// inside the accepted range, and a sample bound for a full request inside
    /// [`SYNTHESIS_MAX_SAMPLES_PER_REQUEST`].
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetVoice,
        };
        crate::plugin::version::admit_struct_size(
            "VoiceInfoRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let scales = [
            self.noise_scale_default,
            self.length_scale_default,
            self.noise_w_default,
            self.length_scale_min,
            self.length_scale_max,
        ];
        let sound = self.reserved == 0
            && (8_000..=192_000).contains(&self.sample_rate)
            && (1..=65_536).contains(&self.id_count)
            && (1..=SYNTHESIS_MAX_IDS).contains(&self.max_ids)
            && (1..=SYNTHESIS_MAX_FRAMES_PER_ID).contains(&self.max_frames_per_id)
            && (1..=4_096).contains(&self.hop)
            && (1..=64).contains(&self.max_in_flight)
            && self.working_set_bytes > 0
            && self.working_set_bytes != u64::MAX
            && scales.iter().all(|v| v.is_finite() && *v >= 0.0)
            && self.length_scale_min > 0.0
            && self.length_scale_min <= self.length_scale_default
            && self.length_scale_default <= self.length_scale_max
            && self
                .samples_bound(self.max_ids as usize)
                .is_some_and(|bound| bound <= SYNTHESIS_MAX_SAMPLES_PER_REQUEST);
        if sound { Ok(()) } else { Err(malformed()) }
    }
}

/// **One synthesis request (ABI 35, group 34).**
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       16     ids: SliceRepr<u32>
/// 24      4      noise_scale (f32)
/// 28      4      length_scale (f32)
/// 32      4      noise_w (f32)
/// 36      4      reserved (zero)
/// 40      8      seed
/// ```
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct SynthesisRequestRepr {
    pub struct_size: usize,
    pub ids: SliceRepr<u32>,
    pub noise_scale: f32,
    pub length_scale: f32,
    pub noise_w: f32,
    /// Zero.
    pub reserved: u32,
    pub seed: u64,
}

impl SynthesisRequestRepr {
    /// Admits what can be read without following a pointer: the size, a zero reserved word,
    /// one to `info.max_ids` ids behind a non-null pointer, scales that are finite and
    /// non-negative with the length scale inside the voice's range.
    /// Whether each id is inside the alphabet is checked on the ids themselves, read through the
    /// boundary module, by the host's admission of the request.
    pub fn admit(&self, info: &VoiceInfoRepr) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::Synthesize,
        };
        crate::plugin::version::admit_struct_size(
            "SynthesisRequestRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let sound = self.reserved == 0
            && self.ids.len >= 1
            && self.ids.len <= info.max_ids as usize
            && !self.ids.ptr.is_null()
            && self.noise_scale.is_finite()
            && self.noise_scale >= 0.0
            && self.noise_w.is_finite()
            && self.noise_w >= 0.0
            && self.length_scale.is_finite()
            && (info.length_scale_min..=info.length_scale_max).contains(&self.length_scale);
        if sound { Ok(()) } else { Err(malformed()) }
    }
}

/// **One synthesis request, borrowed**: the host's spelling of a [`SynthesisRequestRepr`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SynthesisInput<'a> {
    pub ids: &'a [u32],
    pub noise_scale: f32,
    pub length_scale: f32,
    pub noise_w: f32,
    pub seed: u64,
}

impl SynthesisInput<'_> {
    /// The representation of this request, pointing into the storage it borrows.
    #[must_use]
    pub fn repr(&self) -> SynthesisRequestRepr {
        SynthesisRequestRepr {
            struct_size: std::mem::size_of::<SynthesisRequestRepr>(),
            ids: SliceRepr::of(self.ids),
            noise_scale: self.noise_scale,
            length_scale: self.length_scale,
            noise_w: self.noise_w,
            reserved: 0,
            seed: self.seed,
        }
    }
}

/// The most requests one `synthesize_rows` call carries (ABI 43, group 40): the figure both sides admit.
pub const SYNTHESIS_ROWS_MAX: usize = 16;

/// **One row's answer of `synthesize_rows` (ABI 43, group 40).**
///
/// ```text
/// offset  width  field
/// 0       8      written   (samples written into the row's destination; zero for a refused row)
/// 8       4      status    (OK, or the status the row's single `synthesize` would have answered)
/// 12      4      reserved  (zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SynthesisAnswerRepr {
    pub written: u64,
    pub status: u32,
    /// Zero.
    pub reserved: u32,
}

impl SynthesisAnswerRepr {
    /// What the host writes before the call, so a row the backend never answered is refused.
    pub const UNWRITTEN: Self = Self {
        written: u64::MAX,
        status: u32::MAX,
        reserved: 0,
    };

    /// **A row's answer held to its rules**: the reserved word zero; an `OK` row wrote at least one
    /// sample and no more than its destination holds and than `bound` (`ids x max_frames_per_id
    /// x hop`); any other row wrote nothing. The status of a refused row must be one the single word
    /// may answer (not [`Self::UNWRITTEN`]'s).
    pub fn admit(&self, destination_len: usize, bound: u64) -> PluginResult<()> {
        let ok = self.status == crate::plugin::status::Status::OK.0;
        let sound = self.reserved == 0
            && self.status != u32::MAX
            && if ok {
                self.written >= 1 && self.written <= bound && self.written <= destination_len as u64
            } else {
                self.written == 0
            };
        if sound {
            Ok(())
        } else {
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SynthesizeRows,
            })
        }
    }
}

/// `token_source` of a [`ChainedStepRepr`]: the input token is the step's own `token` field.
pub const CHAINED_TOKEN_GIVEN: u32 = 0;
/// `token_source` of a [`ChainedStepRepr`]: the input token is the pick the same seat's previous
/// chained or greedy step wrote on the device; the `token` field is ignored and must be zero.
pub const CHAINED_TOKEN_PREVIOUS_PICK: u32 = 1;

/// **The group 39 record of a model that draws no chained sampled pick** (ABI 70, an `OTHER` record's whole sentence):
/// a backend that declares `chained-sampled` answers `enqueue_step_picks` with a sampled step `BUSY` with no effect
/// and writes exactly this where the loaded model's engine chains no sampled pick, and the host stops asking that model
/// (its sampled rounds run unchained from then on). Any other `BUSY` is a round that cannot be queued now.
pub const CHAINED_PICKS_ABSENT: &str =
    "chained-picks-absent: this model's engine draws no chained sampled pick";

/// **One step of a chained greedy decode (ABI 44, group 41, ADR-0013 amendment of 2026-11-06).**
///
/// A [`BatchedStepRepr`] and a `token_source`: every step is a greedy step, answered as a
/// [`GreedyPickRepr`].
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      slot          (RequestSlotId::get())
/// 12      4      token         (the input token when token_source is GIVEN; zero otherwise)
/// 16      8      position
/// 24      4      token_source  (CHAINED_TOKEN_GIVEN or CHAINED_TOKEN_PREVIOUS_PICK)
/// 28      4      reserved      (zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ChainedStepRepr {
    pub struct_size: usize,
    pub slot: u32,
    pub token: u32,
    pub position: u64,
    pub token_source: u32,
    /// Zero.
    pub reserved: u32,
}

impl ChainedStepRepr {
    /// **A step held to its rules**: its size, a known token source, the token zero beside a
    /// previous pick, the reserved word zero.
    pub fn admit(&self, function: GroupFunction) -> PluginResult<()> {
        crate::plugin::version::admit_struct_size(
            "ChainedStepRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
        let sound = self.reserved == 0
            && match self.token_source {
                CHAINED_TOKEN_GIVEN => true,
                CHAINED_TOKEN_PREVIOUS_PICK => self.token == 0,
                _ => false,
            };
        if sound {
            Ok(())
        } else {
            Err(PluginRefusal::MalformedBuffer { function })
        }
    }
}

/// **One greedy pick in place of a logits row (ABI 32, group 33, ADR-0063).**
///
/// The pick of a row is the scan of the `f32` row the ordinary word (`step_rows`, `prefill_rows`)
/// would have answered, bit for bit ([`Self::of_row`]): `value` the fold `v > best ? v : best` from
/// `best = -inf` (a `NaN` never wins, `+inf` can, `-0.0 == 0.0`), `token` the lowest index holding
/// `value` ([`Self::NONE_TOKEN`] when none does: a row of nothing but `NaN`), `candidates` the count
/// of elements above negative infinity. How a backend computes it is its own.
///
/// ```text
/// offset  width  field
/// 0       4      token        (u32::MAX: the row held no number)
/// 4       4      candidates   (elements above negative infinity)
/// 8       4      value        (f32 bits of the largest value; negative infinity when nothing beat it)
/// 12      4      reserved     (zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct GreedyPickRepr {
    pub token: u32,
    pub candidates: u32,
    /// `f32::to_bits` of the largest value.
    pub value: u32,
    /// Zero.
    pub reserved: u32,
}

/// **Which rule of [`GreedyPickRepr::admit`] a record breaks.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GreedyPickDefect {
    /// The reserved word is not zero.
    Reserved,
    /// The value is a `NaN`, which the fold never answers.
    NanValue,
    /// A token at or past the vocabulary that is not [`GreedyPickRepr::NONE_TOKEN`].
    TokenPastVocabulary,
    /// [`GreedyPickRepr::NONE_TOKEN`] beside a candidate or a value other than negative
    /// infinity: a row with no number has neither.
    NoneWithNumber,
    /// More candidates than the row has elements.
    CandidatesPastVocabulary,
    /// No candidate beside a value above negative infinity, or candidates beside a value of
    /// negative infinity.
    CandidatesDisagreeWithValue,
}

impl GreedyPickRepr {
    /// The token of a row that held no number (every element `NaN`).
    pub const NONE_TOKEN: u32 = u32::MAX;

    /// **The token the record chooses, if any** (the review of `9edf74d9b`): `None` for a row with no number
    /// ([`Self::NONE_TOKEN`]) and for a row with no candidate above negative infinity, whose record names the first word
    /// at negative infinity ([`Self::of_row`]: `[NaN, -inf, -inf]` answers word 1, as ONNX ArgMax does) beside
    /// `candidates == 0`, the row a suppressed word's mask leaves when it was the row's only number. Every reader that
    /// turns a greedy record into a next input, a chained entry, a draft anchor, an accepted correction or a published
    /// token reads it through here; the record itself is the device's answer and stays as it is.
    #[must_use]
    pub const fn chosen(&self) -> Option<u32> {
        if self.token == Self::NONE_TOKEN || self.candidates == 0 {
            None
        } else {
            Some(self.token)
        }
    }

    /// **The record of a device's four words** `[token, candidates, value, reserved]`, as a backend reads them back.
    #[must_use]
    pub const fn of_words(words: [u32; 4]) -> Self {
        let [token, candidates, value, reserved] = words;
        Self {
            token,
            candidates,
            value,
            reserved,
        }
    }

    /// **The pick of `row`**: the one definition of the rule on the device side, which the fixture
    /// and the CPU backend answer with and every backend's record must equal.
    #[must_use]
    pub fn of_row(row: &[f32]) -> Self {
        // Three passes the compiler vectorizes (a branch on every element costs more than the copy of
        // a 150,000-word row does): the maximum in eight running lanes (`f32::max` ignores a `NaN`),
        // the count of numbers above negative infinity, and the first position equal to the maximum.
        let mut lanes = [f32::NEG_INFINITY; 8];
        let mut above = [0_u32; 8];
        let (chunks, tail) = row.as_chunks::<8>();
        for chunk in chunks {
            for ((best, count), &value) in lanes.iter_mut().zip(above.iter_mut()).zip(chunk) {
                *best = best.max(value);
                *count += u32::from(value > f32::NEG_INFINITY);
            }
        }
        let mut best = lanes.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut candidates = above.iter().fold(0_u32, |sum, n| sum.saturating_add(*n));
        for &value in tail {
            best = best.max(value);
            candidates = candidates.saturating_add(u32::from(value > f32::NEG_INFINITY));
        }
        // `==` is the comparison the rule names: `-0.0` holds `0.0`'s value and a `NaN` holds none.
        // The value is the first element equal to the maximum (`f32::max` may answer either zero).
        let found = row.iter().position(|&value| value == best);
        if let Some(&first) = found.and_then(|index| row.get(index)) {
            best = first;
        }
        let token = found.map_or(Self::NONE_TOKEN, |index| {
            u32::try_from(index).unwrap_or(Self::NONE_TOKEN)
        });
        Self {
            token,
            candidates,
            value: best.to_bits(),
            reserved: 0,
        }
    }

    /// **The conformance rows of the pick rule** with their hand-derived answers, `(row, token, value bits)`: ties, both zeros, infinities,
    /// a `NaN` that never wins, a row of nothing but `NaN` (token [`Self::NONE_TOKEN`], value negative infinity), a row of negative infinity, the
    /// lane tail and a recognition-sized row. Every backend's `ArgMax` and `ReduceMax` over the last axis (ONNX ArgMax-11 / ReduceMax-11, the
    /// graph table's picks) must answer these rows' tokens (as `int64`) and values bit for bit; [`Self::of_row`] is the oracle they are checked
    /// against.
    #[must_use]
    pub fn conformance_rows() -> Vec<(Vec<f32>, u32, u32)> {
        let (nan, inf, ninf) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
        let mut tail = vec![0.0_f32; 9];
        tail.push(4.0);
        let peak: Vec<f32> = (0..18385)
            .map(|i| if i == 18384 { 1.0 } else { 0.0 })
            .collect();
        let tied: Vec<f32> = (0..18385)
            .map(|i| if i == 100 || i == 18000 { 2.0 } else { 0.5 })
            .collect();
        let mut rows: Vec<(Vec<f32>, u32, u32)> = [
            (vec![1.0, 3.0, 2.0], 1, 3.0_f32),
            (vec![2.0, 5.0, 5.0, 1.0], 1, 5.0),
            (vec![7.0, 7.0, 7.0], 0, 7.0),
            (vec![-3.0, -2.0, -5.0], 1, -2.0),
            (vec![nan, 1.0, nan, 2.0], 3, 2.0),
            (vec![nan, nan, 0.5], 2, 0.5),
            (vec![inf, 1.0, inf], 0, inf),
            (vec![1.0, inf, ninf], 1, inf),
            (vec![ninf, ninf], 0, ninf),
            (vec![nan, ninf, ninf], 1, ninf),
            (vec![9.0], 0, 9.0),
            (tail, 9, 4.0),
            (peak, 18384, 1.0),
            (tied, 100, 2.0),
        ]
        .into_iter()
        .map(|(row, token, value)| (row, token, value.to_bits()))
        .collect();
        rows.push((vec![-0.0, 0.0], 0, (-0.0_f32).to_bits()));
        rows.push((vec![0.0, -0.0], 0, 0.0_f32.to_bits()));
        rows.push((vec![-1.0, -0.0, 0.0], 1, (-0.0_f32).to_bits()));
        rows.push((vec![nan, nan, nan], Self::NONE_TOKEN, ninf.to_bits()));
        rows.push((vec![nan], Self::NONE_TOKEN, ninf.to_bits()));
        rows
    }

    /// **A record's own admission against the row width it stands for**, on both sides of the
    /// boundary: a zero reserved word; no `NaN` value; a token below `vocabulary` or
    /// [`Self::NONE_TOKEN`]; [`Self::NONE_TOKEN`] only with no candidate and a value of negative
    /// infinity; no more candidates than `vocabulary`; no candidate exactly when the value is
    /// negative infinity.
    pub fn admit(&self, vocabulary: u32) -> Result<(), GreedyPickDefect> {
        let value = f32::from_bits(self.value);
        if self.reserved != 0 {
            return Err(GreedyPickDefect::Reserved);
        }
        if value.is_nan() {
            return Err(GreedyPickDefect::NanValue);
        }
        if self.token == Self::NONE_TOKEN {
            if self.candidates != 0 || value != f32::NEG_INFINITY {
                return Err(GreedyPickDefect::NoneWithNumber);
            }
        } else if self.token >= vocabulary {
            return Err(GreedyPickDefect::TokenPastVocabulary);
        }
        if self.candidates > vocabulary {
            return Err(GreedyPickDefect::CandidatesPastVocabulary);
        }
        if (self.candidates == 0) != (value == f32::NEG_INFINITY) {
            return Err(GreedyPickDefect::CandidatesDisagreeWithValue);
        }
        Ok(())
    }
}

/// **The sampling parameters of one entry of a sampled word (ABI 45, group 42, ADR-0013 amendment
/// of 2026-11-10).**
///
/// What [`SampledPickRepr::of_row`] draws a row's token with: the temperature, the nucleus mass,
/// the top-k bound, the model's final logit soft-cap (ABI 71; zero: none), the request's seed and
/// the generator counter of the entry's first row (a verify run's row `r` draws at `position + r`).
///
/// ```text
/// offset  width  field
/// 0       4      temperature  (f32, finite and above zero)
/// 4       4      top_p        (f32, in (0, 1])
/// 8       4      top_k        (0: no bound)
/// 12      4      soft_cap     (f32: zero, no cap; otherwise finite and above zero, ABI 71)
/// 16      8      seed
/// 24      8      position     (the generator counter of the entry's first row)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[repr(C)]
pub struct SamplingParamsRepr {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    /// **The model's final logit soft-cap** (ABI 71, ADR-0016 amendment of 2026-12-02, decision 8):
    /// every element of the row is read as [`tenta_numerics::tenta_soft_cap`]`(x, soft_cap)` before
    /// the draw. Zero (positive zero) is no cap. A model parameter, never a caller's.
    pub soft_cap: f32,
    pub seed: u64,
    pub position: u64,
}

/// **Whether any record of a word carries a soft-cap** (ABI 71): what a plugin that declares `sampled-soft-cap`
/// absent refuses before any effect, and what the host never hands it.
#[must_use]
pub fn any_soft_cap(params: &[SamplingParamsRepr]) -> bool {
    params.iter().any(|entry| entry.soft_cap.to_bits() != 0)
}

/// **Which rule of [`SamplingParamsRepr::admit`] a record breaks.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingParamsDefect {
    /// A soft-cap that is neither positive zero nor a finite number above zero (ABI 71).
    SoftCap,
    /// A temperature that is not a finite number above zero, or one so small that its scale
    /// ([`SamplingParamsRepr::scale`]) is not finite.
    Temperature,
    /// A nucleus mass outside `(0, 1]`.
    TopP,
    /// A top-k bound past the vocabulary.
    TopK,
}

/// `2^24`: the denominator the nucleus mass is rounded to ([`SamplingParamsRepr::mass`]).
const SAMPLED_MASS_ONE: u64 = 1 << 24;

/// **A sampled word's entry answers its row** (ABI 45): its parameters all zero.
pub const SAMPLED_KIND_ROW: u8 = 0;
/// **A sampled word's entry answers its greedy pick** ([`GreedyPickRepr::of_row`]): its parameters
/// all zero.
pub const SAMPLED_KIND_GREEDY: u8 = 1;
/// **A sampled word's entry answers its sampled pick** ([`SampledPickRepr::of_row`] under its
/// parameters moved to the row).
pub const SAMPLED_KIND_SAMPLED: u8 = 2;
/// **A speculative word's run answers each row's speculative pick** (ABI 46,
/// [`SpeculativePickRepr::of_row`]): rows before the last judge the run's next token by its
/// proposal record, the last row is the plain draw.
pub const SAMPLED_KIND_SPECULATIVE: u8 = 3;

impl SamplingParamsRepr {
    /// **Every bit zero**: the record a kind `0` or `1` entry carries ([`SAMPLED_KIND_ROW`],
    /// [`SAMPLED_KIND_GREEDY`]). A negative zero is not zero.
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        self.temperature.to_bits() == 0
            && self.top_p.to_bits() == 0
            && self.top_k == 0
            && self.soft_cap.to_bits() == 0
            && self.seed == 0
            && self.position == 0
    }

    /// **The scale of the exponent**: `log2(e) / temperature`, one `f32` division (correctly
    /// rounded on every host). A row's weight is `2^((x - peak) * scale)`, so a temperature divides
    /// the logits as the host sampler's does, folded into the base-two exponent.
    #[must_use]
    pub fn scale(&self) -> f32 {
        std::f32::consts::LOG2_E / self.temperature
    }

    /// **The nucleus mass in `2^-24` units**: `top_p * 2^24` rounded to the nearest integer (ties
    /// away from zero), at least one. Exact: an `f32` in `(0, 1]` times `2^24` is exact in `f64`.
    #[must_use]
    pub fn mass(&self) -> u32 {
        let units = (f64::from(self.top_p) * SAMPLED_MASS_ONE as f64).round();
        (units as u32).clamp(1, SAMPLED_MASS_ONE as u32)
    }

    /// The same parameters for row `row` of an entry: the generator counter moved `row` on.
    #[must_use]
    pub const fn at_row(&self, row: u64) -> Self {
        let mut moved = *self;
        moved.position = self.position.wrapping_add(row);
        moved
    }

    /// **The row the pick definitions read** (ABI 71): `row` itself where there is no soft-cap,
    /// otherwise each element through [`tenta_numerics::tenta_soft_cap`].
    #[must_use]
    pub fn capped<'a>(&self, row: &'a [f32]) -> std::borrow::Cow<'a, [f32]> {
        if self.soft_cap.to_bits() == 0 {
            return std::borrow::Cow::Borrowed(row);
        }
        std::borrow::Cow::Owned(
            row.iter()
                .map(|&value| tenta_numerics::tenta_soft_cap(value, self.soft_cap))
                .collect(),
        )
    }

    /// **A record held to its rules**, on both sides of the boundary: a soft-cap of positive zero
    /// or a finite number above zero, a finite temperature above zero whose scale is finite, a
    /// nucleus mass in `(0, 1]`, a top-k bound no larger than `vocabulary`.
    pub fn admit(&self, vocabulary: u32) -> Result<(), SamplingParamsDefect> {
        if !(self.soft_cap.to_bits() == 0 || (self.soft_cap.is_finite() && self.soft_cap > 0.0)) {
            return Err(SamplingParamsDefect::SoftCap);
        }
        let scale = self.scale();
        if !(self.temperature.is_finite() && self.temperature > 0.0 && scale.is_finite()) {
            return Err(SamplingParamsDefect::Temperature);
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(SamplingParamsDefect::TopP);
        }
        if self.top_k > vocabulary {
            return Err(SamplingParamsDefect::TopK);
        }
        Ok(())
    }
}

/// **One sampled pick in place of a logits row (ABI 45, group 42, ADR-0013 amendment of
/// 2026-11-10).**
///
/// The token [`Self::of_row`] draws from the row the ordinary word would have answered, under the
/// entry's [`SamplingParamsRepr`]: the one definition of the device-side draw, which the fixture
/// answers with and every backend's record must equal bit for bit.
///
/// ```text
/// offset  width  field
/// 0       4      token        (u32::MAX: the row held a NaN, an infinity above every number, or no number)
/// 4       4      candidates   (elements of a weight above zero)
/// 8       4      draws        (the draw that was kept, from one; SAMPLED_DRAW_ROUNDS + 1: the peak, every draw refused)
/// 12      4      reserved     (zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct SampledPickRepr {
    pub token: u32,
    pub candidates: u32,
    pub draws: u32,
    /// Zero.
    pub reserved: u32,
}

/// **Which rule of [`SampledPickRepr::admit`] a record breaks.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampledPickDefect {
    /// The reserved word is not zero.
    Reserved,
    /// A token at or past the vocabulary that is not [`SampledPickRepr::NONE_TOKEN`].
    TokenPastVocabulary,
    /// [`SampledPickRepr::NONE_TOKEN`] beside a candidate or a draw, or a token beside none.
    NoneDisagrees,
    /// More candidates than the row has elements.
    CandidatesPastVocabulary,
    /// A draw count outside `1..=SAMPLED_DRAW_ROUNDS + 1` beside a token.
    Draws,
}

/// **The draws a sampled pick makes before it answers the peak** ([`SampledPickRepr::of_row`]).
pub const SAMPLED_DRAW_ROUNDS: u32 = 32;

/// **The width of the draw order** ([`SampledPickRepr::of_row`]): element `i` is drawn in the order
/// of `(i mod SAMPLED_DRAW_LANES, i div SAMPLED_DRAW_LANES)`, the order of one workgroup of this
/// many threads each walking its own strided elements.
pub const SAMPLED_DRAW_LANES: usize = 256;

/// The base-two exponent below which a weight is zero: `2^-31` of the peak's.
const SAMPLED_WEIGHT_FLOOR: f32 = -31.0;

/// **The five coefficients of `2^f` on `[0, 1)`**, `f32` bits, highest degree last: the weight's
/// polynomial `1 + f * (c1 + f * (c2 + f * (c3 + f * (c4 + f * c5))))`, evaluated as five fused
/// multiply-adds (relative error under `1.4e-7` on `[0, 1)`).
pub const SAMPLED_WEIGHT_POLYNOMIAL: [u32; 5] = [
    0x3f31_725d,
    0x3e75_edb4,
    0x3d64_8e33,
    0x3c13_bcbc,
    0x3af4_ba64,
];

/// **The integer weight of one element** ([`SampledPickRepr::of_row`]): `z = (value - peak) *
/// scale`, two `f32` operations rounded to nearest; zero where `z < -31` (and for negative
/// infinity); otherwise `n = floor(z)`, `f = z - n`, `q` the polynomial of
/// [`SAMPLED_WEIGHT_POLYNOMIAL`] at `f` by fused multiply-adds from the highest coefficient,
/// `1.0` the last addend, and the weight `q * 2^(31 + n)` truncated to an unsigned integer
/// (saturating). The peak weighs `2^31`. Every step is a correctly rounded IEEE operation, so the
/// card and the host compute the same bits.
#[must_use]
pub fn sampled_weight(value: f32, peak: f32, scale: f32) -> u32 {
    let z = (value - peak) * scale;
    // Below the floor, or not a number: no weight.
    if z.is_nan() || z < SAMPLED_WEIGHT_FLOOR {
        return 0;
    }
    let n = z.floor();
    let f = z - n;
    let [c1, c2, c3, c4, c5] = SAMPLED_WEIGHT_POLYNOMIAL.map(f32::from_bits);
    let q = c5
        .mul_add(f, c4)
        .mul_add(f, c3)
        .mul_add(f, c2)
        .mul_add(f, c1)
        .mul_add(f, 1.0);
    // `31 + n` is in `0..=31`, so `2^(31 + n)` is an exact power of two and the product is exact.
    let exponent = 31 + n as i32;
    let power = f32::from_bits(((127 + exponent) as u32) << 23);
    (q * power) as u32
}

/// `ceil(total * mass / 2^24)`, exactly, in sixty-four bit words: `total` is below `2^50`.
#[must_use]
pub const fn sampled_target(total: u64, mass: u32) -> u64 {
    let high = total >> 24;
    let low = total & (SAMPLED_MASS_ONE - 1);
    let mass = mass as u64;
    high * mass + (low * mass).div_ceil(SAMPLED_MASS_ONE)
}

impl SampledPickRepr {
    /// The token of a row that holds a `NaN`, positive infinity or no number above negative infinity.
    pub const NONE_TOKEN: u32 = u32::MAX;

    /// **The draw of `row` under `params`: the one definition of a sampled pick.**
    ///
    /// 0. Under a soft-cap (ABI 71) the row read below is [`SamplingParamsRepr::capped`]: every
    ///    element through [`tenta_numerics::tenta_soft_cap`], which keeps a `NaN` and both
    ///    infinities, so step 1 answers as it would on the raw row.
    /// 1. A row holding a `NaN` or positive infinity, or nothing above negative infinity, answers
    ///    [`Self::NONE_TOKEN`] with no candidate and no draw.
    /// 2. `peak` is the largest element; every element's weight is [`sampled_weight`] under
    ///    [`SamplingParamsRepr::scale`]; `total` their sum (an integer below `2^50`), `candidates`
    ///    the count of weights above zero.
    /// 3. **The ranking**: `i` comes before `j` when `x_i > x_j`, or `x_i == x_j` and `i < j`.
    ///    `before(e)` is the weight of every element ranked before `e`, `count(e)` their number.
    /// 4. **The nucleus** is every `e` with `before(e) < target` (`target = sampled_target(total,
    ///    mass)`) and, under a top-k bound `k`, `count(e) < k`: a prefix of the ranking.
    /// 5. **The draw**, round `r` from zero: the eligible elements are those ranked before the last
    ///    refused one (all of them in round zero), `m` their weight (`total`, then the refused
    ///    element's `before`); `u = (counter_draw(seed, r, position) * m) >> 64`; the token is the
    ///    first eligible element, in the draw order of [`SAMPLED_DRAW_LANES`], at which the running
    ///    weight passes `u`. It is kept when it is in the nucleus; otherwise everything ranked from it
    ///    on is out of the nucleus too, and the next round draws among those ranked before it.
    ///    A kept draw is distributed by weight over the nucleus.
    /// 6. After [`SAMPLED_DRAW_ROUNDS`] refused draws (or an eligible weight of zero) the answer is
    ///    the peak, the first element of the ranking, which is always in the nucleus.
    #[must_use]
    pub fn of_row(row: &[f32], params: &SamplingParamsRepr) -> Self {
        let capped = params.capped(row);
        let row = capped.as_ref();
        let none = Self {
            token: Self::NONE_TOKEN,
            candidates: 0,
            draws: 0,
            reserved: 0,
        };
        let mut peak = f32::NEG_INFINITY;
        let mut first = None;
        for (index, &value) in row.iter().enumerate() {
            if value.is_nan() || value == f32::INFINITY {
                return none;
            }
            if value > peak {
                peak = value;
                first = Some(index);
            }
        }
        let Some(first) = first else {
            return none;
        };
        let scale = params.scale();
        let weights: Vec<u32> = row
            .iter()
            .map(|&value| sampled_weight(value, peak, scale))
            .collect();
        let total: u64 = weights.iter().map(|&weight| u64::from(weight)).sum();
        let candidates = weights.iter().filter(|&&weight| weight > 0).count() as u32;
        let target = sampled_target(total, params.mass());
        let ranked_before = |i: usize, j: usize| match (row.get(i), row.get(j)) {
            (Some(x), Some(y)) => x > y || (x == y && i < j),
            _ => false,
        };
        let answer = |token: usize, draws: u32| Self {
            token: token as u32,
            candidates,
            draws,
            reserved: 0,
        };
        let lanes = SAMPLED_DRAW_LANES;
        let mut refused: Option<usize> = None;
        let mut eligible_weight = total;
        for round in 0..SAMPLED_DRAW_ROUNDS {
            if eligible_weight == 0 {
                break;
            }
            let bits = tenta_rng::counter_draw(params.seed, u64::from(round), params.position);
            let point = ((u128::from(bits) * u128::from(eligible_weight)) >> 64) as u64;
            let mut running = 0_u64;
            let mut drawn = None;
            'order: for lane in 0..lanes {
                for (index, weight) in weights.iter().enumerate().skip(lane).step_by(lanes) {
                    if refused.is_none_or(|last| ranked_before(index, last)) {
                        running += u64::from(*weight);
                        if running > point {
                            drawn = Some(index);
                            break 'order;
                        }
                    }
                }
            }
            let Some(drawn) = drawn else {
                break;
            };
            let (mut before, mut count) = (0_u64, 0_u32);
            for (index, &weight) in weights.iter().enumerate() {
                if ranked_before(index, drawn) {
                    before += u64::from(weight);
                    count += 1;
                }
            }
            if before < target && (params.top_k == 0 || count < params.top_k) {
                return answer(drawn, round + 1);
            }
            refused = Some(drawn);
            eligible_weight = before;
        }
        answer(first, SAMPLED_DRAW_ROUNDS + 1)
    }

    /// **A record's own admission against the row width it stands for**, on both sides of the
    /// boundary: a zero reserved word; a token below `vocabulary` or [`Self::NONE_TOKEN`];
    /// [`Self::NONE_TOKEN`] exactly when there is no candidate and no draw; no more candidates than
    /// `vocabulary`; a token's draws in `1..=SAMPLED_DRAW_ROUNDS + 1`.
    pub fn admit(&self, vocabulary: u32) -> Result<(), SampledPickDefect> {
        if self.reserved != 0 {
            return Err(SampledPickDefect::Reserved);
        }
        if self.token == Self::NONE_TOKEN {
            if self.candidates != 0 || self.draws != 0 {
                return Err(SampledPickDefect::NoneDisagrees);
            }
            return Ok(());
        }
        if self.token >= vocabulary {
            return Err(SampledPickDefect::TokenPastVocabulary);
        }
        if self.candidates == 0 {
            return Err(SampledPickDefect::NoneDisagrees);
        }
        if self.candidates > vocabulary {
            return Err(SampledPickDefect::CandidatesPastVocabulary);
        }
        if !(1..=SAMPLED_DRAW_ROUNDS + 1).contains(&self.draws) {
            return Err(SampledPickDefect::Draws);
        }
        Ok(())
    }
}

/// **The candidates a drafter's proposal row carries** (ABI 46, group 42): its sixteen candidates.
pub const DRAFT_PROPOSAL_LANES: usize = 16;

/// **The purpose word of the generator's stream** (ABI 46): `counter_draw(seed, purpose + round,
/// counter)`. The plain draw of [`SampledPickRepr::of_row`] is purpose zero (its rounds `0..32`);
/// a drafter's proposal, the acceptance test and the residual draw each take their own, so no draw
/// reads another's bits.
pub const SPECULATIVE_PURPOSE_DRAFT: u64 = 1 << 32;
/// The acceptance test's purpose ([`SpeculativePickRepr::of_row`]).
pub const SPECULATIVE_PURPOSE_ACCEPT: u64 = 2 << 32;
/// The residual draw's purpose ([`SpeculativePickRepr::of_row`]).
pub const SPECULATIVE_PURPOSE_RESIDUAL: u64 = 3 << 32;

/// **One proposal row of a sampled draft (ABI 46, group 42, ADR-0013 amendment of 2026-11-10 on
/// speculative sampling).**
///
/// What a drafter answers for one proposal: its candidates and the drafter's score of each (the
/// value its argmax would maximise), and the token drawn among them under the request's
/// [`SamplingParamsRepr`] ([`Self::drawn`]). The same record is what the verify word judges the
/// proposal by: the drafter's distribution `p_d` is [`Self::weights`] of these scores.
///
/// ```text
/// offset  width  field
/// 0       4      token     (the proposal: one of the candidates)
/// 4       4      count     (candidates, 1..=16)
/// 8       64     ids       (the candidates' token ids, distinct; past `count` zero)
/// 72      64     scores    (f32, the drafter's score of each; past `count` zero)
/// ```
///
/// A proposal that is not the drafter's draw (prompt lookup) is one candidate of score zero: the
/// point mass on its token.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[repr(C)]
pub struct DraftProposalRepr {
    pub token: u32,
    pub count: u32,
    pub ids: [u32; DRAFT_PROPOSAL_LANES],
    pub scores: [f32; DRAFT_PROPOSAL_LANES],
}

/// **Which rule of [`DraftProposalRepr::admit`] a record breaks.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftProposalDefect {
    /// A count outside `1..=16`.
    Count,
    /// A candidate at or past the vocabulary, two equal candidates, or a word past the count
    /// that is not zero.
    Candidates,
    /// A score that is `NaN` or positive infinity, or no score above negative infinity.
    Scores,
    /// A token that is not the draw of the candidates under the parameters ([`Self::drawn`]).
    Token,
}

/// `(a * b * c) >> 64` exactly, for `a` below `2^64`, `b` below `2^32` and `c` below `2^64`.
const fn product_shifted(a: u64, b: u32, c: u64) -> u128 {
    let first = a as u128 * b as u128;
    let (high, low) = (first >> 64, first & (u64::MAX as u128));
    high * c as u128 + ((low * c as u128) >> 64)
}

/// `(bits * value) >> 64` exactly, for a sixty-four bit draw and a sum below `2^128`.
const fn scaled_point(bits: u64, value: u128) -> u128 {
    let (high, low) = (value >> 64, value & (u64::MAX as u128));
    bits as u128 * high + ((bits as u128 * low) >> 64)
}

/// **The nucleus over a ranked set of weights** (the rule of [`SampledPickRepr::of_row`] step 4):
/// `ranking` the elements in rank order, each with its weight; answers each one's weight inside
/// the nucleus (zero outside) by its place in `ranking`, and their sum.
fn nucleus_of(ranked: &[u32], total: u64, params: &SamplingParamsRepr) -> (Vec<u32>, u64) {
    let target = sampled_target(total, params.mass());
    let mut before = 0_u64;
    let mut kept = Vec::with_capacity(ranked.len());
    let mut sum = 0_u64;
    for (count, &weight) in ranked.iter().enumerate() {
        let inside =
            before < target && (params.top_k == 0 || (count as u64) < u64::from(params.top_k));
        let held = if inside { weight } else { 0 };
        kept.push(held);
        sum += u64::from(held);
        before += u64::from(weight);
    }
    (kept, sum)
}

/// **The ranking of `values` and their weights inside the nucleus** (the rule of
/// [`SampledPickRepr::of_row`] steps 2 to 4 over a list): `None` for a list holding a `NaN` or
/// positive infinity or nothing above negative infinity; otherwise each element's weight inside the
/// nucleus (zero outside it, and for an element of no weight) by its place in `values`, their sum,
/// and the count of weights above zero. The ranking puts the larger value first, the earlier
/// element among equals.
fn nucleus_weights(values: &[f32], params: &SamplingParamsRepr) -> Option<(Vec<u32>, u64, u32)> {
    if values
        .iter()
        .any(|value| value.is_nan() || *value == f32::INFINITY)
    {
        return None;
    }
    let peak = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if peak == f32::NEG_INFINITY {
        return None;
    }
    let scale = params.scale();
    let weights: Vec<u32> = values
        .iter()
        .map(|&value| sampled_weight(value, peak, scale))
        .collect();
    let total: u64 = weights.iter().map(|&weight| u64::from(weight)).sum();
    let candidates = weights.iter().filter(|&&weight| weight > 0).count() as u32;
    // the ranking of every weighted element (an unweighted one is outside every nucleus)
    let mut order: Vec<(f32, usize, u32)> = values
        .iter()
        .zip(&weights)
        .enumerate()
        .filter(|(_, (_, weight))| **weight > 0)
        .map(|(index, (value, weight))| (*value, index, *weight))
        .collect();
    let ranking = |a: &(f32, usize, u32), b: &(f32, usize, u32)| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    };
    // **Under a top-k bound only the first `k` of the ranking can be in the nucleus**: they are
    // selected, then ranked, and every element after them is outside it (the same answer as
    // ranking the whole row, in linear time)
    let bound = params.top_k as usize;
    if bound > 0 && bound < order.len() {
        order.select_nth_unstable_by(bound - 1, ranking);
        order.truncate(bound);
    }
    order.sort_by(ranking);
    let ranked: Vec<u32> = order.iter().map(|(_, _, weight)| *weight).collect();
    let (kept, sum) = nucleus_of(&ranked, total, params);
    let mut inside = vec![0_u32; values.len()];
    for ((_, index, _), held) in order.iter().zip(kept) {
        if let Some(slot) = inside.get_mut(*index) {
            *slot = held;
        }
    }
    Some((inside, sum, candidates))
}

impl DraftProposalRepr {
    /// The candidates the record carries, as ids and scores.
    fn lanes(&self) -> (&[u32], &[f32]) {
        let lanes = (self.count as usize).min(DRAFT_PROPOSAL_LANES);
        (
            self.ids.get(..lanes).unwrap_or_default(),
            self.scores.get(..lanes).unwrap_or_default(),
        )
    }

    /// **The drafter's distribution over its candidates, `p_d = V / M_d`**: the transform of
    /// [`SampledPickRepr::of_row`] applied to the candidates' scores — every score's weight
    /// [`sampled_weight`] under the parameters' scale below the largest score, the ranking (the
    /// larger score first, the lower lane among equals), and the nucleus of the parameters' mass
    /// and top-k bound as a prefix of that ranking; `V` a lane's weight inside the nucleus (zero
    /// outside it), `M_d` their sum. `None` for a record whose scores hold a `NaN`, positive
    /// infinity or nothing above negative infinity.
    #[must_use]
    pub fn weights(&self, params: &SamplingParamsRepr) -> Option<(Vec<u32>, u64)> {
        let (_, scores) = self.lanes();
        nucleus_weights(scores, params).map(|(weights, sum, _)| (weights, sum))
    }

    /// **The lane the record's draw takes**: `u = (counter_draw(seed, SPECULATIVE_PURPOSE_DRAFT,
    /// position) * M_d) >> 64`, and the first lane, in lane order, at which the running sum of `V`
    /// passes `u`. `None` where [`Self::weights`] is.
    #[must_use]
    pub fn drawn_lane(&self, params: &SamplingParamsRepr) -> Option<usize> {
        let (weights, sum) = self.weights(params)?;
        let bits = tenta_rng::counter_draw(params.seed, SPECULATIVE_PURPOSE_DRAFT, params.position);
        let point = ((u128::from(bits) * u128::from(sum)) >> 64) as u64;
        let mut running = 0_u64;
        weights.iter().position(|&weight| {
            running += u64::from(weight);
            running > point
        })
    }

    /// **A proposal row drawn from its candidates**: the record of `ids` and `scores` (at most
    /// sixteen, as many of each) whose token is [`Self::drawn_lane`]'s candidate under `params`
    /// (the counter of the proposal's own position). `None` for candidates [`Self::weights`]
    /// refuses.
    #[must_use]
    pub fn drawn(ids: &[u32], scores: &[f32], params: &SamplingParamsRepr) -> Option<Self> {
        let mut record = Self::default();
        let mut lanes = 0;
        for ((slot, score), (id, value)) in record
            .ids
            .iter_mut()
            .zip(record.scores.iter_mut())
            .zip(ids.iter().zip(scores))
        {
            *slot = *id;
            *score = *value;
            lanes += 1;
        }
        record.count = lanes;
        let lane = record.drawn_lane(params)?;
        record.token = *record.ids.get(lane)?;
        Some(record)
    }

    /// **A proposal that is not a draw**: the point mass on `token` (one candidate of score zero),
    /// what prompt lookup's proposals are judged as.
    #[must_use]
    pub fn point(token: u32) -> Self {
        let mut record = Self {
            token,
            count: 1,
            ..Self::default()
        };
        record.ids[0] = token;
        record
    }

    /// **The lane of the record's token and the drafter's weights**: what the acceptance test
    /// reads. `None` for a record whose token is not a candidate or whose scores
    /// [`Self::weights`] refuses.
    fn token_lane(&self, params: &SamplingParamsRepr) -> Option<(usize, Vec<u32>, u64)> {
        let (ids, _) = self.lanes();
        let lane = ids.iter().position(|&id| id == self.token)?;
        let (weights, sum) = self.weights(params)?;
        Some((lane, weights, sum))
    }

    /// **A record held to its rules**, on both sides of the boundary: `count` in `1..=16`; the
    /// candidates distinct and below `vocabulary`, every word past the count zero; a score of
    /// every candidate that is not `NaN` or positive infinity, one above negative infinity; and the
    /// token one of the candidates whose weight is above zero — the draw [`Self::drawn_lane`]
    /// answers when `drawn` is set (a drafter's answer), any such candidate otherwise (a proposal
    /// a verify word is handed, whose draw counter it does not know).
    pub fn admit(
        &self,
        vocabulary: u32,
        params: &SamplingParamsRepr,
        drawn: bool,
    ) -> Result<(), DraftProposalDefect> {
        let lanes = self.count as usize;
        if !(1..=DRAFT_PROPOSAL_LANES).contains(&lanes) {
            return Err(DraftProposalDefect::Count);
        }
        let (ids, _) = self.lanes();
        if ids.iter().any(|&id| id >= vocabulary)
            || ids
                .iter()
                .enumerate()
                .any(|(lane, id)| ids.iter().take(lane).any(|earlier| earlier == id))
            || self.ids.iter().skip(lanes).any(|&id| id != 0)
            || self.scores.iter().skip(lanes).any(|s| s.to_bits() != 0)
        {
            return Err(DraftProposalDefect::Candidates);
        }
        let Some((weights, _)) = self.weights(params) else {
            return Err(DraftProposalDefect::Scores);
        };
        let Some(lane) = ids.iter().position(|&id| id == self.token) else {
            return Err(DraftProposalDefect::Token);
        };
        if weights.get(lane).is_none_or(|&weight| weight == 0)
            || (drawn && self.drawn_lane(params) != Some(lane))
        {
            return Err(DraftProposalDefect::Token);
        }
        Ok(())
    }
}

/// **A speculative pick's verdict** ([`SpeculativePickRepr::verdict`]): the draft token was kept.
pub const SPECULATIVE_KEPT: u32 = 0;
/// The draft token was refused, and the token is the residual's draw.
pub const SPECULATIVE_RESIDUAL: u32 = 1;
/// A row with no draft token after it (a run's last row): the token is the plain draw,
/// [`SampledPickRepr::of_row`]'s.
pub const SPECULATIVE_DRAWN: u32 = 2;

/// **One row of a speculative verify run (ABI 46, group 42, ADR-0013 amendment of 2026-11-10 on
/// speculative sampling)**: rejection sampling of a draft token against the target's row.
///
/// ```text
/// offset  width  field
/// 0       4      token       (u32::MAX: the row held a NaN, an infinity above every number, or no number)
/// 4       4      verdict     (0 the draft token kept, 1 the residual's draw, 2 the plain draw; u32::MAX with no token)
/// 8       4      candidates  (elements of a weight above zero, as SampledPickRepr counts them)
/// 12      4      reserved    (zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct SpeculativePickRepr {
    pub token: u32,
    pub verdict: u32,
    pub candidates: u32,
    /// Zero.
    pub reserved: u32,
}

/// **Which rule of [`SpeculativePickRepr::admit`] a record breaks.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativePickDefect {
    /// The reserved word is not zero.
    Reserved,
    /// A token at or past the vocabulary that is not [`SampledPickRepr::NONE_TOKEN`].
    TokenPastVocabulary,
    /// No token beside a verdict or a candidate, a token beside none, or a verdict past two.
    NoneDisagrees,
    /// More candidates than the row has elements.
    CandidatesPastVocabulary,
    /// A kept verdict whose token is not the draft token, or a residual one whose token is.
    Verdict,
}

/// **The target's distribution `p_t = W_t / M_t`** of [`SampledPickRepr::of_row`]: every
/// element's weight inside the nucleus (zero outside it), `M_t` their sum and the count of weights
/// above zero, read under the soft-cap as the draw reads it. `None` for a row the definition
/// answers no token for.
fn target_weights(row: &[f32], params: &SamplingParamsRepr) -> Option<(Vec<u32>, u64, u32)> {
    nucleus_weights(&params.capped(row), params)
}

/// **The acceptance a judged row offers each scheme** (a diagnostic, `--diagnostics spec-accept`):
/// for `row` under `params` and the drafter's `proposal`, `(rejection, equality, outside)` —
/// `sum min(p_t, p_d)`, the chance rejection sampling keeps a proposal drawn from the sixteen
/// candidates; `p_t` of the candidates' first largest score, the chance the walk before ABI 46 kept
/// the drafter's argmax; and the target's mass off the candidates, which no drafter distribution over
/// them can propose (a bound on what a full-vocabulary `p_d` could add). `None` for a row or a
/// record the definitions refuse.
#[must_use]
pub fn speculative_acceptance(
    row: &[f32],
    params: &SamplingParamsRepr,
    proposal: &DraftProposalRepr,
) -> Option<(f64, f64, f64)> {
    let (target, held, _) = target_weights(row, params)?;
    let (weights, sum) = proposal.weights(params)?;
    let (ids, scores) = proposal.lanes();
    let held = held as f64;
    let p_t = |id: u32| {
        target
            .get(id as usize)
            .map_or(0.0, |w| f64::from(*w) / held)
    };
    let rejection = ids
        .iter()
        .zip(&weights)
        .map(|(id, w)| p_t(*id).min(f64::from(*w) / sum as f64))
        .sum();
    let mut best: Option<(f32, u32)> = None;
    for (score, id) in scores.iter().zip(ids) {
        if best.is_none_or(|(top, _)| *score > top) {
            best = Some((*score, *id));
        }
    }
    let equality = best.map_or(0.0, |(_, id)| p_t(id));
    let inside: f64 = ids.iter().map(|id| p_t(*id)).sum();
    Some((rejection, equality, (1.0 - inside).max(0.0)))
}

/// **The rejection acceptance a judged row would offer were the drafter's scores scaled** (a
/// diagnostic beside [`speculative_acceptance`]): for each factor `f` of `factors`,
/// `sum min(p_t, p_d(f))`, `p_d(f)` the transform of [`DraftProposalRepr::weights`] over the
/// candidates' scores times `f`. A drafter whose scores are logits times a constant `k` offers its
/// best acceptance near `f = 1 / k`. `None` for a row or a record the definitions refuse.
#[must_use]
pub fn speculative_acceptance_scaled(
    row: &[f32],
    params: &SamplingParamsRepr,
    proposal: &DraftProposalRepr,
    factors: &[f32],
) -> Option<Vec<f64>> {
    let (target, held, _) = target_weights(row, params)?;
    let held = held as f64;
    let (ids, scores) = proposal.lanes();
    factors
        .iter()
        .map(|factor| {
            let scaled: Vec<f32> = scores.iter().map(|score| score * factor).collect();
            let (weights, sum, _) = nucleus_weights(&scaled, params)?;
            Some(
                ids.iter()
                    .zip(&weights)
                    .map(|(id, w)| {
                        let p_t = target
                            .get(*id as usize)
                            .map_or(0.0, |t| f64::from(*t) / held);
                        p_t.min(f64::from(*w) / sum as f64)
                    })
                    .sum(),
            )
        })
        .collect()
}

impl SpeculativePickRepr {
    /// **The speculative pick of `row` under `params`, judging `proposal`: the one definition.**
    ///
    /// The row's distribution is `p_t = W_t / M_t`, [`SampledPickRepr::of_row`]'s: its weights
    /// inside the nucleus. A row with no draft token after it (`proposal` `None`) answers that
    /// definition's own draw ([`SPECULATIVE_DRAWN`]). Otherwise, with `p_d = V / M_d` the
    /// proposal's [`DraftProposalRepr::weights`] (`V` zero off its candidates) and `x` its token:
    ///
    /// 1. **Acceptance**: `u = counter_draw(seed, SPECULATIVE_PURPOSE_ACCEPT, position)`; `x` is
    ///    kept when `u * V(x) * M_t < W_t(x) * M_d * 2^64`, an exact integer comparison: with
    ///    probability `min(1, p_t(x) / p_d(x))`.
    /// 2. **Residual**: otherwise `R(y) = max(0, W_t(y) * M_d - V(y) * M_t)` and the token is the
    ///    first element in the draw order of [`SAMPLED_DRAW_LANES`] at which the running sum of
    ///    `R` passes `(counter_draw(seed, SPECULATIVE_PURPOSE_RESIDUAL, position) * S) >> 64`, `S`
    ///    the sum of `R` (positive whenever `x` is refused, and below `2^128`).
    ///
    /// With a point proposal at `x`, `V(x) = M_d > 0`. Cancelling that factor in step 1 keeps
    /// `x` exactly when `(u * M_t) >> 64 < W_t(x)`. In step 2 the weight of `x` becomes zero.
    /// All other weights have the common factor `M_d`. For integer prefixes `p`, comparing
    /// `p * M_d > floor(u * S * M_d / 2^64)` is equivalent to `p > floor(u * S / 2^64)`.
    /// Here `S` is the sum with `x` omitted. A card may therefore draw over the original
    /// target weights with only `x` removed, using the same counter purpose and lane order.
    /// The target weights in both steps are those **after** the nucleus cut.
    ///
    /// A token so answered is distributed exactly as `p_t` whatever `p_d` is (to the `2^-64` of
    /// the draws); only how often `x` is kept depends on the drafter. A proposal whose token is not
    /// one of its weighted candidates, or past the row, is judged as no proposal (the plain draw).
    #[must_use]
    pub fn of_row(
        row: &[f32],
        params: &SamplingParamsRepr,
        proposal: Option<&DraftProposalRepr>,
    ) -> Self {
        let none = Self {
            token: SampledPickRepr::NONE_TOKEN,
            verdict: u32::MAX,
            candidates: 0,
            reserved: 0,
        };
        let plain = || {
            let drawn = SampledPickRepr::of_row(row, params);
            if drawn.token == SampledPickRepr::NONE_TOKEN {
                return none;
            }
            Self {
                token: drawn.token,
                verdict: SPECULATIVE_DRAWN,
                candidates: drawn.candidates,
                reserved: 0,
            }
        };
        let Some(proposal) = proposal else {
            return plain();
        };
        let Some((target, held, candidates)) = target_weights(row, params) else {
            return none;
        };
        let x = proposal.token as usize;
        let drafted = proposal
            .token_lane(params)
            .and_then(|(lane, weights, sum)| Some((*weights.get(lane)?, weights, sum)))
            .filter(|(weight, _, _)| *weight > 0);
        let (Some((draft_weight, weights, sum)), Some(&target_weight)) = (drafted, target.get(x))
        else {
            return plain();
        };
        let answer = |token: usize, verdict: u32| Self {
            token: token as u32,
            verdict,
            candidates,
            reserved: 0,
        };
        let bits =
            tenta_rng::counter_draw(params.seed, SPECULATIVE_PURPOSE_ACCEPT, params.position);
        if product_shifted(bits, draft_weight, held) < u128::from(target_weight) * u128::from(sum) {
            return answer(x, SPECULATIVE_KEPT);
        }
        let (ids, _) = proposal.lanes();
        let residual = |index: usize, weight: u32| -> u128 {
            let drafter = ids
                .iter()
                .zip(&weights)
                .find(|(id, _)| **id as usize == index)
                .map_or(0, |(_, weight)| *weight);
            (u128::from(weight) * u128::from(sum))
                .saturating_sub(u128::from(drafter) * u128::from(held))
        };
        let total: u128 = target
            .iter()
            .enumerate()
            .filter(|(_, weight)| **weight > 0)
            .map(|(index, weight)| residual(index, *weight))
            .sum();
        if total == 0 {
            return plain();
        }
        let bits =
            tenta_rng::counter_draw(params.seed, SPECULATIVE_PURPOSE_RESIDUAL, params.position);
        let point = scaled_point(bits, total);
        let mut running = 0_u128;
        for lane in 0..SAMPLED_DRAW_LANES {
            for (index, weight) in target
                .iter()
                .enumerate()
                .skip(lane)
                .step_by(SAMPLED_DRAW_LANES)
            {
                if *weight == 0 {
                    continue;
                }
                running += residual(index, *weight);
                if running > point {
                    return answer(index, SPECULATIVE_RESIDUAL);
                }
            }
        }
        plain()
    }

    /// **A record's own admission against the row width it stands for and the draft token it
    /// judged** (`None` for a run's last row), on both sides of the boundary: a zero reserved
    /// word; a token below `vocabulary` or [`SampledPickRepr::NONE_TOKEN`], the latter exactly
    /// with no candidate and verdict `u32::MAX`; no more candidates than `vocabulary`; a verdict of
    /// [`SPECULATIVE_DRAWN`] exactly on a row with no draft token, [`SPECULATIVE_KEPT`] only with
    /// the draft token and [`SPECULATIVE_RESIDUAL`] only with another.
    pub fn admit(&self, vocabulary: u32, draft: Option<u32>) -> Result<(), SpeculativePickDefect> {
        if self.reserved != 0 {
            return Err(SpeculativePickDefect::Reserved);
        }
        if self.token == SampledPickRepr::NONE_TOKEN {
            if self.candidates != 0 || self.verdict != u32::MAX {
                return Err(SpeculativePickDefect::NoneDisagrees);
            }
            return Ok(());
        }
        if self.token >= vocabulary {
            return Err(SpeculativePickDefect::TokenPastVocabulary);
        }
        if self.candidates == 0 || self.verdict > SPECULATIVE_DRAWN {
            return Err(SpeculativePickDefect::NoneDisagrees);
        }
        if self.candidates > vocabulary {
            return Err(SpeculativePickDefect::CandidatesPastVocabulary);
        }
        let holds = match (self.verdict, draft) {
            (SPECULATIVE_KEPT, Some(token)) => self.token == token,
            (SPECULATIVE_RESIDUAL, Some(token)) => self.token != token,
            // a proposal the drafter could not have drawn is judged as no proposal
            (SPECULATIVE_DRAWN, _) => true,
            _ => false,
        };
        if holds {
            Ok(())
        } else {
            Err(SpeculativePickDefect::Verdict)
        }
    }
}

#[cfg(test)]
mod speculative_pick_tests {
    use super::{
        DRAFT_PROPOSAL_LANES, DraftProposalDefect, DraftProposalRepr, SPECULATIVE_DRAWN,
        SPECULATIVE_KEPT, SPECULATIVE_RESIDUAL, SampledPickRepr, SamplingParamsRepr,
        SpeculativePickDefect, SpeculativePickRepr, speculative_acceptance,
        speculative_acceptance_scaled, target_weights,
    };

    fn params(temperature: f32, top_p: f32, top_k: u32, seed: u64) -> SamplingParamsRepr {
        SamplingParamsRepr {
            temperature,
            top_p,
            top_k,
            soft_cap: 0.0,
            seed,
            position: 7,
        }
    }

    /// A small model-shaped row: a few large values over a tail.
    fn row(width: usize) -> Vec<f32> {
        (0..width)
            .map(|i| match i {
                3 => 4.0,
                9 => 3.6,
                14 => 3.1,
                20 => 2.9,
                27 => 2.2,
                _ => ((i * 37 % 11) as f32) * 0.1 - 1.0,
            })
            .collect()
    }

    /// **Mutation.** Keep x in the residual, change either counter's purpose, sum the
    /// residual in vocabulary order or reduce its precision. At least one answer moves.
    #[test]
    fn a_point_judgment_needs_only_the_targets_integer_weights() {
        use super::{
            SAMPLED_DRAW_LANES, SPECULATIVE_PURPOSE_ACCEPT, SPECULATIVE_PURPOSE_RESIDUAL,
            product_shifted, scaled_point,
        };
        let draw = |bits: u64, mass: u64| ((u128::from(bits) * u128::from(mass)) >> 64) as u64;
        let check = |values: &[f32], x: usize, p: SamplingParamsRepr| {
            let (mut w, held, candidates) = target_weights(values, &p).expect("valid target");
            let weight = u64::from(w[x]);
            let residual = held - weight;
            let point = DraftProposalRepr::point(x as u32);
            let (_, factor) = point.weights(&p).expect("a point");
            let accept = tenta_rng::counter_draw(p.seed, SPECULATIVE_PURPOSE_ACCEPT, p.position);
            let bits = tenta_rng::counter_draw(p.seed, SPECULATIVE_PURPOSE_RESIDUAL, p.position);
            // Check both end points directly, even when the counters do not hit them.
            for u in [0, 1, accept, bits, u64::MAX - 1, u64::MAX] {
                assert_eq!(
                    draw(u, held) < weight,
                    product_shifted(u, factor as u32, held)
                        < u128::from(weight) * u128::from(factor),
                );
                assert_eq!(
                    u128::from(draw(u, residual)),
                    scaled_point(u, u128::from(residual) * u128::from(factor)) / u128::from(factor),
                );
            }
            w[x] = 0;
            let (token, verdict) = if draw(accept, held) < weight {
                (x, SPECULATIVE_KEPT)
            } else {
                assert_ne!(residual, 0);
                let limit = draw(bits, residual);
                let mut sum = 0_u64;
                let id = (0..SAMPLED_DRAW_LANES)
                    .flat_map(|lane| (lane..w.len()).step_by(SAMPLED_DRAW_LANES))
                    .find(|&index| {
                        sum += u64::from(w[index]);
                        sum > limit
                    })
                    .expect("a refused point leaves a positive residual");
                (id, SPECULATIVE_RESIDUAL)
            };
            assert_eq!(
                SpeculativePickRepr::of_row(values, &p, Some(&point)),
                SpeculativePickRepr {
                    token: token as u32,
                    verdict,
                    candidates,
                    reserved: 0
                }
            );
        };
        let unrestricted = params(0.7, 1.0, 0, u64::MAX);
        // 2^49 total, the largest for Nano. The next cases have no mass at x or only x.
        check(&vec![0.0; 262_144], 131_072, unrestricted);
        check(&[0.0, f32::NEG_INFINITY], 1, unrestricted);
        check(&[0.0, f32::NEG_INFINITY], 0, unrestricted);
        for seed in 0..96 {
            let values = row(257 + (seed * 31 % 781) as usize);
            for (top_p, top_k) in [(1.0, 0), (0.95, 0), (0.4, 3)] {
                let p = params(0.25 + (seed % 7) as f32 * 0.25, top_p, top_k, seed);
                check(
                    &values,
                    [3, 9, 14, 256, values.len() - 1][seed as usize % 5],
                    p,
                );
            }
        }
    }

    /// The drafter's view of the row: other scores over sixteen candidates (some of the target's
    /// nucleus missing, some tail tokens present).
    fn proposal_scores() -> (Vec<u32>, Vec<f32>) {
        let ids: Vec<u32> = vec![3, 9, 20, 27, 30, 1, 2, 5, 6, 7, 8, 10, 11, 12, 13, 15];
        let scores: Vec<f32> = vec![
            3.0, 3.9, 2.5, 2.8, 2.6, 0.1, -0.5, -0.2, 0.0, 0.3, -1.0, -0.7, 0.2, -0.3, -0.4, -0.9,
        ];
        (ids, scores)
    }

    /// **The drafter's weights are the row transform over its candidates**: the largest score
    /// weighs `2^31`, a top-k of three keeps three lanes, a point proposal is its token alone, and
    /// its draw is lane zero at every counter.
    #[test]
    fn the_drafter_weights_are_the_transform_of_its_scores() {
        let (ids, scores) = proposal_scores();
        let record =
            DraftProposalRepr::drawn(&ids, &scores, &params(1.0, 1.0, 0, 1)).expect("a record");
        let (weights, sum) = record.weights(&params(1.0, 1.0, 0, 1)).expect("weights");
        assert_eq!(weights[1], 1 << 31, "the largest score weighs 2^31");
        assert_eq!(sum, weights.iter().map(|&w| u64::from(w)).sum::<u64>());
        let (bounded, _) = record.weights(&params(1.0, 1.0, 3, 1)).expect("weights");
        assert_eq!(bounded.iter().filter(|&&w| w > 0).count(), 3);
        assert!(
            bounded[1] > 0 && bounded[0] > 0 && bounded[3] > 0,
            "{bounded:?}"
        );
        let point = DraftProposalRepr::point(42);
        for seed in 0..64 {
            assert_eq!(point.drawn_lane(&params(0.7, 0.8, 20, seed)), Some(0));
        }
        assert_eq!(
            point.weights(&params(0.7, 0.8, 20, 0)).map(|w| w.1),
            Some(1 << 31)
        );
    }

    /// **The scaled acceptance prices the same proposal with its scores times each factor**: at a
    /// factor of one it is [`speculative_acceptance`]'s rejection figure, and the drafter whose scores
    /// are the target's values times eight offers its best acceptance at an eighth (where it is the
    /// target over its candidates).
    ///
    /// **Mutation caught:** the factor applied to the target's row instead of the scores.
    #[test]
    fn the_scaled_acceptance_finds_where_a_drafter_is_calibrated() {
        let row = row(16);
        let ids: Vec<u32> = (0..16).collect();
        let p = params(1.0, 0.95, 0, 3);
        let sharp: Vec<f32> = row.iter().map(|value| value * 8.0).collect();
        let proposal = DraftProposalRepr::drawn(&ids, &sharp, &p).expect("a record");
        let factors = [0.0625, 0.125, 0.25, 1.0];
        let scaled = speculative_acceptance_scaled(&row, &p, &proposal, &factors).expect("priced");
        let (rejection, _, _) = speculative_acceptance(&row, &p, &proposal).expect("priced");
        assert!(
            (scaled[3] - rejection).abs() < 1e-12,
            "{scaled:?} {rejection}"
        );
        assert!((scaled[1] - 1.0).abs() < 1e-6, "{scaled:?}");
        assert!(
            scaled[1] > scaled[0] && scaled[1] > scaled[2] && scaled[2] > scaled[3],
            "{scaled:?}"
        );
    }

    /// **A drafter whose distribution is the target's is always kept**: the candidates are the
    /// whole row and their scores its values, so `V = W_t` and `M_d = M_t` and the test
    /// `u V M_t < W_t M_d 2^64` holds at every draw.
    #[test]
    fn a_drafter_that_is_the_target_is_always_kept() {
        let row = row(16);
        let ids: Vec<u32> = (0..16).collect();
        for seed in 0..500 {
            let p = params(0.9, 0.95, 0, seed);
            let proposal = DraftProposalRepr::drawn(&ids, &row, &p).expect("a record");
            let pick = SpeculativePickRepr::of_row(&row, &p, Some(&proposal));
            assert_eq!(pick.verdict, SPECULATIVE_KEPT, "seed {seed}");
            assert_eq!(pick.token, proposal.token);
            assert_eq!(pick.admit(16, Some(proposal.token)), Ok(()));
        }
    }

    /// **The tokens answered are distributed as the target's own draw** (`p_t = W_t / M_t`)
    /// whatever the drafter proposes, and the drafter's tokens are kept as often as
    /// `sum min(p_t, p_d)` says: 200,000 seeds a parameter set, the histogram against `p_t` within
    /// four standard deviations a token and the acceptance within 0.01. A refused token never comes
    /// back as the residual's draw.
    ///
    /// **Mutation.** Draw the residual from `W_t` instead of `max(0, W_t M_d - V M_t)`: the drafter's
    /// favourite tokens come out too often and the histogram fails.
    #[test]
    fn the_answered_tokens_are_distributed_as_the_target() {
        let row = row(40);
        let (ids, scores) = proposal_scores();
        for (temperature, top_p, top_k) in
            [(1.0_f32, 0.95_f32, 0_u32), (0.7, 0.8, 20), (1.3, 1.0, 4)]
        {
            let base = params(temperature, top_p, top_k, 0);
            let (target, held, _) = target_weights(&row, &base).expect("a row");
            let probe = DraftProposalRepr::drawn(&ids, &scores, &base).expect("a record");
            let (draft, sum, _) = probe
                .weights(&base)
                .map(|(w, s)| (w, s, 0))
                .expect("weights");
            let expected_accept: f64 = (0..row.len())
                .map(|token| {
                    let pt = f64::from(target[token]) / held as f64;
                    let pd = ids
                        .iter()
                        .position(|&id| id as usize == token)
                        .map_or(0.0, |lane| f64::from(draft[lane]) / sum as f64);
                    pt.min(pd)
                })
                .sum();
            let draws = 200_000_u64;
            let mut counts = vec![0_u64; row.len()];
            let mut kept = 0_u64;
            for seed in 0..draws {
                let p = SamplingParamsRepr { seed, ..base };
                let proposal = DraftProposalRepr::drawn(&ids, &scores, &p).expect("a record");
                let pick = SpeculativePickRepr::of_row(&row, &p, Some(&proposal));
                assert_eq!(pick.admit(40, Some(proposal.token)), Ok(()));
                match pick.verdict {
                    SPECULATIVE_KEPT => kept += 1,
                    SPECULATIVE_RESIDUAL => assert_ne!(pick.token, proposal.token),
                    other => panic!("verdict {other}"),
                }
                counts[pick.token as usize] += 1;
            }
            for (token, &count) in counts.iter().enumerate() {
                let p = f64::from(target[token]) / held as f64;
                let mean = p * draws as f64;
                let deviation = (draws as f64 * p * (1.0 - p)).sqrt().max(1.0);
                assert!(
                    (count as f64 - mean).abs() <= 4.0 * deviation + 1.0,
                    "T={temperature} p={top_p} k={top_k}: token {token} drawn {count}, expected {mean:.1}"
                );
            }
            let rate = kept as f64 / draws as f64;
            assert!(
                (rate - expected_accept).abs() < 0.01,
                "T={temperature}: kept {rate:.4}, expected {expected_accept:.4}"
            );
        }
    }

    /// **A point proposal is kept with the target's own probability of its token** and refused
    /// into the rest of the nucleus, and a run's last row is the plain draw.
    #[test]
    fn a_point_proposal_is_kept_as_often_as_the_target_draws_it() {
        let row = row(40);
        let base = params(1.0, 1.0, 0, 0);
        let (target, held, _) = target_weights(&row, &base).expect("a row");
        let draws = 100_000_u64;
        let kept = (0..draws)
            .filter(|&seed| {
                let p = SamplingParamsRepr { seed, ..base };
                SpeculativePickRepr::of_row(&row, &p, Some(&DraftProposalRepr::point(9))).verdict
                    == SPECULATIVE_KEPT
            })
            .count();
        let expected = f64::from(target[9]) / held as f64;
        assert!((kept as f64 / draws as f64 - expected).abs() < 0.01);
        let last = SpeculativePickRepr::of_row(&row, &base, None);
        assert_eq!(last.verdict, SPECULATIVE_DRAWN);
        assert_eq!(last.token, SampledPickRepr::of_row(&row, &base).token);
    }

    /// **Rows the definition answers no token for**, and the records' own rules.
    #[test]
    fn no_token_rows_and_the_records_rules() {
        let p = params(1.0, 0.9, 0, 3);
        let point = DraftProposalRepr::point(1);
        for bad in [
            vec![f32::NAN, 1.0],
            vec![f32::INFINITY, 1.0],
            vec![f32::NEG_INFINITY; 4],
        ] {
            let pick = SpeculativePickRepr::of_row(&bad, &p, Some(&point));
            assert_eq!(pick.token, SampledPickRepr::NONE_TOKEN);
            assert_eq!(pick.admit(4, Some(1)), Ok(()));
        }
        let (ids, scores) = proposal_scores();
        let drawn = DraftProposalRepr::drawn(&ids, &scores, &p).expect("a record");
        assert_eq!(drawn.admit(40, &p, true), Ok(()));
        assert_eq!(
            drawn.admit(30, &p, true),
            Err(DraftProposalDefect::Candidates)
        );
        let mut other = drawn;
        other.token = if drawn.token == 3 { 9 } else { 3 };
        assert_eq!(other.admit(40, &p, true), Err(DraftProposalDefect::Token));
        assert_eq!(
            other.admit(40, &p, false),
            Ok(()),
            "any weighted candidate, undrawn"
        );
        let mut none = drawn;
        none.count = 0;
        assert_eq!(none.admit(40, &p, false), Err(DraftProposalDefect::Count));
        none.count = DRAFT_PROPOSAL_LANES as u32 + 1;
        assert_eq!(none.admit(40, &p, false), Err(DraftProposalDefect::Count));
        let mut twice = drawn;
        twice.ids[1] = twice.ids[0];
        assert_eq!(
            twice.admit(40, &p, false),
            Err(DraftProposalDefect::Candidates)
        );
        let mut nan = drawn;
        nan.scores[2] = f32::NAN;
        assert_eq!(nan.admit(40, &p, false), Err(DraftProposalDefect::Scores));
        let mut tail = DraftProposalRepr::point(4);
        tail.ids[3] = 1;
        assert_eq!(
            tail.admit(40, &p, false),
            Err(DraftProposalDefect::Candidates)
        );
        let kept = SpeculativePickRepr {
            token: 5,
            verdict: SPECULATIVE_KEPT,
            candidates: 3,
            reserved: 0,
        };
        assert_eq!(kept.admit(10, Some(5)), Ok(()));
        assert_eq!(kept.admit(10, Some(6)), Err(SpeculativePickDefect::Verdict));
        assert_eq!(kept.admit(10, None), Err(SpeculativePickDefect::Verdict));
        assert_eq!(
            SpeculativePickRepr {
                verdict: SPECULATIVE_RESIDUAL,
                ..kept
            }
            .admit(10, Some(5)),
            Err(SpeculativePickDefect::Verdict)
        );
        assert_eq!(
            SpeculativePickRepr {
                reserved: 1,
                ..kept
            }
            .admit(10, Some(5)),
            Err(SpeculativePickDefect::Reserved)
        );
        assert_eq!(
            SpeculativePickRepr { token: 10, ..kept }.admit(10, Some(10)),
            Err(SpeculativePickDefect::TokenPastVocabulary)
        );
        assert_eq!(
            SpeculativePickRepr { verdict: 3, ..kept }.admit(10, Some(5)),
            Err(SpeculativePickDefect::NoneDisagrees)
        );
    }
}

#[cfg(test)]
mod sampled_pick_tests {
    use super::{
        SAMPLED_DRAW_ROUNDS, SampledPickDefect, SampledPickRepr, SamplingParamsDefect,
        SamplingParamsRepr, sampled_target, sampled_weight,
    };

    fn params(
        temperature: f32,
        top_p: f32,
        top_k: u32,
        seed: u64,
        position: u64,
    ) -> SamplingParamsRepr {
        SamplingParamsRepr {
            temperature,
            top_p,
            top_k,
            soft_cap: 0.0,
            seed,
            position,
        }
    }

    /// **The soft-cap is read before everything else** (ABI 71): a capped pick is the uncapped pick
    /// of the row through `tenta_soft_cap`, the cap changes picks on rows of large logits, and a
    /// masked element stays masked.
    #[test]
    fn a_capped_draw_reads_the_capped_row() {
        let wide: Vec<f32> = (0..4096)
            .map(|i| {
                let hash = (i as u32).wrapping_mul(0x9e37_79b9).rotate_left(11);
                (hash % 4000) as f32 / 10.0 - 200.0
            })
            .collect();
        let mut changed = 0;
        for position in 0..400 {
            let plain = params(0.8, 0.95, 0, 0x5eed, position);
            let capped = SamplingParamsRepr {
                soft_cap: 30.0,
                ..plain
            };
            let read: Vec<f32> = wide
                .iter()
                .map(|&x| tenta_numerics::tenta_soft_cap(x, 30.0))
                .collect();
            assert_eq!(
                SampledPickRepr::of_row(&wide, &capped),
                SampledPickRepr::of_row(&read, &plain),
                "{position}"
            );
            if SampledPickRepr::of_row(&wide, &capped) != SampledPickRepr::of_row(&wide, &plain) {
                changed += 1;
            }
        }
        assert!(changed > 300, "the cap changed {changed} of 400 picks");
        // A zero cap is no cap.
        let zero = params(1.0, 1.0, 0, 3, 4);
        assert_eq!(zero.capped(&wide).as_ref(), wide.as_slice());
        // A masked element keeps no weight; a NaN keeps the no-token answer.
        let mut masked = vec![f32::NEG_INFINITY; 64];
        masked[9] = 500.0;
        let capped = SamplingParamsRepr {
            soft_cap: 30.0,
            ..params(1.0, 1.0, 0, 3, 4)
        };
        let pick = SampledPickRepr::of_row(&masked, &capped);
        assert_eq!((pick.token, pick.candidates), (9, 1));
        masked[20] = f32::NAN;
        assert_eq!(
            SampledPickRepr::of_row(&masked, &capped).token,
            SampledPickRepr::NONE_TOKEN
        );
    }

    /// A row shaped like a model's: a few peaked tokens over a long tail.
    fn model_row(width: usize, salt: u32) -> Vec<f32> {
        (0..width)
            .map(|i| {
                let hash = (i as u32 ^ salt).wrapping_mul(0x9e37_79b9).rotate_left(13);
                let base = (hash % 1000) as f32 / 200.0 - 8.0;
                match i % 997 {
                    3 => 9.0,
                    5 => 8.25,
                    11 => 7.5,
                    _ => base,
                }
            })
            .collect()
    }

    /// **The weight is the base-two exponential to the polynomial's precision**, the peak weighs
    /// exactly `2^31`, weights fall to zero below `2^-31` of the peak, and the weight never falls
    /// as the value rises (checked on a stride of every `f32` exponent in `[-31, 0]` and at both
    /// ends of every octave), so the nucleus of a top-k or top-p bound is a prefix of the ranking.
    #[test]
    fn the_weight_is_exp2_and_never_falls_as_the_value_rises() {
        assert_eq!(sampled_weight(3.5, 3.5, 1.0), 1 << 31);
        assert_eq!(sampled_weight(-0.0, 0.0, 1.0), 1 << 31);
        assert_eq!(sampled_weight(f32::NEG_INFINITY, 0.0, 1.0), 0);
        assert_eq!(sampled_weight(-31.5, 0.0, 1.0), 0);
        let mut last = 0_u32;
        let mut z = -31.0_f32;
        let mut checked = 0_u64;
        while z <= 0.0 {
            let weight = sampled_weight(z, 0.0, 1.0);
            assert!(weight >= last, "the weight fell at {z}");
            let exact = f64::from(z).exp2() * f64::from(1_u32 << 31);
            if exact > 1.0e8 {
                let relative = (f64::from(weight) - exact).abs() / exact;
                assert!(relative < 4.0e-7, "{z}: {weight} against {exact}");
            }
            last = weight;
            checked += 1;
            // every 37th representable value: about 4e7 values across the range
            z = f32::from_bits(if z < 0.0 { z.to_bits() - 37 } else { break });
            if z > -1.0e-30 && z < 0.0 {
                z = 0.0;
            }
        }
        assert!(checked > 1_000_000);
        // each octave's top: the value just below a power of two against the power itself
        for n in -31..0 {
            let top = (n + 1) as f32;
            let below = f32::from_bits(top.to_bits() + 1);
            assert!(sampled_weight(below, 0.0, 1.0) <= sampled_weight(top, 0.0, 1.0));
        }
    }

    #[test]
    fn the_target_is_the_ceiling_of_the_mass_exactly() {
        for (total, mass) in [
            (0_u64, 1_u32),
            (1, 1),
            ((1 << 50) - 1, 1 << 24),
            ((1 << 50) - 1, 15_938_355),
            (2_147_483_648, 15_938_355),
            (123_456_789_012, 8_388_608),
        ] {
            let exact = (u128::from(total) * u128::from(mass)).div_ceil(1 << 24);
            assert_eq!(u128::from(sampled_target(total, mass)), exact);
        }
        assert_eq!(params(1.0, 0.95, 0, 0, 0).mass(), 15_938_355);
        assert_eq!(params(1.0, 1.0, 0, 0, 0).mass(), 1 << 24);
        assert_eq!(params(1.0, 1.0e-30, 0, 0, 0).mass(), 1);
    }

    #[test]
    fn a_row_without_a_number_or_with_a_nan_or_infinity_answers_no_token() {
        let p = params(1.0, 0.95, 0, 7, 3);
        for row in [
            vec![f32::NAN, 1.0],
            vec![1.0, f32::INFINITY],
            vec![f32::NEG_INFINITY; 3],
            Vec::new(),
        ] {
            let pick = SampledPickRepr::of_row(&row, &p);
            assert_eq!(pick.token, SampledPickRepr::NONE_TOKEN);
            assert_eq!((pick.candidates, pick.draws), (0, 0));
            assert!(pick.admit(4).is_ok());
        }
    }

    /// **A bound that keeps one token answers the peak** (top-k one, a vanishing nucleus mass),
    /// the lowest index among equals, whatever the seed.
    #[test]
    fn a_nucleus_of_one_is_the_peak() {
        let row = model_row(4096, 5);
        let peak = SampledPickRepr::of_row(&row, &params(1.0, 1.0, 1, 0, 0)).token;
        assert_eq!(
            row[peak as usize],
            row.iter().copied().fold(f32::MIN, f32::max)
        );
        assert_eq!(
            peak as usize,
            row.iter().position(|v| *v == row[peak as usize]).unwrap()
        );
        for seed in 0..50 {
            for p in [
                params(1.0, 1.0, 1, seed, 9),
                params(0.7, 1.0e-9, 0, seed, 9),
            ] {
                let pick = SampledPickRepr::of_row(&row, &p);
                assert_eq!(pick.token, peak);
                assert!(pick.admit(4096).is_ok());
            }
        }
    }

    /// **The draw is a function of the row, the parameters and the counter**: the same answer
    /// again, a different counter draws again, and the kept token is always in the nucleus.
    #[test]
    fn a_draw_is_a_function_of_its_row_and_parameters_and_lands_in_the_nucleus() {
        let row = model_row(20_000, 11);
        let scale = params(0.8, 0.9, 0, 0, 0).scale();
        let peak = row.iter().copied().fold(f32::MIN, f32::max);
        let weights: Vec<u64> = row
            .iter()
            .map(|&v| u64::from(sampled_weight(v, peak, scale)))
            .collect();
        let total: u64 = weights.iter().sum();
        let mut tokens = std::collections::BTreeSet::new();
        for position in 0..400 {
            let p = params(0.8, 0.9, 0, 42, position);
            let pick = SampledPickRepr::of_row(&row, &p);
            assert_eq!(pick, SampledPickRepr::of_row(&row, &p));
            assert!(pick.admit(20_000).is_ok());
            let e = pick.token as usize;
            let before: u64 = (0..row.len())
                .filter(|&i| row[i] > row[e] || (row[i] == row[e] && i < e))
                .map(|i| weights[i])
                .sum();
            assert!(
                before < sampled_target(total, p.mass()),
                "{position}: {e} is outside"
            );
            tokens.insert(pick.token);
        }
        assert!(tokens.len() > 3, "{tokens:?}");
    }

    /// **The kept draws are distributed by weight over the nucleus**: a row of four tokens of
    /// known weights, ten thousand counters, the frequencies against the weights.
    #[test]
    fn the_kept_draws_follow_the_weights_of_the_nucleus() {
        let row = [0.0_f32, -1.0, -2.0, -3.0, -40.0];
        // a temperature whose scale is one, so a unit of value halves the weight: 1, 1/2, 1/4, 1/8
        // of the peak and nothing for the last
        let p = params(std::f32::consts::LOG2_E, 0.75, 0, 3, 0);
        assert_eq!(p.scale(), 1.0);
        // the mass is 0.75 of 1.875 = 1.40625 peaks: token 1 has one peak before it, token 2 has
        // 1.5, so the nucleus is tokens 0 and 1, drawn two to one
        let mut counts = [0_u32; 5];
        let draws = 20_000;
        for position in 0..draws {
            counts[SampledPickRepr::of_row(&row, &p.at_row(position)).token as usize] += 1;
        }
        assert_eq!(counts[2] + counts[3] + counts[4], 0, "{counts:?}");
        let share = f64::from(counts[0]) / f64::from(draws as u32);
        assert!((share - 2.0 / 3.0).abs() < 0.02, "{counts:?}");
    }

    #[test]
    fn a_wide_top_k_bound_draws_inside_it_and_a_flat_row_reaches_every_token() {
        let row = vec![1.0_f32; 1000];
        let mut seen = std::collections::BTreeSet::new();
        for position in 0..3000 {
            let pick = SampledPickRepr::of_row(&row, &params(1.0, 1.0, 10, 1, position));
            assert!(pick.token < 10, "{pick:?}");
            assert!(pick.draws <= SAMPLED_DRAW_ROUNDS + 1);
            seen.insert(pick.token);
        }
        assert_eq!(seen.len(), 10);
        let mut seen = std::collections::BTreeSet::new();
        for position in 0..20_000 {
            seen.insert(SampledPickRepr::of_row(&row, &params(1.0, 1.0, 0, 1, position)).token);
        }
        assert!(seen.len() > 990, "{}", seen.len());
    }

    #[test]
    fn the_records_are_held_to_their_rules() {
        let good = params(1.0, 0.95, 0, 1, 2);
        assert_eq!(good.admit(10), Ok(()));
        for (bad, defect) in [
            (
                SamplingParamsRepr {
                    soft_cap: -0.0,
                    ..good
                },
                SamplingParamsDefect::SoftCap,
            ),
            (
                SamplingParamsRepr {
                    soft_cap: -30.0,
                    ..good
                },
                SamplingParamsDefect::SoftCap,
            ),
            (
                SamplingParamsRepr {
                    soft_cap: f32::INFINITY,
                    ..good
                },
                SamplingParamsDefect::SoftCap,
            ),
            (
                SamplingParamsRepr {
                    soft_cap: f32::NAN,
                    ..good
                },
                SamplingParamsDefect::SoftCap,
            ),
            (
                params(0.0, 0.95, 0, 1, 2),
                SamplingParamsDefect::Temperature,
            ),
            (
                params(-1.0, 0.95, 0, 1, 2),
                SamplingParamsDefect::Temperature,
            ),
            (
                params(f32::NAN, 0.95, 0, 1, 2),
                SamplingParamsDefect::Temperature,
            ),
            (
                params(1.0e-45, 0.95, 0, 1, 2),
                SamplingParamsDefect::Temperature,
            ),
            (params(1.0, 0.0, 0, 1, 2), SamplingParamsDefect::TopP),
            (params(1.0, 1.5, 0, 1, 2), SamplingParamsDefect::TopP),
            (params(1.0, f32::NAN, 0, 1, 2), SamplingParamsDefect::TopP),
            (params(1.0, 0.95, 11, 1, 2), SamplingParamsDefect::TopK),
        ] {
            assert_eq!(bad.admit(10), Err(defect), "{bad:?}");
        }
        let pick = SampledPickRepr {
            token: 3,
            candidates: 4,
            draws: 1,
            reserved: 0,
        };
        assert_eq!(pick.admit(10), Ok(()));
        for (bad, defect) in [
            (
                SampledPickRepr {
                    reserved: 1,
                    ..pick
                },
                SampledPickDefect::Reserved,
            ),
            (
                SampledPickRepr { token: 10, ..pick },
                SampledPickDefect::TokenPastVocabulary,
            ),
            (
                SampledPickRepr {
                    token: u32::MAX,
                    ..pick
                },
                SampledPickDefect::NoneDisagrees,
            ),
            (
                SampledPickRepr {
                    candidates: 0,
                    ..pick
                },
                SampledPickDefect::NoneDisagrees,
            ),
            (
                SampledPickRepr {
                    candidates: 11,
                    ..pick
                },
                SampledPickDefect::CandidatesPastVocabulary,
            ),
            (
                SampledPickRepr { draws: 0, ..pick },
                SampledPickDefect::Draws,
            ),
            (
                SampledPickRepr {
                    draws: SAMPLED_DRAW_ROUNDS + 2,
                    ..pick
                },
                SampledPickDefect::Draws,
            ),
        ] {
            assert_eq!(bad.admit(10), Err(defect), "{bad:?}");
        }
    }
}

#[cfg(test)]
mod greedy_pick_tests {
    use super::{GreedyPickDefect, GreedyPickRepr};

    /// The rule written the slow way, independently of [`GreedyPickRepr::of_row`]: every index
    /// compared with every other.
    fn reference(row: &[f32]) -> GreedyPickRepr {
        let numbers: Vec<usize> = (0..row.len()).filter(|&i| !row[i].is_nan()).collect();
        let candidates = row.iter().filter(|v| **v > f32::NEG_INFINITY).count() as u32;
        let winner = numbers
            .iter()
            .copied()
            .find(|&i| numbers.iter().all(|&j| row[j] <= row[i]));
        match winner {
            None => GreedyPickRepr {
                token: GreedyPickRepr::NONE_TOKEN,
                candidates,
                value: f32::NEG_INFINITY.to_bits(),
                reserved: 0,
            },
            Some(index) => {
                // The fold keeps the first element that beat everything before it.
                let mut best = f32::NEG_INFINITY;
                for &v in row {
                    if v > best {
                        best = v;
                    }
                }
                GreedyPickRepr {
                    token: index as u32,
                    candidates,
                    value: best.to_bits(),
                    reserved: 0,
                }
            }
        }
    }

    fn pick(row: &[f32]) -> GreedyPickRepr {
        let answer = GreedyPickRepr::of_row(row);
        assert_eq!(answer, reference(row), "row {row:?}");
        assert_eq!(answer.admit(row.len() as u32), Ok(()), "row {row:?}");
        answer
    }

    /// **The conformance rows carry the answers the rule gives**: their hand-derived tokens and value bits equal `of_row`'s and the slow
    /// reference's, so a backend checked against the rows is checked against the rule.
    ///
    /// **Mutation.** Change a row's expected token or value bits (the last of tied maxima, a NaN winner, the sign of a zero): a row below differs.
    #[test]
    fn the_conformance_rows_equal_the_rule() {
        let rows = GreedyPickRepr::conformance_rows();
        assert!(rows.len() >= 19);
        for (row, token, value) in rows {
            let answer = pick(&row);
            assert_eq!(
                (answer.token, answer.value),
                (token, value),
                "row {:?}",
                &row[..row.len().min(12)]
            );
        }
    }

    #[test]
    fn the_pick_follows_the_rule_on_adversarial_rows() {
        let ninf = f32::NEG_INFINITY;
        let nan = f32::NAN;
        // Ties: the lowest index.
        assert_eq!(pick(&[1.0, 3.0, 3.0, 2.0]).token, 1);
        // The largest at the first and at the last index.
        assert_eq!(pick(&[9.0, 3.0, 1.0]).token, 0);
        assert_eq!(pick(&[1.0, 3.0, 9.0]).token, 2);
        // All equal.
        let equal = pick(&[0.5; 7]);
        assert_eq!((equal.token, equal.candidates), (0, 7));
        // All NaN: no number, no token.
        let none = pick(&[nan; 5]);
        assert_eq!(none.token, GreedyPickRepr::NONE_TOKEN);
        assert_eq!((none.candidates, none.value), (0, ninf.to_bits()));
        // All negative infinity: the first, and no candidate.
        let floor = pick(&[ninf; 4]);
        assert_eq!(
            (floor.token, floor.candidates, floor.value),
            (0, 0, ninf.to_bits())
        );
        // Negative infinity beside NaN: the infinity's index, no candidate.
        let mixed = pick(&[nan, nan, ninf, nan]);
        assert_eq!((mixed.token, mixed.candidates), (2, 0));
        // NaN never wins, wherever it stands.
        assert_eq!(pick(&[nan, 1.0, nan, 2.0, nan]).token, 3);
        assert_eq!(pick(&[nan, 1.0, nan, 2.0, nan]).candidates, 2);
        // -0.0 and 0.0 are equal: the first of them, its own bits.
        let zeros = pick(&[-1.0, -0.0, 0.0]);
        assert_eq!((zeros.token, zeros.value), (1, (-0.0_f32).to_bits()));
        let zeros = pick(&[-1.0, 0.0, -0.0]);
        assert_eq!((zeros.token, zeros.value), (1, 0.0_f32.to_bits()));
        // +inf wins and counts.
        let inf = pick(&[1.0, f32::INFINITY, f32::INFINITY, ninf]);
        assert_eq!((inf.token, inf.candidates), (1, 3));
        assert_eq!(inf.value, f32::INFINITY.to_bits());
    }

    #[test]
    fn the_pick_holds_across_sixteen_lane_boundaries() {
        for length in [1_usize, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257] {
            for place in [0, length / 2, length - 1] {
                let mut row: Vec<f32> = (0..length).map(|i| (i % 7) as f32 * 0.25 - 1.0).collect();
                row[place] = 100.0;
                assert_eq!(
                    pick(&row).token,
                    place as u32,
                    "length {length} place {place}"
                );
                // A tie past the first: the first still wins.
                if place + 1 < length {
                    row[length - 1] = 100.0;
                    assert_eq!(pick(&row).token, place as u32);
                }
                // A NaN in every lane but one.
                let mut row = vec![f32::NAN; length];
                row[place] = -3.0;
                let answer = pick(&row);
                assert_eq!((answer.token, answer.candidates), (place as u32, 1));
            }
        }
    }

    #[test]
    fn admission_refuses_every_broken_record() {
        let good = GreedyPickRepr::of_row(&[1.0, 2.0]);
        assert_eq!(good.admit(2), Ok(()));
        let with = |edit: fn(&mut GreedyPickRepr)| {
            let mut record = good;
            edit(&mut record);
            record.admit(2)
        };
        assert_eq!(with(|r| r.reserved = 1), Err(GreedyPickDefect::Reserved));
        assert_eq!(
            with(|r| r.value = f32::NAN.to_bits()),
            Err(GreedyPickDefect::NanValue)
        );
        assert_eq!(
            with(|r| r.token = 2),
            Err(GreedyPickDefect::TokenPastVocabulary)
        );
        assert_eq!(
            with(|r| r.token = GreedyPickRepr::NONE_TOKEN),
            Err(GreedyPickDefect::NoneWithNumber)
        );
        assert_eq!(
            with(|r| {
                r.token = GreedyPickRepr::NONE_TOKEN;
                r.candidates = 0;
            }),
            Err(GreedyPickDefect::NoneWithNumber)
        );
        assert_eq!(
            with(|r| r.candidates = 3),
            Err(GreedyPickDefect::CandidatesPastVocabulary)
        );
        assert_eq!(
            with(|r| r.candidates = 0),
            Err(GreedyPickDefect::CandidatesDisagreeWithValue)
        );
        assert_eq!(
            with(|r| r.value = f32::NEG_INFINITY.to_bits()),
            Err(GreedyPickDefect::CandidatesDisagreeWithValue)
        );
        // A row of nothing but NaN admits; the zeroed record a backend never wrote does not
        // stand for a row with no number, but for token 0 of value 0.0 and no candidate.
        assert_eq!(GreedyPickRepr::of_row(&[f32::NAN]).admit(1), Ok(()));
        assert_eq!(
            GreedyPickRepr::default().admit(1),
            Err(GreedyPickDefect::CandidatesDisagreeWithValue)
        );
    }
}

/// The fewest stages a `span_model` names (ABI 21, group 23): one stage is no span.
pub const DEVICE_SPAN_MIN_STAGES: usize = 2;

/// The most stages a `span_model` names (ABI 21, group 23), and the most stages a spanned model has:
/// a bound on the call, so the worker frame and every backend's per-stage table are bounded by it.
/// Eight until ABI 24, which raised it to thirty-two (ADR-0049 decision 10, slice S24-12b: at least
/// thirty-two devices of one backend instance; a model over several machines is several plugin
/// instances composed by the host).
pub const DEVICE_SPAN_MAX_STAGES: usize = 32;

/// **One stage of a spanned model (ABI 21, group 23)**: the device that holds it and the layer that
/// ends it, exclusive.
///
/// Stage `i` holds layers `[stages[i - 1].layer_end, stages[i].layer_end)`, stage zero from layer
/// zero; the last stage's `layer_end` is the model's layer count. Stage zero's device is the
/// device the load was begun on, and every device is one this backend instance has open.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       16     device: DeviceHandle
/// 24      4      layer_end
/// 28      4      reserved (zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct DeviceStageRepr {
    pub struct_size: usize,
    pub device: DeviceHandle,
    /// The first layer the next stage holds; the model's layer count for the last stage.
    pub layer_end: u32,
    /// Must be zero.
    pub reserved: u32,
}

impl DeviceStageRepr {
    /// The stage of `device` ending at `layer_end`.
    #[must_use]
    pub const fn new(device: DeviceHandle, layer_end: u32) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            device,
            layer_end,
            reserved: 0,
        }
    }

    /// Admits what one stage says without the others: the size, the zero reserved word, a device
    /// that is not null and a layer end past zero. Whether the device is open on this backend and
    /// the range covers the model are the list's and the backend's to check.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::SpanModel,
        };
        crate::plugin::version::admit_struct_size(
            "DeviceStageRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.reserved != 0 || self.layer_end == 0 || self.device.is_null() {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **What a `span_model` may name, checked before the call (ABI 21)**, by this one function on
/// both sides of the boundary: [`DEVICE_SPAN_MIN_STAGES`] to [`DEVICE_SPAN_MAX_STAGES`] admitted
/// stages, each layer end strictly past the one before it, and no device named twice. The loading
/// device, the devices this backend has open and the model's layer count are the backend's to
/// check.
pub fn admit_device_span(stages: &[DeviceStageRepr]) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer {
        function: GroupFunction::SpanModel,
    };
    if !(DEVICE_SPAN_MIN_STAGES..=DEVICE_SPAN_MAX_STAGES).contains(&stages.len()) {
        return Err(malformed());
    }
    for (index, stage) in stages.iter().enumerate() {
        stage.admit()?;
        let earlier = stages.get(..index).unwrap_or(&[]);
        if earlier
            .last()
            .is_some_and(|previous| previous.layer_end >= stage.layer_end)
            || earlier.iter().any(|seen| seen.device == stage.device)
        {
            return Err(malformed());
        }
    }
    Ok(())
}

/// **Refuses a stage working-set question that is not one** (ABI 56, `plan_stage_working_set`): the stages are a span
/// `span_model` would take ([`admit_device_span`]), stage zero `device` and the last stage ending at the shape's layer
/// count, and the destination holds exactly one answer a stage.
pub fn admit_stage_working_set_question(
    device: DeviceHandle,
    layers: u64,
    stages: &[DeviceStageRepr],
    answers: usize,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer {
        function: GroupFunction::PlanStageWorkingSet,
    };
    admit_device_span(stages).map_err(|_| malformed())?;
    if stages.first().is_none_or(|first| first.device != device)
        || stages
            .last()
            .is_none_or(|last| u64::from(last.layer_end) != layers)
        || answers != stages.len()
    {
        return Err(malformed());
    }
    Ok(())
}

/// **The most roles a compute-precision plan names, and the most rows a capability answer has**
/// (ABI 22, group 24): a bound on every request, answer and worker frame of the group.
pub const PRECISION_PLAN_MAX_ROLES: usize = 32;

/// Role ids are nonzero and below this (ADR-0050): an open list, each id named by an ADR row.
pub const PRECISION_ROLE_LIMIT: u32 = 4096;

/// **The roles of a compute-precision plan, version 1 of the list** (ADR-0050, decision 1). The list
/// is open: a later role is a new id here and a row of the ADR's table, never an ABI change, and a
/// backend answers an id it does not know rather than refusing it.
pub mod precision_role {
    /// How weights are stored: the manifest's (ADR-0012); a plan may only ask `NATIVE`.
    pub const WEIGHT_STORAGE: u32 = 1;
    /// The format a prompt pass's matrix-product inputs are quantized to. `parameters[0]`: the
    /// scale group in elements, zero for the backend's.
    pub const PROMPT_ACTIVATION: u32 = 2;
    /// The same for a decode or verify pass.
    pub const DECODE_ACTIVATION: u32 = 3;
    /// The format the vocabulary head's weights are read in for decode and verify rows.
    /// `parameters[0]`: candidates per slice an exact rerank recomputes, zero for the backend's.
    pub const VOCABULARY_HEAD: u32 = 4;
    /// The operand format of the prompt attention's query-key product.
    pub const ATTENTION_QK: u32 = 5;
    /// The operand format of the prompt attention's probability-value product.
    pub const ATTENTION_PV: u32 = 6;
    /// The key cache's element format.
    pub const KV_CACHE_KEY: u32 = 7;
    /// The value cache's element format.
    pub const KV_CACHE_VALUE: u32 = 8;
    /// A recurrent layer's carried state.
    pub const RECURRENT_STATE: u32 = 9;
    /// `tensor-parallel-exchange`: the format partial results cross between the devices of a
    /// tensor-parallel group in (ADR-0049's exchange). `F32` (fixed code 0) or `NATIVE` is exact;
    /// FP8 E4M3 (72) with `parameters[2] = 16` is `e4m3-block16`, E4M3 codes under one
    /// `max|x|/448` scale per 16 features of a token, which every device decodes for every
    /// device's contribution, its own included, so all of them sum the same values.
    /// `parameters[0]`: scope bits ([`EXCHANGE_VERIFY_PARTIALS`] and the three after it, zero for
    /// every scope); `parameters[1]`: participants, zero for any number; `parameters[2]`: features
    /// under one scale, zero for the backend's.
    pub const TENSOR_PARALLEL_EXCHANGE: u32 = 10;
    /// The rows one prompt pass is cut for; the encoding is `NATIVE`. `parameters[0]`: rows, zero
    /// for the backend's.
    pub const PROMPT_PASS: u32 = 11;
    /// `verify-lanes` (ADR-0050 amendment): how many seats the host will have a speculative run of more than
    /// one token pending at once, so that a backend that keeps a copy of a seat's recurrent state for each
    /// (the shadow lanes of `verify_rows`) charges and allocates that many and no more; the encoding is
    /// `NATIVE`. `parameters[0]`: the seats, zero when the host will never verify (speculation off). A word that
    /// names no plan keeps the backend's own answer for the widest verify it supports. A backend that computes no
    /// such lanes answers the role as it answers any role it does not list: not honoured when PREFERRED.
    pub const VERIFY_LANES: u32 = 12;
    /// `attention-accumulate` (ADR-0050 amendment of 2026-11-05): the width the attention's matrix products accumulate in
    /// (`parameters[0]` of an answer: the blocks a row's splits fill under the architecture's split rule, zero for a cap
    /// by split count),
    /// `Q K^T` and `P V` together: `F32` (fixed code 0) or `FP16` (half-precision accumulators, converted to `f32` for the
    /// softmax and the record), `NATIVE` the backend's own. It is no operand format: the operands stay what
    /// `attention-qk` and `attention-pv` say. A backend that does not list the role answers it unknown.
    pub const ATTENTION_ACCUMULATE: u32 = 13;
    /// `drafter-split` (ADR-0050 amendment of 2026-11-09, TF-P02-104 S4): where a speculative drafter of a tensor-parallel
    /// target computes; the encoding is `NATIVE`. `parameters[0]`: `0` on the drafter's one card, `1` split over the target's
    /// group, every card its share of the drafter's layers; a plan that names no role takes the backend's default (AMD: the
    /// split for a DSpine drafter of a group of two or four cards, owner decision of 2026-11-09). A split the drafter or the
    /// group cannot take is answered `0`, the reason on the backend's log. A backend that does not list the role answers it
    /// unknown.
    pub const DRAFTER_SPLIT: u32 = 14;
    /// `expert-product` (ADR-0050 amendment of 2026-11-12, ABI 47): the arithmetic of a routed expert's matrix products.
    /// Encoding `int8` (registry code 82, `PLAN_INT8`): MXFP4 weights times activations quantized to int8 in blocks of
    /// `parameters[0] = 32` elements under an `f32` scale a block, exact integer block sums, block partials scaled and
    /// accumulated in `f32` in one fixed order, `parameters[1] = 1` the definition version. A profile whose routed experts
    /// are MXFP4 (`qwen4-exp`) names it REQUIRED: a backend that cannot compute that definition exactly refuses the load,
    /// and there is no fallback product. A backend that does not list the role answers it unknown.
    pub const EXPERT_PRODUCT: u32 = 15;
    /// `expert-skip` (ADR-0050 amendment of 2026-11-12, ABI 47): the lossy rule that drops a row's light routed experts,
    /// off by default; the encoding is `NATIVE`. `parameters[0] = K`: the first selection rank that may be dropped (`0`
    /// off); `parameters[1] = T`: the chosen expert at rank `k >= K` is dropped when its weight is below
    /// `f32(w_top * 2^-T)` (the rule `rank-tail`, a function of the row's own router output and the two parameters
    /// alone). A backend that does not list the role answers it unknown.
    pub const EXPERT_SKIP: u32 = 16;
    /// `drafter-yield` (ADR-0057 amendment of 2026-11-13): the device bytes the speculative drafter this model will draft
    /// with gives back while the live requests' key and value blocks do not fit on the device beside it; the encoding is
    /// `NATIVE`. `parameters[0]`: those bytes, zero for none. A backend that lists the role cuts a movable part of that
    /// many bytes of whole blocks past the pool's device share, in host memory, and moves it to the device while the
    /// drafter is detached through `attach_drafter` (the drafter's own device memory given back meanwhile) and back
    /// before it attaches again; its answer names the bytes it cut. A backend that does not list the role answers it
    /// unknown, and the host keeps its plan-time rule.
    pub const DRAFTER_YIELD: u32 = 17;
    /// `pool-accounting` (ADR-0050 amendment of 2026-11-14, ABI 50): how the working set a word prices counts a sequence's
    /// records. The encoding is `NATIVE`; `parameters[0] = 1` is the one-budget accounting (a recurrent state, a verify
    /// record, a ring and a snapshot record are drawn from the pool's one budget `P` and no working-set slope in the seats
    /// carries them; what still grows with the asked seats is the id-bound tables), and the role is **absent** for the
    /// accounting every pool kind but `POOL_ONE_BUDGET` has, the host never writing a zero. The host writes it REQUIRED, and
    /// only to a backend that declares `one-budget-pool`, in `plan_working_set_bytes` (which runs before any workspace, so
    /// the policy's pool kind cannot reach it) and in `set_precision_plan`, and holds it to its echo in `get_precision_plan`.
    pub const POOL_ACCOUNTING: u32 = 18;
    /// `kv-host-store` (ADR-0050 amendment of 2026-11-14, ABI 50): the host-memory bytes the backend keeps a sequence's
    /// key/value blocks in beyond the device (a streamed context). The encoding is `NATIVE`; `parameters[0]` is those bytes,
    /// **never zero** (the role is absent for a backend with no such store). The host writes it REQUIRED, only to a backend
    /// that lists the role in `get_precision_capabilities`, takes the bytes out of `--ram` beside the swap, prefix and
    /// snapshot stores (named `host_held=` on the RAM start line, never cutting another store silently), and holds the
    /// role to its echo in `get_precision_plan`. `plan_working_set_bytes` answers `host_held_bytes` from it.
    pub const KV_HOST_STORE: u32 = 19;
    /// `move-pool` (ADR-0050 amendment of 2026-11-18): the host-memory bytes the host will reserve and register with the
    /// backend after the load as the model's prefix-tier move pool (ABI 54 group 44's chunks, reserved once at start and
    /// never while serving), so a backend that bounds what it registers keeps exactly that room beside its own host
    /// stores. The encoding is `NATIVE`; `parameters[0]` is those bytes, whole move chunks, **never zero** (the role is
    /// absent where no pool will be reserved). The host writes it REQUIRED, only to a backend that lists the role in
    /// `get_precision_capabilities`, before the load in `plan_working_set_bytes` and `set_precision_plan`, holds the role
    /// to its echo, and never reserves more than it after the load.
    pub const MOVE_POOL: u32 = 20;
    /// `kv-disk-store` (ADR-0050 amendment of 2026-11-22, ABI 66): the disk bytes the backend may keep a sequence's
    /// key/value blocks in below the device and the host store (`kv-host-store`). The encoding is `NATIVE`;
    /// `parameters[0]` is those bytes, **never zero** (the role is absent where there is no disk tier);
    /// `parameters[1]` is the tier's seal (ADR-0050 amendment of 2026-11-23, the operator's `--nvme-seal`):
    /// [`KV_DISK_SEAL_NONE`], the default, or [`KV_DISK_SEAL_AES_256_GCM`], any other value refused. The host writes it
    /// REQUIRED, only to a backend that lists the role in `get_precision_capabilities`, takes the bytes out of `--nvme`,
    /// and holds the role to its echo in `get_precision_plan`. `plan_working_set_bytes` prices the backend's stream
    /// window from it. The files are made in the directory group 46 (`set_disk_directory`) names.
    pub const KV_DISK_STORE: u32 = 21;
    /// `host-registrations` (ADR-0050 amendment of 2026-12-03): the host memory the process's other workspaces register
    /// with the driver, for a backend whose device pays for the map of every registration its process makes (NVIDIA's
    /// page tables of portable page-locked memory, one map a process that every device holds). The encoding is `NATIVE`;
    /// `parameters[0]` is the bytes the other workspaces register that this load's device pays for beside its own: every
    /// workspace on another device, and every workspace before this one on its own device, each its working set's
    /// `host_held_bytes` and the move pool it is told; `parameters[1]` is the part of those the workspaces before this one
    /// on its own device register, zero where it is the first there (a first workspace prices the device's own part of
    /// the map, a later one only what its own registrations add). Never a zero `parameters[0]` (the role is absent where
    /// the process holds no other workspace), and `parameters[1]` never past it. The host writes it REQUIRED, only to a
    /// backend that lists the role, before `plan_working_set_bytes` and the load; the backend echoes it, and one that
    /// does not list it refuses it as it refuses every required entry it does not compute.
    pub const HOST_REGISTRATIONS: u32 = 22;
    /// `lone-decode-row` (ADR-0050 amendment of 2026-12-05, the owner's exception of the same day): a pass of **one decode
    /// row** (one seat, no verify, not a prompt chunk) computes the products the backend names in its own one-row order, a
    /// fixed `f32` order over K that is a function of that row alone, where a pass of two or more rows keeps the order every
    /// row of a batch shares. A lone row's bits then differ from its bits inside a batch, within the oracle's bound; every
    /// pass of two or more rows is still bit for bit the same row alone, in eight and in thirty-two. The encoding is
    /// `NATIVE`, no parameter. The host writes it PREFERRED to a decoder on a backend that orders a lone row by default
    /// (the Apple GPU's `Q4_0` products) unless the operator wrote `--decode-precision exact` or `--precision exact`; it is
    /// absent otherwise, and a backend asked none runs every decode row in the batch's order. A backend that does not list
    /// the role answers it unknown.
    pub const LONE_DECODE_ROW: u32 = 23;
    /// `drafter-lane` (ADR-0050 amendment of 2026-12-08): **the drafter keeps its context in this model's pool**, as
    /// records of `P`. The encoding is `NATIVE`; `parameters[0]` is the drafter's layers whose keys and values a seat
    /// keeps, **never zero** (the role is absent where no drafter keeps its context there). Each layer keeps one row of
    /// the pool at offset zero, the rows appended after the model's as whole full lanes of the model's lane width
    /// (`tenta_pool_runtime::KvRows::with_attached`): a seat is promised, mapped, imaged, spilled, shared as a prefix and
    /// released over those lanes as over its own, so no road below the card and no prefix handle misses a drafter's
    /// block. The host writes it PREFERRED in the target's load plan (`plan_working_set_bytes` and `set_precision_plan`),
    /// only to a backend that lists the role and only beside a drafter it will attach, and counts the lanes in its
    /// seats where the answer honours it; a backend whose drafter cannot read such a lane (another row width, another
    /// cache encoding) answers it not honoured, cuts no lane, and its drafter refuses the attach by name, so the host
    /// serves without it. A backend that does not list the role answers it unknown.
    pub const DRAFTER_LANE: u32 = 24;
    /// `delta-rule-product` (ADR-0050 amendment of 2026-12-10, the owner's decision of the same day): **a prompt pass's
    /// gated delta rule computes its matrix products on the matrix unit near single precision**, the way llama.cpp's
    /// `gated_delta_net_cm` does: chunks of sixteen tokens, each `f32` operand split into two bfloat16 halves (`hi =
    /// bf16(x)`, `lo = bf16(x - hi)`, both rounded to nearest even) and every product the three products `lo·hi`, `hi·lo`
    /// and `hi·hi` accumulated in `f32`; the chunk's triangular solve stays `f32`. Lossy against the exact chunked form,
    /// within the oracle's bound; a function of the prompt's own rows, so a seat's bits are the same alone and in any
    /// batch. The encoding is `NATIVE`, no parameter. The host writes it REQUIRED where the operator wrote
    /// `--delta-precision bf16x3`, and PREFERRED by default where its backend splits the rule by default and every model is
    /// of a measured family under an exact prompt (AMD, Qwen4); a backend asked none runs the exact form. A backend that does not
    /// list the role answers it unknown, and a required entry is refused by name.
    pub const DELTA_RULE_PRODUCT: u32 = 25;
    /// `weight-copy` (ADR-0050 amendment of 2026-12-12, the owner's decision of the same day): **a release's 16-bit
    /// matrices are read from a load-time copy in the form the entry's encoding names**, the release's own matrices
    /// staying what the manifest stores (role 1 is untouched). The one form defined is `gguf-q8-0` (`PLAN_Q8_BLOCKS`,
    /// fixed code 9): every block of 32 values of a row is ggml's `block_q8_0` by its reference encoder
    /// (`tenta_quant::encode::encode_q8_0_block`: the block's largest magnitude over 127 in `f32`, stored rounded to
    /// `f16`, each code the value over that `f32` scale rounded half away from zero), and its products run on those
    /// codes times the token's `Q8_0` blocks (the integer products' rule). Lossy against the release, held to the
    /// oracle's bar by its guard; a function of the row and the token alone, so a row's bits are the same alone and in
    /// any batch. (FP8 E4M3 under one scale a row was tried first and failed the guard: the same day's amendment.)
    /// `parameters[0]` is the stored encoding copied (`PLAN_BF16`, fixed code 1; `PLAN_Q8_BLOCKS` with
    /// [`WEIGHT_COPY_PROMPT`] alone), `parameters[1]` the scope bits ([`WEIGHT_COPY_LAYER_MATRICES`], [`WEIGHT_COPY_HEAD`]), never zero. The host
    /// writes it PREFERRED by default where a row of its table lists the model's class on the device's target and the
    /// class's guard held, unless the operator wrote `--decode-precision exact` or `--precision exact`; a backend whose
    /// load copies nothing (another program, a tensor group) reads it as nothing. A backend that does not list the
    /// role answers it unknown.
    pub const WEIGHT_COPY: u32 = 26;
    /// `weight-copy`'s scope bit: the layers' 16-bit matrices (a dense decoder's attention products).
    pub const WEIGHT_COPY_LAYER_MATRICES: u64 = 1 << 0;
    /// `weight-copy`'s scope bit: the vocabulary head (a head tied to a 16-bit word table reads the copy, the table's
    /// gather keeps the release's rows).
    pub const WEIGHT_COPY_HEAD: u64 = 1 << 1;
    /// `weight-copy`'s scope bit with `parameters[0]` = `PLAN_Q8_BLOCKS` and no other bit (ADR-0050 amendment of 2026-12-26 on
    /// one scale a span): NemoChonk Nano's `Q8_0` projections that a prompt reads in codes, each four blocks of 32 columns
    /// coded again under one `f32` scale, their largest magnitude over 127, to the nearest and ties to even. A decode row
    /// reads the file's blocks.
    pub const WEIGHT_COPY_PROMPT: u64 = 1 << 2;
    /// Every scope bit `weight-copy` defines for a copy of `PLAN_BF16`.
    pub const WEIGHT_COPY_SCOPES: u64 = WEIGHT_COPY_LAYER_MATRICES | WEIGHT_COPY_HEAD;
    /// `kv-disk-store`'s `parameters[1]`: the tier's blocks are in the file as the device holds them.
    pub const KV_DISK_SEAL_NONE: u64 = 0;
    /// `kv-disk-store`'s `parameters[1]`: every block of the tier is sealed with AES-256-GCM under a key held only in the
    /// backend's process.
    pub const KV_DISK_SEAL_AES_256_GCM: u64 = 1;

    /// Exchange scope: a verify pass's partials.
    pub const EXCHANGE_VERIFY_PARTIALS: u64 = 1 << 0;
    /// Exchange scope: a decode step's partials.
    pub const EXCHANGE_STEP_PARTIALS: u64 = 1 << 1;
    /// Exchange scope: a prompt pass's partials.
    pub const EXCHANGE_PROMPT_PARTIALS: u64 = 1 << 2;
    /// Exchange scope: activation gathers.
    pub const EXCHANGE_ACTIVATION_GATHERS: u64 = 1 << 3;
    /// Every scope bit version 1 defines.
    pub const EXCHANGE_SCOPES: u64 = 0b1111;
    /// The features under one scale of `e4m3-block16` (ADR-0049's exchange): the value
    /// `parameters[2]` of an FP8 E4M3 `tensor-parallel-exchange` entry names it by.
    pub const E4M3_BLOCK16_FEATURES: u64 = 16;

    /// Every role version 1 names, in increasing order.
    pub const KNOWN: [u32; 26] = [
        WEIGHT_STORAGE,
        PROMPT_ACTIVATION,
        DECODE_ACTIVATION,
        VOCABULARY_HEAD,
        ATTENTION_QK,
        ATTENTION_PV,
        KV_CACHE_KEY,
        KV_CACHE_VALUE,
        RECURRENT_STATE,
        TENSOR_PARALLEL_EXCHANGE,
        PROMPT_PASS,
        VERIFY_LANES,
        ATTENTION_ACCUMULATE,
        DRAFTER_SPLIT,
        EXPERT_PRODUCT,
        EXPERT_SKIP,
        DRAFTER_YIELD,
        POOL_ACCOUNTING,
        KV_HOST_STORE,
        MOVE_POOL,
        KV_DISK_STORE,
        HOST_REGISTRATIONS,
        LONE_DECODE_ROW,
        DRAFTER_LANE,
        DELTA_RULE_PRODUCT,
        WEIGHT_COPY,
    ];

    /// The role's name in the ADR's table, or `None` for an id version 1 does not name.
    #[must_use]
    pub const fn name(role: u32) -> Option<&'static str> {
        Some(match role {
            WEIGHT_STORAGE => "weight-storage",
            PROMPT_ACTIVATION => "prompt-activation",
            DECODE_ACTIVATION => "decode-activation",
            VOCABULARY_HEAD => "vocabulary-head",
            ATTENTION_QK => "attention-qk",
            ATTENTION_PV => "attention-pv",
            KV_CACHE_KEY => "kv-cache-key",
            KV_CACHE_VALUE => "kv-cache-value",
            RECURRENT_STATE => "recurrent-state",
            TENSOR_PARALLEL_EXCHANGE => "tensor-parallel-exchange",
            PROMPT_PASS => "prompt-pass",
            VERIFY_LANES => "verify-lanes",
            ATTENTION_ACCUMULATE => "attention-accumulate",
            DRAFTER_SPLIT => "drafter-split",
            EXPERT_PRODUCT => "expert-product",
            EXPERT_SKIP => "expert-skip",
            DRAFTER_YIELD => "drafter-yield",
            POOL_ACCOUNTING => "pool-accounting",
            KV_HOST_STORE => "kv-host-store",
            MOVE_POOL => "move-pool",
            KV_DISK_STORE => "kv-disk-store",
            HOST_REGISTRATIONS => "host-registrations",
            LONE_DECODE_ROW => "lone-decode-row",
            DRAFTER_LANE => "drafter-lane",
            DELTA_RULE_PRODUCT => "delta-rule-product",
            WEIGHT_COPY => "weight-copy",
            _ => return None,
        })
    }

    /// How many leading parameters a known role gives a meaning; the rest must be zero. `None` for
    /// an unknown role, whose parameters only its backend reads.
    #[must_use]
    pub const fn meaningful_parameters(role: u32) -> Option<usize> {
        Some(match role {
            // the operand terms, (ADR-0050 amendment of 2026-12-02) a graph's activation storage and (the amendment of
            // 2026-12-04) the Conv its binary16 storage starts at
            PROMPT_ACTIVATION | DECODE_ACTIVATION => 3,
            VOCABULARY_HEAD | ATTENTION_ACCUMULATE => 1,
            // The pass, in an answer the grid a reused prefix may end on (zero: the pass;
            // ADR-0052 amendment), and (ADR-0050 amendment of 2026-12-08) the widest word a seat is
            // offered, zero none. A request names the pass and the offered word.
            PROMPT_PASS => 3,
            TENSOR_PARALLEL_EXCHANGE => 3,
            VERIFY_LANES | DRAFTER_SPLIT | DRAFTER_YIELD | KV_HOST_STORE | MOVE_POOL
            | DRAFTER_LANE => 1,
            // the disk bytes and (ADR-0050 amendment of 2026-11-23) the tier's seal
            KV_DISK_STORE => 2,
            // the bytes beside and the part of them the workspaces before on the device register (2026-12-03)
            HOST_REGISTRATIONS => 2,
            // the accounting, (ABI 52) the cap on the model's own account of the device's budget, and (ABI 64) the room the
            // device ceiling leaves the load outside `P`; zero for none
            POOL_ACCOUNTING => 3,
            // the stored encoding copied and the scope (2026-12-12)
            EXPERT_PRODUCT | EXPERT_SKIP | WEIGHT_COPY => 2,
            WEIGHT_STORAGE | ATTENTION_QK | ATTENTION_PV | KV_CACHE_KEY | KV_CACHE_VALUE
            | RECURRENT_STATE | LONE_DECODE_ROW | DELTA_RULE_PRODUCT => 0,
            _ => return None,
        })
    }
}

/// **One role of a compute-precision plan (ABI 22, group 24)**: a request a host makes, or the
/// answer a backend gives — the numeric format the role is computed in and its small parameter
/// vector (ADR-0050).
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      role
/// 12      4      requirement
/// 16      4      encoding (NumericRegistry code, or NATIVE)
/// 20      4      reason (zero in a request)
/// 24      32     parameters
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PrecisionRoleRepr {
    pub struct_size: usize,
    pub role: u32,
    pub requirement: u32,
    pub encoding: u32,
    pub reason: u32,
    pub parameters: [u64; 4],
}

impl PrecisionRoleRepr {
    /// In a backend's effective plan: a role the host's plan did not name.
    pub const UNNAMED: u32 = 0;
    /// The backend computes it if it can and says what it computes otherwise.
    pub const PREFERRED: u32 = 1;
    /// The backend computes it or the load is refused.
    pub const REQUIRED: u32 = 2;

    /// The model's own arithmetic for the role (the exact path).
    pub const NATIVE: u32 = tenta_core_types::encoding_code::PRECISION_NATIVE;

    /// The entry is computed as asked.
    pub const REASON_HONOURED: u32 = 0;
    /// The backend has no kernel for the asked format of this role.
    pub const REASON_NOT_COMPUTED: u32 = 1;
    /// The role follows another role's answer.
    pub const REASON_COUPLED: u32 = 2;
    /// The engine's weights stream from disk and the format reads resident weights only.
    pub const REASON_WEIGHTS_STREAM: u32 = 3;
    /// The format is built when a drafter attaches, and none has.
    pub const REASON_AWAITING_DRAFTER: u32 = 4;
    /// An exchange needs two devices or more.
    pub const REASON_SINGLE_DEVICE: u32 = 5;
    /// A developer variable beat the plan; the outcome is the variable's. Never a refusal.
    pub const REASON_DEVELOPER_OVERRIDE: u32 = 6;
    /// The backend does not know the role id.
    pub const REASON_UNKNOWN_ROLE: u32 = 7;
    /// The model has no such part (no products of that kind, no recurrent layer).
    pub const REASON_NOT_IN_MODEL: u32 = 8;
    /// The lossy copy the format needs did not fit.
    pub const REASON_NO_ROOM: u32 = 9;

    /// The all-zero slot an out-parameter is armed with, which no admission accepts.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        role: 0,
        requirement: 0,
        encoding: 0,
        reason: 0,
        parameters: [0; 4],
    };

    /// A request for `role` in `encoding`, with `parameters`.
    #[must_use]
    pub const fn request(role: u32, requirement: u32, encoding: u32, parameters: [u64; 4]) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            role,
            requirement,
            encoding,
            reason: 0,
            parameters,
        }
    }

    /// The answer to `asked`: `encoding` and `parameters` computed, `reason` why they differ.
    #[must_use]
    pub const fn answer(asked: &Self, encoding: u32, parameters: [u64; 4], reason: u32) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            role: asked.role,
            requirement: asked.requirement,
            encoding,
            reason,
            parameters,
        }
    }

    /// Whether the answer is the request: the same format and parameters, honoured or beaten by a
    /// developer variable.
    #[must_use]
    pub const fn honoured(&self) -> bool {
        self.reason == Self::REASON_HONOURED || self.reason == Self::REASON_DEVELOPER_OVERRIDE
    }

    /// The reason's word for a line, `None` for one the list does not name.
    #[must_use]
    pub const fn reason_name(reason: u32) -> Option<&'static str> {
        Some(match reason {
            Self::REASON_HONOURED => "honoured",
            Self::REASON_NOT_COMPUTED => "not-computed",
            Self::REASON_COUPLED => "coupled",
            Self::REASON_WEIGHTS_STREAM => "weights-stream",
            Self::REASON_AWAITING_DRAFTER => "no-drafter",
            Self::REASON_SINGLE_DEVICE => "single-device",
            Self::REASON_DEVELOPER_OVERRIDE => "developer-override",
            Self::REASON_UNKNOWN_ROLE => "unknown-role",
            Self::REASON_NOT_IN_MODEL => "not-in-model",
            Self::REASON_NO_ROOM => "no-room",
            _ => return None,
        })
    }

    /// What every entry, asked or answered, holds to: the size, a role id in range, an admitted
    /// encoding, and zero in the parameters a known role gives no meaning.
    fn admit_entry(&self, function: GroupFunction) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer { function };
        crate::plugin::version::admit_struct_size(
            "PrecisionRoleRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.role == 0
            || self.role >= PRECISION_ROLE_LIMIT
            || !tenta_core_types::encoding_code::is_precision_encoding_code(self.encoding)
        {
            return Err(malformed());
        }
        if let Some(meaningful) = precision_role::meaningful_parameters(self.role)
            && self
                .parameters
                .iter()
                .skip(meaningful)
                .any(|value| *value != 0)
        {
            return Err(malformed());
        }
        if self.role == precision_role::PROMPT_PASS && self.encoding != Self::NATIVE {
            return Err(malformed());
        }
        self.admit_activation_storage(function)
    }

    /// **The one spelling of a graph's activation storage** (ADR-0050 amendment of 2026-12-02): an activation role's
    /// `parameters[1]` is `0` (`f32`) or `1` (binary16), and `1` only beside `FP16`; any other value is not a word.
    /// `parameters[2]` is the Conv the binary16 storage starts at (the amendment of 2026-12-04: counted from one, zero the whole
    /// graph, at most `u32::MAX`), and stands only beside storage `1`.
    fn admit_activation_storage(&self, function: GroupFunction) -> PluginResult<()> {
        if matches!(
            self.role,
            precision_role::PROMPT_ACTIVATION | precision_role::DECODE_ACTIVATION
        ) && (self.parameters[1] > 1
            || (self.parameters[1] == 1
                && self.encoding != tenta_core_types::encoding_code::PLAN_FP16)
            || (self.parameters[2] != 0
                && (self.parameters[1] != 1 || u32::try_from(self.parameters[2]).is_err())))
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(())
    }

    /// **The one spelling of the one-budget accounting** (ABI 50): a role `pool-accounting` that is named (requested, or
    /// answered) is `NATIVE` with `parameters[0] = 1`, never a zero. An entry of an effective plan the plan did not name
    /// carries zeros and is not held to it.
    fn admit_pool_accounting(&self, function: GroupFunction) -> PluginResult<()> {
        if self.role == precision_role::POOL_ACCOUNTING
            && (self.encoding != Self::NATIVE || self.parameters[0] != 1)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(())
    }

    /// **The one spelling of a role of host or disk bytes**: a role `kv-host-store` (ABI 50), `move-pool` (ADR-0050
    /// amendment of 2026-11-18) or `kv-disk-store` (ABI 66) is `NATIVE` with a non-zero byte count in `parameters[0]`; the
    /// absent role is the no-store (no-pool, no-disk-tier) case, never a zero. `kv-disk-store`'s `parameters[1]` is a
    /// seal the list names (ADR-0050 amendment of 2026-11-23).
    fn admit_host_bytes(&self, function: GroupFunction) -> PluginResult<()> {
        if (self.role == precision_role::KV_HOST_STORE
            || self.role == precision_role::MOVE_POOL
            || self.role == precision_role::KV_DISK_STORE)
            && (self.encoding != Self::NATIVE || self.parameters[0] == 0)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        if self.role == precision_role::HOST_REGISTRATIONS
            && (self.encoding != Self::NATIVE
                || self.parameters[0] == 0
                || self.parameters[1] > self.parameters[0])
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        if self.role == precision_role::KV_DISK_STORE
            && !matches!(
                self.parameters[1],
                precision_role::KV_DISK_SEAL_NONE | precision_role::KV_DISK_SEAL_AES_256_GCM
            )
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(())
    }
}

/// **A requested plan, checked before it crosses (ABI 22)** by this one function on both sides: one
/// to [`PRECISION_PLAN_MAX_ROLES`] entries, roles strictly increasing, each preferred or required,
/// reason zero, an admitted encoding, `weight-storage` and `prompt-pass` only `NATIVE`, and zero in
/// every parameter a known role gives no meaning. Which formats the backend computes is its own to
/// answer.
pub fn admit_precision_plan(
    plan: &[PrecisionRoleRepr],
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if plan.is_empty() || plan.len() > PRECISION_PLAN_MAX_ROLES {
        return Err(malformed());
    }
    for (index, entry) in plan.iter().enumerate() {
        entry.admit_entry(function)?;
        entry.admit_pool_accounting(function)?;
        entry.admit_host_bytes(function)?;
        // The pass's second word is the backend's to answer (the grid a reused prefix ends on),
        // never the host's to ask.
        if entry.role == precision_role::PROMPT_PASS && entry.parameters[1] != 0 {
            return Err(malformed());
        }
        if !matches!(
            entry.requirement,
            PrecisionRoleRepr::PREFERRED | PrecisionRoleRepr::REQUIRED
        ) || entry.reason != 0
            || (matches!(
                entry.role,
                precision_role::WEIGHT_STORAGE
                    | precision_role::LONE_DECODE_ROW
                    | precision_role::DRAFTER_LANE
                    | precision_role::DELTA_RULE_PRODUCT
            ) && entry.encoding != PrecisionRoleRepr::NATIVE)
            || (entry.role == precision_role::DRAFTER_LANE && entry.parameters[0] == 0)
            || (entry.role == precision_role::WEIGHT_COPY && !weight_copy_spelled(entry))
        {
            return Err(malformed());
        }
        if index > 0
            && plan
                .get(index - 1)
                .is_some_and(|before| before.role >= entry.role)
        {
            return Err(malformed());
        }
    }
    Ok(())
}

/// **`weight-copy` as it may be asked** (ADR-0050 amendment of 2026-12-12): `Q8_0` blocks copied from `BF16`, a
/// scope of one or both defined bits; or of `Q8_0` blocks, the prompt's projections alone (amendment of 2026-12-26).
fn weight_copy_spelled(entry: &PrecisionRoleRepr) -> bool {
    entry.encoding == tenta_core_types::encoding_code::PLAN_Q8_BLOCKS
        && match entry.parameters {
            [from, precision_role::WEIGHT_COPY_PROMPT, ..] => {
                from == u64::from(tenta_core_types::encoding_code::PLAN_Q8_BLOCKS)
            }
            [from, scope, ..] => {
                from == u64::from(tenta_core_types::encoding_code::PLAN_BF16)
                    && scope != 0
                    && scope & !precision_role::WEIGHT_COPY_SCOPES == 0
            }
        }
}

/// **The answer to a `set_precision_plan`, held to the request (ABI 22)**: one entry per request,
/// the same role and requirement in the same order, admitted encodings, an entry answered honoured
/// computing exactly the request's encoding and named parameters, and a required entry either
/// honoured, beaten by a developer variable, or waiting for the word that decides it (a drafter's
/// attach). A backend that could not honour a required entry refuses the call instead; an `OK`
/// answer that says otherwise breaks the contract.
pub fn admit_precision_answer(
    request: &[PrecisionRoleRepr],
    answer: &[PrecisionRoleRepr],
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if request.len() != answer.len() {
        return Err(malformed());
    }
    for (asked, answered) in request.iter().zip(answer) {
        answered.admit_entry(function)?;
        if answered.role != asked.role || answered.requirement != asked.requirement {
            return Err(malformed());
        }
        // **An answer that says honoured computes what was asked** (review L3): the same encoding,
        // and every parameter the request named; a parameter it left zero is the backend's.
        if answered.reason == PrecisionRoleRepr::REASON_HONOURED
            && (answered.encoding != asked.encoding
                || asked
                    .parameters
                    .iter()
                    .zip(answered.parameters)
                    .any(|(wanted, got)| *wanted != 0 && *wanted != got))
        {
            return Err(malformed());
        }
        if asked.requirement == PrecisionRoleRepr::REQUIRED
            && !answered.honoured()
            && answered.reason != PrecisionRoleRepr::REASON_AWAITING_DRAFTER
        {
            return Err(malformed());
        }
    }
    Ok(())
}

/// **A sealed model's effective plan, as `get_precision_plan` answers it (ABI 22)**: at most
/// [`PRECISION_PLAN_MAX_ROLES`] admitted entries, roles strictly increasing, each requirement one
/// of the three words. Whether a required entry was honoured is the host's to decide from it.
pub fn admit_effective_plan(
    plan: &[PrecisionRoleRepr],
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if plan.len() > PRECISION_PLAN_MAX_ROLES {
        return Err(malformed());
    }
    for (index, entry) in plan.iter().enumerate() {
        entry.admit_entry(function)?;
        if entry.requirement != PrecisionRoleRepr::UNNAMED {
            entry.admit_pool_accounting(function)?;
        }
        if entry.requirement > PrecisionRoleRepr::REQUIRED
            || (index > 0
                && plan
                    .get(index - 1)
                    .is_some_and(|before| before.role >= entry.role))
        {
            return Err(malformed());
        }
    }
    Ok(())
}

/// **What a backend computes for one plan role (ABI 22, group 24)**, laid out as the ABI 18
/// capability row: the fixed codes' bits, the registry codes' bits, the native flag, and the bounds
/// of the role's first parameter.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      role
/// 12      4      flags (bit 0: NATIVE)
/// 16      8      fixed_encodings
/// 24      64     registry_encodings
/// 88      8      parameter_min
/// 96      8      parameter_max
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PrecisionCapabilityRepr {
    pub struct_size: usize,
    pub role: u32,
    pub flags: u32,
    pub fixed_encodings: u64,
    pub registry_encodings: [u64; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS],
    pub parameter_min: u64,
    pub parameter_max: u64,
}

impl PrecisionCapabilityRepr {
    /// The backend computes the model's own arithmetic for the role. Every row sets it.
    pub const FLAG_NATIVE: u32 = 1;

    /// The all-zero slot an out-parameter is armed with, which [`Self::admit`] refuses.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        role: 0,
        flags: 0,
        fixed_encodings: 0,
        registry_encodings: [0; tenta_core_types::encoding_code::REGISTRY_ENCODING_WORDS],
        parameter_min: 0,
        parameter_max: 0,
    };

    /// A row for `role` computing only the native path.
    #[must_use]
    pub const fn native(role: u32) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            role,
            flags: Self::FLAG_NATIVE,
            ..Self::UNWRITTEN
        }
    }

    /// This row with `code` advertised too; a code that is no plan encoding is left out.
    #[must_use]
    pub fn with(mut self, code: u32) -> Self {
        if code == PrecisionRoleRepr::NATIVE
            || !tenta_core_types::encoding_code::is_precision_encoding_code(code)
        {
            return self;
        }
        if code < tenta_core_types::encoding_code::FIXED_ENCODING_CODES {
            self.fixed_encodings |= 1 << code;
        } else if let Some((word, bit)) =
            tenta_core_types::encoding_code::registry_capability_bit(code)
            && let Some(bits) = self.registry_encodings.get_mut(word)
        {
            *bits |= 1 << bit;
        }
        self
    }

    /// This row with its first parameter bounded to `min..=max`.
    #[must_use]
    pub const fn with_parameter(mut self, min: u64, max: u64) -> Self {
        self.parameter_min = min;
        self.parameter_max = max;
        self
    }

    /// Whether the row computes `code` (`NATIVE` by its flag).
    #[must_use]
    pub fn computes(&self, code: u32) -> bool {
        if code == PrecisionRoleRepr::NATIVE {
            return self.flags & Self::FLAG_NATIVE != 0;
        }
        tenta_core_types::encoding_code::precision_advertises(
            self.fixed_encodings,
            &self.registry_encodings,
            code,
        )
    }

    /// Admits one row: the size, a role in range, the native flag and no other, every advertised
    /// bit a plan encoding, and ordered parameter bounds.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetPrecisionCapabilities,
        };
        crate::plugin::version::admit_struct_size(
            "PrecisionCapabilityRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.role == 0
            || self.role >= PRECISION_ROLE_LIMIT
            || self.flags != Self::FLAG_NATIVE
            || self.parameter_min > self.parameter_max
        {
            return Err(malformed());
        }
        for code in 0..64_u32 {
            if self.fixed_encodings & (1 << code) != 0
                && !tenta_core_types::encoding_code::is_precision_encoding_code(code)
            {
                return Err(malformed());
            }
        }
        for (word, bits) in self.registry_encodings.iter().enumerate() {
            for bit in 0..64_u32 {
                if bits & (1 << bit) != 0 {
                    let code = tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE
                        + 64 * word as u32
                        + bit;
                    if !tenta_core_types::encoding_code::is_precision_encoding_code(code) {
                        return Err(malformed());
                    }
                }
            }
        }
        Ok(())
    }
}

/// **A backend's capability answer (ABI 22)**: at most [`PRECISION_PLAN_MAX_ROLES`] admitted rows,
/// roles strictly increasing.
pub fn admit_precision_capabilities(rows: &[PrecisionCapabilityRepr]) -> PluginResult<()> {
    if rows.len() > PRECISION_PLAN_MAX_ROLES {
        return Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetPrecisionCapabilities,
        });
    }
    for (index, row) in rows.iter().enumerate() {
        row.admit()?;
        if index > 0
            && rows
                .get(index - 1)
                .is_some_and(|before| before.role >= row.role)
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetPrecisionCapabilities,
            });
        }
    }
    Ok(())
}

// ---- the tensor-parallel span (ABI 23, group 25) ------------------------------------------------

/// The fewest ranks a `span_tensor` names (ABI 23, group 25): one card is no group.
pub const TENSOR_SPAN_MIN_RANKS: usize = 2;

/// **The most ranks a `span_tensor` names and a `get_tensor_placement` answers for** (ABI 23, group
/// 25): the device span's [`DEVICE_SPAN_MAX_STAGES`], since a tensor group's ranks are the stages
/// `get_stage_ledger` answers. A bound on every call, worker frame and per-rank table of the group:
/// thirty-two since ABI 24, eight before it.
pub const TENSOR_SPAN_MAX_RANKS: usize = DEVICE_SPAN_MAX_STAGES;

/// **The most links a `get_tensor_links` answers**: one a pair of ranks of the widest group,
/// `n · (n − 1) / 2` at [`TENSOR_SPAN_MAX_RANKS`] — 496 since ABI 24, twenty-eight before it.
pub const TENSOR_LINKS_MAX: usize = TENSOR_SPAN_MAX_RANKS * (TENSOR_SPAN_MAX_RANKS - 1) / 2;

/// **One rank of a tensor-parallel group (ABI 23, group 25)**: the device that runs it.
///
/// The ranks of a `span_tensor` are its list's order: rank zero is the device the load was begun on
/// and answers the rows; every rank runs every layer and holds its shards of the split tensors and
/// every replicated tensor (ADR-0049).
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       16     device: DeviceHandle
/// 24      8      pool_bytes
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct TensorRankRepr {
    pub struct_size: usize,
    pub device: DeviceHandle,
    /// The byte budget of this rank's own card (ABI 94), or zero for the workspace policy's `pool_value`
    /// ([`admit_rank_pools`]).
    pub pool_bytes: u64,
}

impl TensorRankRepr {
    /// The rank `device` runs.
    #[must_use]
    pub const fn new(device: DeviceHandle) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            device,
            pool_bytes: 0,
        }
    }

    /// The rank `device` runs under a byte budget of its own card.
    #[must_use]
    pub const fn with_pool(device: DeviceHandle, pool_bytes: u64) -> Self {
        let mut rank = Self::new(device);
        rank.pool_bytes = pool_bytes;
        rank
    }

    /// Admits what one rank says without the others: the size and a device that is not null. Its budget is held to the
    /// policy ([`admit_rank_pools`]). Whether the device is open on this backend is the backend's to check.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::SpanTensor,
        };
        crate::plugin::version::admit_struct_size(
            "TensorRankRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.device.is_null() {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **The byte budgets a group's ranks name (ABI 94)**, held by this one function on both sides, where the load's workspace
/// policy is known: each rank names none, or under [`WorkspacePolicyRepr::POOL_ONE_BUDGET`] at least the policy's
/// `pool_value`, which stays the least of all ranks. A backend refuses by name a figure its engine does not read.
pub fn admit_rank_pools(
    ranks: &[TensorRankRepr],
    policy: &WorkspacePolicyRepr,
) -> PluginResult<()> {
    let one_budget = policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET;
    let held = |bytes: u64| bytes == 0 || (one_budget && bytes >= policy.pool_value);
    match ranks.iter().all(|rank| held(rank.pool_bytes)) {
        true => Ok(()),
        false => Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::SpanTensor,
        }),
    }
}

/// **What a `span_tensor` may name, checked before the call (ABI 23)**, by this one function on
/// both sides of the boundary: [`TENSOR_SPAN_MIN_RANKS`] to [`TENSOR_SPAN_MAX_RANKS`] admitted ranks,
/// no device named twice. The loading device, the devices this backend has open and whether its
/// engines run the group are the backend's to check.
pub fn admit_tensor_span(ranks: &[TensorRankRepr]) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer {
        function: GroupFunction::SpanTensor,
    };
    if !(TENSOR_SPAN_MIN_RANKS..=TENSOR_SPAN_MAX_RANKS).contains(&ranks.len()) {
        return Err(malformed());
    }
    for (index, rank) in ranks.iter().enumerate() {
        rank.admit()?;
        if ranks
            .get(..index)
            .unwrap_or(&[])
            .iter()
            .any(|seen| seen.device == rank.device)
        {
            return Err(malformed());
        }
    }
    Ok(())
}

/// **The question a `get_tensor_placement` answers (ABI 23, group 25)**: a group of `ranks` cards
/// holding a model's cache in an encoding pair, for `seats` seats over `positions` positions, its
/// prompt pass `chunk_tokens` rows (ABI 14's `working_set_bytes`) — or, beside a nonempty plan, zero
/// and the plan's pass (ABI 22's `plan_working_set_bytes`).
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      ranks
/// 12      4      key_encoding (KvBlockBytesRepr tag)
/// 16      4      value_encoding
/// 20      4      reserved (zero)
/// 24      8      seats
/// 32      8      positions
/// 40      8      chunk_tokens
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct TensorPlacementQueryRepr {
    pub struct_size: usize,
    pub ranks: u32,
    pub key_encoding: u32,
    pub value_encoding: u32,
    /// Must be zero.
    pub reserved: u32,
    pub seats: u64,
    pub positions: u64,
    pub chunk_tokens: u64,
}

impl TensorPlacementQueryRepr {
    /// The question for a group of `ranks` in the pair `(key, value)`, at `seats`, `positions` and
    /// `chunk_tokens` (zero beside a plan).
    #[must_use]
    pub const fn new(
        ranks: u32,
        (key_encoding, value_encoding): (u32, u32),
        seats: u64,
        positions: u64,
        chunk_tokens: u64,
    ) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            ranks,
            key_encoding,
            value_encoding,
            reserved: 0,
            seats,
            positions,
            chunk_tokens,
        }
    }

    /// **Refuses a question that is not one**, by this one function on both sides: a wrong size,
    /// a group of fewer than [`TENSOR_SPAN_MIN_RANKS`] or more than [`TENSOR_SPAN_MAX_RANKS`], an
    /// encoding tag the ABI does not define, a reserved word that is not zero, no seat or position,
    /// and a pass that is not the plan's (`planned`: zero beside a plan, nonzero without one).
    pub fn admit(&self, planned: bool) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetTensorPlacement,
        };
        crate::plugin::version::admit_struct_size(
            "TensorPlacementQueryRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let ranks = usize::try_from(self.ranks).unwrap_or(usize::MAX);
        if !(TENSOR_SPAN_MIN_RANKS..=TENSOR_SPAN_MAX_RANKS).contains(&ranks)
            || !KvBlockBytesRepr::defines(self.key_encoding)
            || !KvBlockBytesRepr::defines(self.value_encoding)
            || self.reserved != 0
            || self.seats == 0
            || self.positions == 0
            || (self.chunk_tokens == 0) != planned
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **What one rank of a tensor group holds before anything is loaded (ABI 23, group 25)**: the
/// layout its group's attention takes, the key heads and sequence slices its cache row holds, what a
/// block of the group's one pool costs it, its weights, its exchange and its working set — every
/// figure the host's span ledger charges a card, answered by the backend that cuts the card instead
/// of guessed by the host from the shape (ADR-0049 decision 10).
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      rank
/// 12      4      layout (WHOLE, KEY_HEADS, GRID)
/// 16      4      whole_reason (zero unless WHOLE)
/// 20      4      cached_key_heads
/// 24      4      key_groups (a grid's g, one otherwise)
/// 28      4      slices (a grid's s, one otherwise)
/// 32      8      cache_bytes_per_block
/// 40      8      weight_bytes
/// 48      8      exchange_bytes
/// 56      8      working_allocations
/// 64      8      working_bytes
/// 72      8      working_budgeted
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct TensorPlacementRepr {
    pub struct_size: usize,
    /// The rank this answers for, its index in the answer.
    pub rank: u32,
    /// How the group's attention is laid out ([`Self::LAYOUT_WHOLE`] and the two after it).
    pub layout: u32,
    /// Why the attention stays whole ([`Self::WHOLE_SHAPE`] and the reasons after it); zero for a
    /// split layout.
    pub whole_reason: u32,
    /// The key heads this rank's cache row holds.
    pub cached_key_heads: u32,
    /// A grid's key-head groups `g`; one for any other layout.
    pub key_groups: u32,
    /// The sequence slices a grid's rank holds one of, `s`; one for any other layout.
    pub slices: u32,
    /// What one block of the group's one pool costs this rank in one cached layer, its key and value
    /// halves together, rounded up: the whole block over the key heads it does not cache and the
    /// slices it does not hold.
    pub cache_bytes_per_block: u64,
    /// The weight bytes this rank holds: its shards of the split tensors and every replicated one.
    pub weight_bytes: u64,
    /// What this rank holds for the group's exchange (slots, signals, the head's buffer).
    pub exchange_bytes: u64,
    /// The working set a rank of this group opens, as [`WorkingSetRepr`] counts it: how many
    /// allocations, their bytes as the ledger counts them, and what a budget is charged for them.
    pub working_allocations: u64,
    pub working_bytes: u64,
    pub working_budgeted: u64,
}

impl TensorPlacementRepr {
    /// Every card attends every head and caches every key head.
    pub const LAYOUT_WHOLE: u32 = 1;
    /// Each card its floor share of the key heads and the query heads that read them.
    pub const LAYOUT_KEY_HEADS: u32 = 2;
    /// Key-head groups by sequence slices (ADR-0049 decision 3).
    pub const LAYOUT_GRID: u32 = 3;

    /// Whole: a shape no split program is emitted for.
    pub const WHOLE_SHAPE: u32 = 1;
    /// Whole: a narrow cache.
    pub const WHOLE_NARROW_CACHE: u32 = 2;
    /// Whole: a diagnostic keeps it whole.
    pub const WHOLE_DIAGNOSTIC: u32 = 3;
    /// Whole: a share no program is emitted for.
    pub const WHOLE_SHARE: u32 = 4;
    /// Whole: a grid needs the half-precision cache.
    pub const WHOLE_GRID_CACHE: u32 = 5;
    /// Whole: the engine has no grid programs.
    pub const WHOLE_GRID_ENGINE: u32 = 6;
    /// Whole: a grid slice would project no unit of the output projection.
    pub const WHOLE_GRID_OUTPUT: u32 = 7;
    /// Whole: the grid's asked slices do not divide the group.
    pub const WHOLE_GRID_SLICES: u32 = 8;
    /// Whole: a grid of more slices than one merge folds (ABI 24).
    pub const WHOLE_GRID_MERGE: u32 = 9;

    /// The all-zero slot an out-parameter is armed with, which no admission accepts.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        rank: 0,
        layout: 0,
        whole_reason: 0,
        cached_key_heads: 0,
        key_groups: 0,
        slices: 0,
        cache_bytes_per_block: 0,
        weight_bytes: 0,
        exchange_bytes: 0,
        working_allocations: 0,
        working_bytes: 0,
        working_budgeted: 0,
    };

    /// The layout's word on a line, `None` for a tag the ABI does not define.
    #[must_use]
    pub const fn layout_name(layout: u32) -> Option<&'static str> {
        Some(match layout {
            Self::LAYOUT_WHOLE => "whole",
            Self::LAYOUT_KEY_HEADS => "key-heads",
            Self::LAYOUT_GRID => "grid",
            _ => return None,
        })
    }

    /// The whole layout's reason as the startup line spells it, `None` for one the ABI does not
    /// define.
    #[must_use]
    pub const fn whole_reason_name(reason: u32) -> Option<&'static str> {
        Some(match reason {
            Self::WHOLE_SHAPE => "shape-has-no-split-program",
            Self::WHOLE_NARROW_CACHE => "narrow-cache",
            Self::WHOLE_DIAGNOSTIC => "diagnostic",
            Self::WHOLE_SHARE => "share-has-no-program",
            Self::WHOLE_GRID_CACHE => "grid-needs-half-cache",
            Self::WHOLE_GRID_ENGINE => "grid-has-no-dense-programs",
            Self::WHOLE_GRID_OUTPUT => "grid-slice-without-output",
            Self::WHOLE_GRID_SLICES => "grid-slices-do-not-divide",
            Self::WHOLE_GRID_MERGE => "grid-slices-past-merge",
            _ => return None,
        })
    }
}

/// **A `get_tensor_placement` answer, held to its question (ABI 23)** by this one function on both
/// sides: one admitted entry per rank of the question's group, in rank order; every rank the same
/// layout, reason, grid, exchange and working set; a whole layout's reason defined and every rank
/// caching all `kv_heads`; a key-head layout's ranks caching `kv_heads` between them, one slice each;
/// a grid's `key_groups · slices` the group, at least two slices; a working set of at least one
/// allocation and no fewer bytes than allocations; and no rank that holds nothing.
pub fn admit_tensor_placement(
    query: &TensorPlacementQueryRepr,
    kv_heads: u64,
    answer: &[TensorPlacementRepr],
) -> PluginResult<()> {
    use TensorPlacementRepr as Rank;
    let malformed = || PluginRefusal::MalformedBuffer {
        function: GroupFunction::GetTensorPlacement,
    };
    let ranks = usize::try_from(query.ranks).map_err(|_| malformed())?;
    let first = answer.first().ok_or_else(malformed)?;
    if answer.len() != ranks {
        return Err(malformed());
    }
    let mut cached_between = 0_u64;
    for (index, rank) in answer.iter().enumerate() {
        crate::plugin::version::admit_struct_size(
            "TensorPlacementRepr",
            std::mem::size_of::<Rank>(),
            rank.struct_size,
        )
        .map_err(|_| malformed())?;
        let same = (
            rank.layout,
            rank.whole_reason,
            rank.key_groups,
            rank.slices,
            rank.exchange_bytes,
            rank.working_allocations,
            rank.working_bytes,
            rank.working_budgeted,
        ) == (
            first.layout,
            first.whole_reason,
            first.key_groups,
            first.slices,
            first.exchange_bytes,
            first.working_allocations,
            first.working_bytes,
            first.working_budgeted,
        );
        if usize::try_from(rank.rank).ok() != Some(index)
            || !same
            || rank.weight_bytes == 0
            || rank.exchange_bytes == 0
            || rank.working_allocations == 0
            || rank.working_bytes < rank.working_allocations
            || u64::from(rank.cached_key_heads) > kv_heads
            || (kv_heads > 0 && (rank.cached_key_heads == 0 || rank.cache_bytes_per_block == 0))
        {
            return Err(malformed());
        }
        let layout_holds = match rank.layout {
            Rank::LAYOUT_WHOLE => {
                Rank::whole_reason_name(rank.whole_reason).is_some()
                    && rank.key_groups == 1
                    && rank.slices == 1
                    && u64::from(rank.cached_key_heads) == kv_heads
            }
            Rank::LAYOUT_KEY_HEADS => {
                rank.whole_reason == 0 && rank.key_groups == 1 && rank.slices == 1
            }
            Rank::LAYOUT_GRID => {
                rank.whole_reason == 0
                    && rank.slices >= 2
                    && u64::from(rank.key_groups) * u64::from(rank.slices) == u64::from(query.ranks)
            }
            _ => false,
        };
        if !layout_holds {
            return Err(malformed());
        }
        cached_between += u64::from(rank.cached_key_heads);
    }
    if first.layout == Rank::LAYOUT_KEY_HEADS && cached_between != kv_heads {
        return Err(malformed());
    }
    Ok(())
}

/// **One measured link between two ranks of a sealed tensor group (ABI 23, group 25)**: the road
/// partials take between them and, when the backend timed it at load (ADR-0049 decision 9's startup
/// measurement), one signalled hop and the rate one way.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      rank_a
/// 12      4      rank_b (rank_a < rank_b)
/// 16      4      road (PEER, HOST, SAME_CARD)
/// 20      4      measured (zero or one)
/// 24      8      latency_ns (zero unless measured)
/// 32      8      bytes_per_second (zero unless measured)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct TensorLinkRepr {
    pub struct_size: usize,
    pub rank_a: u32,
    pub rank_b: u32,
    pub road: u32,
    pub measured: u32,
    pub latency_ns: u64,
    pub bytes_per_second: u64,
}

impl TensorLinkRepr {
    /// Each card maps the other's memory.
    pub const ROAD_PEER: u32 = 1;
    /// Through host memory: the peer mapping was refused or a diagnostic forced it.
    pub const ROAD_HOST: u32 = 2;
    /// Two ranks on one card (emulated ranks, a diagnostic): no machine's link.
    pub const ROAD_SAME_CARD: u32 = 3;
    /// **The two ranks run in different plugin instances** (ABI 25, group 27): their partials are
    /// staged through host memory and moved by the host over its exchange link (another process,
    /// and by the same wire another machine). A member answers it, measured, for a pair of one of
    /// its own ranks and a remote one, and unmeasured for a pair of two ranks it does not run.
    pub const ROAD_REMOTE: u32 = 4;

    /// The all-zero slot an out-parameter is armed with, which no admission accepts.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        rank_a: 0,
        rank_b: 0,
        road: 0,
        measured: 0,
        latency_ns: 0,
        bytes_per_second: 0,
    };

    /// The road's word on a line, `None` for a tag the ABI does not define.
    #[must_use]
    pub const fn road_name(road: u32) -> Option<&'static str> {
        Some(match road {
            Self::ROAD_PEER => "peer",
            Self::ROAD_HOST => "host",
            Self::ROAD_SAME_CARD => "same-card",
            Self::ROAD_REMOTE => "remote",
            _ => return None,
        })
    }
}

/// **A `get_tensor_links` answer (ABI 23)**, by this one function on both sides: nothing for a
/// model that is not a tensor group, or exactly one link a pair of the ranks of a group of two to
/// [`TENSOR_SPAN_MAX_RANKS`], in the order `(0, 1), (0, 2), .., (n − 2, n − 1)`, each with a road
/// the ABI defines and figures that are both positive when measured and both zero when not.
pub fn admit_tensor_links(links: &[TensorLinkRepr]) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer {
        function: GroupFunction::GetTensorLinks,
    };
    if links.is_empty() {
        return Ok(());
    }
    let ranks = (TENSOR_SPAN_MIN_RANKS..=TENSOR_SPAN_MAX_RANKS)
        .find(|ranks| ranks * (ranks - 1) / 2 == links.len())
        .ok_or_else(malformed)?;
    let pairs = (0..ranks).flat_map(|a| (a + 1..ranks).map(move |b| (a, b)));
    for (link, (a, b)) in links.iter().zip(pairs) {
        crate::plugin::version::admit_struct_size(
            "TensorLinkRepr",
            std::mem::size_of::<TensorLinkRepr>(),
            link.struct_size,
        )
        .map_err(|_| malformed())?;
        let figures = match link.measured {
            0 => link.latency_ns == 0 && link.bytes_per_second == 0,
            1 => link.latency_ns > 0 && link.bytes_per_second > 0,
            _ => false,
        };
        if (link.rank_a as usize, link.rank_b as usize) != (a, b)
            || TensorLinkRepr::road_name(link.road).is_none()
            || !figures
        {
            return Err(malformed());
        }
    }
    Ok(())
}

// ---- the composition of a sealed model (ABI 24, group 26) --------------------------------------

/// The deepest canonical depth a composition names: `2^6` pieces, as many as the partition core's
/// widest group has ranks.
pub const TENSOR_COMPOSITION_MAX_DEPTH: u32 = 6;

/// **What a sealed model is composed as (ABI 24, group 26)**: the facts of its composition that
/// decide its arithmetic, as the backend's load settled them — the tensor group's size, its attention
/// layout and grid, how its partials are summed, the canonical depth its MXFP4 contractions are cut
/// at, the exchange algorithm each pass class runs and the precision partials cross in (ADR-0049
/// decision 10). A host records them with the model's pinned versions, so that a result or a cache
/// keyed by those versions never mixes two compositions of one model.
///
/// A model that is no tensor group — one card, or a span of layer stages, each layer whole on one
/// card — answers `ranks` one and every other field zero but `canonical_depth`.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      ranks (one for a model that is no group)
/// 12      4      layout (TensorPlacementRepr LAYOUT_*; zero for no group)
/// 16      4      key_groups (a grid's g, one otherwise; zero for no group)
/// 20      4      slices (a grid's s, one otherwise; zero for no group)
/// 24      4      sum_rule (SUM_PAIR, SUM_RANK_TREE, SUM_NANO_HOST; zero for no group)
/// 28      4      canonical_depth (the MXFP4 contractions' cut, 2^d pieces)
/// 32      4      step_exchange (EXCHANGE_*: one-token passes)
/// 36      4      verify_exchange (a verify pass's rows)
/// 40      4      chunk_exchange (the widest prompt chunk)
/// 44      4      exchange_encoding (NumericRegistry code: F32 0, BF16 1, FP16 2 or FP8 E4M3 72)
/// 48      4      exchange_block (features under one scale: zero for F32, 16 for E4M3)
/// 52      4      reserved (zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct TensorCompositionRepr {
    pub struct_size: usize,
    pub ranks: u32,
    pub layout: u32,
    pub key_groups: u32,
    pub slices: u32,
    pub sum_rule: u32,
    pub canonical_depth: u32,
    pub step_exchange: u32,
    pub verify_exchange: u32,
    pub chunk_exchange: u32,
    pub exchange_encoding: u32,
    pub exchange_block: u32,
    /// Must be zero.
    pub reserved: u32,
}

impl TensorCompositionRepr {
    /// A pair's `partial + received`, exact in both directions.
    pub const SUM_PAIR: u32 = 1;
    /// The balanced rank tree over the rank indices (ADR-0049 rule 2), past a pair.
    pub const SUM_RANK_TREE: u32 = 2;
    /// NemoChonk Nano's sum over a pair: the host adds the partials in the shared schedule's slice and routed expert
    /// order (ADR-0049 amendment of 2026-12-23).
    pub const SUM_NANO_HOST: u32 = 3;

    /// A pair's mirrored one-shot road, which a pair keeps by rule.
    pub const EXCHANGE_PAIR: u32 = 1;
    /// Every card writes its partial into every peer.
    pub const EXCHANGE_ONE_SHOT: u32 = 2;
    /// Reduce-scatter, then all-gather (ADR-0049 decision 5).
    pub const EXCHANGE_TWO_SHOT: u32 = 3;
    /// Both cards' partials are collected in host memory, where [`Self::SUM_NANO_HOST`] adds them.
    pub const EXCHANGE_NANO_HOST: u32 = 4;

    /// The exact exchange's encoding: `f32`, fixed code 0.
    pub const ENCODING_F32: u32 = 0;
    /// The exchange in 16 bits: every partial rounded to BF16 (fixed code 1), summed in `f32`.
    pub const ENCODING_BF16: u32 = 1;
    /// The exchange in 16 bits: every partial rounded to FP16 (fixed code 2), summed in `f32`.
    pub const ENCODING_F16: u32 = tenta_core_types::encoding_code::PLAN_FP16;
    /// The lossy exchange's encoding: FP8 E4M3 codes under one scale a block (S19's level 2).
    pub const ENCODING_E4M3: u32 = tenta_core_types::encoding_code::PLAN_FP8_E4M3;
    /// The features under one scale of the E4M3 exchange.
    pub const E4M3_BLOCK: u32 = 16;

    /// The all-zero slot an out-parameter is armed with, which no admission accepts.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        ranks: 0,
        layout: 0,
        key_groups: 0,
        slices: 0,
        sum_rule: 0,
        canonical_depth: 0,
        step_exchange: 0,
        verify_exchange: 0,
        chunk_exchange: 0,
        exchange_encoding: 0,
        exchange_block: 0,
        reserved: 0,
    };

    /// **NemoChonk Nano over a pair of cards**: a grid of one key group by two slices, summed on the host in `f32`. The
    /// one composition that may name [`Self::SUM_NANO_HOST`] or [`Self::EXCHANGE_NANO_HOST`] (ADR-0049 amendment of
    /// 2026-12-23). The verify and chunk fields say where such a pass would add, not that the model runs one.
    pub const NANO_HOST_PAIR: Self = Self {
        struct_size: std::mem::size_of::<Self>(),
        ranks: 2,
        layout: TensorPlacementRepr::LAYOUT_GRID,
        key_groups: 1,
        slices: 2,
        sum_rule: Self::SUM_NANO_HOST,
        canonical_depth: 0,
        step_exchange: Self::EXCHANGE_NANO_HOST,
        verify_exchange: Self::EXCHANGE_NANO_HOST,
        chunk_exchange: Self::EXCHANGE_NANO_HOST,
        exchange_encoding: Self::ENCODING_F32,
        exchange_block: 0,
        reserved: 0,
    };

    /// **The composition of a model that is no tensor group**, its contractions cut at `depth`.
    #[must_use]
    pub const fn single(canonical_depth: u32) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            ranks: 1,
            canonical_depth,
            ..Self::UNWRITTEN
        }
    }

    /// Whether this is a tensor group's composition (more than one rank).
    #[must_use]
    pub const fn is_group(&self) -> bool {
        self.ranks > 1
    }

    /// The sum rule's word on a line, `None` for a tag the ABI does not define.
    #[must_use]
    pub const fn sum_name(sum: u32) -> Option<&'static str> {
        Some(match sum {
            Self::SUM_PAIR => "pair",
            Self::SUM_RANK_TREE => "rank-tree",
            Self::SUM_NANO_HOST => "nano-host",
            _ => return None,
        })
    }

    /// The exchange algorithm's word on a line, `None` for a tag the ABI does not define.
    #[must_use]
    pub const fn exchange_name(exchange: u32) -> Option<&'static str> {
        Some(match exchange {
            Self::EXCHANGE_PAIR => "pair",
            Self::EXCHANGE_ONE_SHOT => "one-shot",
            Self::EXCHANGE_TWO_SHOT => "two-shot",
            Self::EXCHANGE_NANO_HOST => "nano-host",
            _ => return None,
        })
    }

    /// The exchange precision's word on a line, `None` for a pair of fields the ABI does not define.
    #[must_use]
    pub const fn precision_name(encoding: u32, block: u32) -> Option<&'static str> {
        Some(match (encoding, block) {
            (Self::ENCODING_F32, 0) => "f32",
            (Self::ENCODING_BF16, 0) => "bf16",
            (Self::ENCODING_F16, 0) => "f16",
            (Self::ENCODING_E4M3, Self::E4M3_BLOCK) => "e4m3-block16",
            _ => return None,
        })
    }

    /// **Admits one composition (ABI 24)**, by this one function on both sides: the size, the zero
    /// reserved word and a canonical depth of at most [`TENSOR_COMPOSITION_MAX_DEPTH`]; a model that
    /// is no group answering one rank and every other field zero; a group of
    /// [`TENSOR_SPAN_MIN_RANKS`] to [`TENSOR_SPAN_MAX_RANKS`] answering a layout the ABI defines (a
    /// whole or key-head layout one group by one slice, a grid's `key_groups · slices` the group with
    /// at least two slices), a pair's sum and road for a pair and the rank tree with one-shot or
    /// two-shot past it, in every pass class, and an exchange precision the ABI defines. The one exception is
    /// [`Self::NANO_HOST_PAIR`], admitted whole: its sum and exchange tags are refused in any other composition.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetTensorComposition,
        };
        crate::plugin::version::admit_struct_size(
            "TensorCompositionRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.reserved != 0 || self.canonical_depth > TENSOR_COMPOSITION_MAX_DEPTH {
            return Err(malformed());
        }
        if self.ranks == 1 {
            return if Self::single(self.canonical_depth) == *self {
                Ok(())
            } else {
                Err(malformed())
            };
        }
        if *self == Self::NANO_HOST_PAIR {
            return Ok(());
        }
        let ranks = usize::try_from(self.ranks).map_err(|_| malformed())?;
        if !(TENSOR_SPAN_MIN_RANKS..=TENSOR_SPAN_MAX_RANKS).contains(&ranks) {
            return Err(malformed());
        }
        let layout = match self.layout {
            TensorPlacementRepr::LAYOUT_WHOLE | TensorPlacementRepr::LAYOUT_KEY_HEADS => {
                self.key_groups == 1 && self.slices == 1
            }
            TensorPlacementRepr::LAYOUT_GRID => {
                self.slices >= 2
                    && u64::from(self.key_groups) * u64::from(self.slices) == u64::from(self.ranks)
            }
            _ => false,
        };
        let pair = ranks == 2;
        let exchanges = [
            self.step_exchange,
            self.verify_exchange,
            self.chunk_exchange,
        ];
        let roads = exchanges.iter().all(|exchange| {
            if pair {
                *exchange == Self::EXCHANGE_PAIR
            } else {
                matches!(*exchange, Self::EXCHANGE_ONE_SHOT | Self::EXCHANGE_TWO_SHOT)
            }
        });
        let sum = self.sum_rule
            == if pair {
                Self::SUM_PAIR
            } else {
                Self::SUM_RANK_TREE
            };
        if !layout
            || !roads
            || !sum
            || Self::precision_name(self.exchange_encoding, self.exchange_block).is_none()
        {
            return Err(malformed());
        }
        Ok(())
    }
}

// ---- a member of a tensor group composed across plugin instances (ABI 25, group 27) -----------

/// The one link kind of ABI 25: the host's local relay socket, which stages every partial through
/// host memory and moves it over the host's own authenticated connections (ADR-0049 slice S24-13).
pub const TENSOR_MEMBER_LINK_HOST_RELAY: u32 = 1;
/// The bytes of a relay socket's path field: a Unix socket address's `sun_path`.
pub const TENSOR_MEMBER_RELAY_PATH_BYTES: usize = 108;
/// The bytes of the one-time key a member proves to its relay.
pub const TENSOR_MEMBER_KEY_BYTES: usize = 32;
/// The longest a member may wait at the seal for every other member to join: one hour.
pub const TENSOR_MEMBER_MAX_JOIN_MS: u64 = 3_600_000;

/// **This load is one member of a tensor-parallel group composed across plugin instances (ABI 25,
/// group 27, `join_tensor_group`)**: a group of `ranks` cards whose ranks `first_rank ..
/// first_rank + n` are this load's `n` listed devices, in list order, and whose every other rank
/// runs in another plugin instance — another process, and by the same wire another machine. The
/// member reaches the others through the exchange link the host gives it: today one kind, the
/// host's local relay socket at `relay_path`, which the member connects to and proves `link_key`
/// to; the relay stages each partial through host memory and moves it over the host's own
/// authenticated connections (ADR-0049 slice S24-13, the exchange-link protocol in
/// [`crate::plugin::exchange_link`]). Nothing a remote peer sends reaches device memory except as
/// bytes the member itself writes into a region it registered, bounds-checked.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       4      ranks (the whole group, 2 to TENSOR_SPAN_MAX_RANKS)
/// 12      4      first_rank (this member's first rank)
/// 16      4      link (TENSOR_MEMBER_LINK_HOST_RELAY)
/// 20      4      reserved (zero)
/// 24      8      join_timeout_ms (1 to TENSOR_MEMBER_MAX_JOIN_MS)
/// 32      32     link_key (not all zero)
/// 64      108    relay_path (an absolute path, UTF-8, NUL-padded)
/// 172     4      reserved_tail (zero)
/// ```
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct TensorMemberRepr {
    pub struct_size: usize,
    pub ranks: u32,
    pub first_rank: u32,
    pub link: u32,
    /// Must be zero.
    pub reserved: u32,
    pub join_timeout_ms: u64,
    pub link_key: [u8; TENSOR_MEMBER_KEY_BYTES],
    pub relay_path: [u8; TENSOR_MEMBER_RELAY_PATH_BYTES],
    /// Must be zero.
    pub reserved_tail: u32,
}

/// The key is never printed (review L2): a log line or a panic message must not carry it.
impl std::fmt::Debug for TensorMemberRepr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TensorMemberRepr")
            .field("ranks", &self.ranks)
            .field("first_rank", &self.first_rank)
            .field("link", &self.link)
            .field("join_timeout_ms", &self.join_timeout_ms)
            .field("link_key", &"<redacted>")
            .field("relay_path", &self.relay_path())
            .finish_non_exhaustive()
    }
}

impl TensorMemberRepr {
    /// **A member of a group of `ranks` from `first_rank` on**, linked through the relay at
    /// `relay_path` (refused when the path does not fit the field), proving `link_key`.
    pub fn new(
        ranks: u32,
        first_rank: u32,
        join_timeout_ms: u64,
        link_key: [u8; TENSOR_MEMBER_KEY_BYTES],
        relay_path: &str,
    ) -> PluginResult<Self> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::JoinTensorGroup,
        };
        let bytes = relay_path.as_bytes();
        if bytes.len() >= TENSOR_MEMBER_RELAY_PATH_BYTES || bytes.contains(&0) {
            return Err(malformed());
        }
        let mut path = [0; TENSOR_MEMBER_RELAY_PATH_BYTES];
        path.get_mut(..bytes.len())
            .ok_or_else(malformed)?
            .copy_from_slice(bytes);
        Ok(Self {
            struct_size: std::mem::size_of::<Self>(),
            ranks,
            first_rank,
            link: TENSOR_MEMBER_LINK_HOST_RELAY,
            reserved: 0,
            join_timeout_ms,
            link_key,
            relay_path: path,
            reserved_tail: 0,
        })
    }

    /// **The relay's path**, the field's bytes before its first NUL, or `None` for a field
    /// [`Self::admit`] refuses.
    #[must_use]
    pub fn relay_path(&self) -> Option<&str> {
        let end = self.relay_path.iter().position(|byte| *byte == 0)?;
        let (path, padding) = self.relay_path.split_at(end);
        if padding.iter().any(|byte| *byte != 0) {
            return None;
        }
        let path = std::str::from_utf8(path).ok()?;
        (path.len() >= 2 && path.starts_with('/')).then_some(path)
    }

    /// **The ranks this member runs** with `local` listed devices: `first_rank .. first_rank +
    /// local`.
    #[must_use]
    pub fn local_ranks(&self, local: usize) -> std::ops::Range<usize> {
        let first = self.first_rank as usize;
        first..first.saturating_add(local)
    }

    /// **Admits a member of `local` listed devices, by this one function on both sides**: the
    /// size, both reserved words zero, the one link kind, a group of two to
    /// [`TENSOR_SPAN_MAX_RANKS`] of which this member runs at least one rank and not every one
    /// (a member that runs every rank is a span, `span_tensor`), its ranks inside the group, a
    /// join timeout of one millisecond to [`TENSOR_MEMBER_MAX_JOIN_MS`], a key that is not all
    /// zero, and an absolute UTF-8 relay path padded with NUL. Whether the relay answers, and
    /// whether the other members are the same group, is the member's to find at the seal.
    pub fn admit(&self, local: usize) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::JoinTensorGroup,
        };
        crate::plugin::version::admit_struct_size(
            "TensorMemberRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let ranks = self.ranks as usize;
        let first = self.first_rank as usize;
        if self.reserved != 0
            || self.reserved_tail != 0
            || self.link != TENSOR_MEMBER_LINK_HOST_RELAY
            || !(TENSOR_SPAN_MIN_RANKS..=TENSOR_SPAN_MAX_RANKS).contains(&ranks)
            || local == 0
            || local >= ranks
            || first.checked_add(local).is_none_or(|end| end > ranks)
            || !(1..=TENSOR_MEMBER_MAX_JOIN_MS).contains(&self.join_timeout_ms)
            || self.link_key.iter().all(|byte| *byte == 0)
            || self.relay_path().is_none()
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **What a `join_tensor_group` may name, checked before the call (ABI 25)**, by this one function
/// on both sides: the member admitted with as many local ranks as `ranks` lists, and each listed
/// rank admitted, with no byte budget of its own, and naming a device once. The loading device, the devices this backend has open
/// and whether its engines run the group are the backend's to check.
pub fn admit_tensor_member(
    member: &TensorMemberRepr,
    ranks: &[TensorRankRepr],
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer {
        function: GroupFunction::JoinTensorGroup,
    };
    member.admit(ranks.len())?;
    for (index, rank) in ranks.iter().enumerate() {
        rank.admit().map_err(|_| malformed())?;
        if rank.pool_bytes != 0
            || ranks
                .iter()
                .take(index)
                .any(|other| other.device == rank.device)
        {
            return Err(malformed());
        }
    }
    Ok(())
}

/// **The figures of the operator's placement line (ADR-0037).**
///
/// One field per figure `tenta placement` prints, in the line's order, and nothing else: the
/// three mebibyte figures of the line are formatting of `on_card_total`, `card_says` and
/// `unaccounted`, so they do not cross. The figures that are a subtraction on the backend side —
/// `weights_in_host`, `cache_in_host`, `working`, `card_says`, `unaccounted`, `consistent` — cross
/// as the backend computed them, and [`Self::admit`] refuses a ledger whose derived figures do not
/// follow from the ones they are derived from, so a host printing this line prints a line that
/// agrees with itself.
///
/// It is the card's retention owner's report beside the placement (ADR-0032): live, parked,
/// quarantined and kernel-owned bytes, and whether a queue blocks or froze retirement.
///
/// Descriptive. It is never an authorization, a quota or a permission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PlacementLedgerRepr {
    pub struct_size: usize,
    /// What the card had free when the engine opened (`card_before`).
    pub card_before: u64,
    /// What the card has free now (`card_now`).
    pub card_now: u64,
    pub weights: u64,
    pub weights_on_card: u64,
    /// The arena's bytes in host memory the card reads over the bus: `weights - weights_on_card`,
    /// saturating, **less the bytes a disk tier streams** (ADR-0040, group 19), which are in neither
    /// memory and which the backend reports beside this ledger through group 19's
    /// `get_weights_on_disk`. A load with no disk tier — every load before ABI 15 — has none, and
    /// the figure is the rest of the arena as it always was.
    pub weights_in_host: u64,
    pub cache: u64,
    pub cache_on_card: u64,
    /// `cache - cache_on_card`, saturating.
    pub cache_in_host: u64,
    /// `on_card_total - weights_on_card - cache_on_card`, saturating.
    pub working: u64,
    /// What this process put in host memory for the card to read (`host`).
    pub host: u64,
    /// Everything this process put on the card, counted as it was allocated.
    pub on_card_total: u64,
    /// `card_before - card_now`, signed: the card can also have gained memory.
    pub card_says: i64,
    /// `card_says - on_card_total`, signed.
    pub unaccounted: i64,
    /// `1` when `weights_on_card + cache_on_card <= on_card_total` without overflow.
    pub consistent: u32,
    /// Must be zero.
    pub reserved: u32,
    pub live_card: u64,
    pub live_host: u64,
    pub parked_card: u64,
    pub parked_host: u64,
    pub parked_units: u64,
    pub quarantined_card: u64,
    pub quarantined_host: u64,
    pub quarantined_units: u64,
    pub kernel_owned_card: u64,
    pub kernel_owned_host: u64,
    pub retired_units: u64,
    pub blocking_queues: u64,
    pub queue_create_failures: u64,
    pub unrung_destroy_failures: u64,
    pub frozen_queues: u64,
    /// The first reason a queue's buffers were quarantined: one of the `QUARANTINE_*` kinds.
    pub queue_quarantine_kind: u32,
    /// The errno of that reason; zero for [`Self::QUARANTINE_NONE`].
    pub queue_quarantine_errno: i32,
    /// The first reason the card stopped retiring: one of the `FREEZE_*` kinds.
    pub freeze_kind: u32,
    /// The errno of a [`Self::FREEZE_DESTROY_ENTERED`]; zero otherwise.
    pub freeze_errno: i32,
    /// Where the queue was when it froze: one of the `PHASE_*` values; zero for
    /// [`Self::FREEZE_NONE`].
    pub freeze_phase: u32,
    /// Must be zero.
    pub freeze_reserved: u32,
}

impl PlacementLedgerRepr {
    pub const QUARANTINE_NONE: u32 = 0;
    pub const QUARANTINE_CREATE_ENTERED: u32 = 1;
    pub const QUARANTINE_UNRUNG_DESTROY_ENTERED: u32 = 2;
    pub const FREEZE_NONE: u32 = 0;
    pub const FREEZE_DESTROY_ENTERED: u32 = 1;
    pub const FREEZE_DROPPED_WITHOUT_DESTROY: u32 = 2;
    pub const PHASE_CREATING: u32 = 0;
    pub const PHASE_IDLE: u32 = 1;
    pub const PHASE_COMMITTED: u32 = 2;
    pub const PHASE_WAIT_FAILED: u32 = 3;

    /// Refuses a ledger that is not one: a wrong size, a nonzero reserved word, an unknown kind, an
    /// errno or phase where its kind has none, or a derived figure that does not follow from the
    /// figures it is derived from.
    ///
    /// **`weights_on_disk` is the one figure the ledger does not carry** (ADR-0040): the bytes a
    /// disk tier streams, as the backend reported them through group 19 for the same seat, or zero
    /// for a backend without that group. The weights' host part must then be exactly the arena
    /// less the device's part less those bytes — the rule every ledger was held to before ABI 15,
    /// to the byte, for every load: with no disk tier it is that rule unchanged, and a disk share
    /// past the rest of the arena is refused rather than saturated.
    pub fn admit(&self, weights_on_disk: u64) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetPlacementLedger,
        };
        crate::plugin::version::admit_struct_size(
            "PlacementLedgerRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let card_says = i128::from(self.card_before) - i128::from(self.card_now);
        let unaccounted = card_says - i128::from(self.on_card_total);
        let consistent = self
            .weights_on_card
            .checked_add(self.cache_on_card)
            .is_some_and(|named| named <= self.on_card_total);
        if self.reserved != 0
            || self.freeze_reserved != 0
            || self.consistent > 1
            // Since ABI 15 (ADR-0040) the host part is the arena less the device's part **and less
            // what a disk tier streams**, which group 19 reports beside the ledger: exactly the
            // rest, as before ABI 15, and a disk share past the rest is no share at all.
            || self
                .weights
                .saturating_sub(self.weights_on_card)
                .checked_sub(weights_on_disk)
                != Some(self.weights_in_host)
            || self.cache_in_host != self.cache.saturating_sub(self.cache_on_card)
            || self.working
                != self
                    .on_card_total
                    .saturating_sub(self.weights_on_card)
                    .saturating_sub(self.cache_on_card)
            || i128::from(self.card_says) != card_says
            || i128::from(self.unaccounted) != unaccounted
            || (self.consistent == 1) != consistent
            || self.queue_quarantine_kind > Self::QUARANTINE_UNRUNG_DESTROY_ENTERED
            || (self.queue_quarantine_kind == Self::QUARANTINE_NONE
                && self.queue_quarantine_errno != 0)
            || self.freeze_kind > Self::FREEZE_DROPPED_WITHOUT_DESTROY
            || self.freeze_phase > Self::PHASE_WAIT_FAILED
            || (self.freeze_kind == Self::FREEZE_NONE
                && (self.freeze_errno != 0 || self.freeze_phase != 0))
            || (self.freeze_kind == Self::FREEZE_DROPPED_WITHOUT_DESTROY && self.freeze_errno != 0)
        {
            return Err(malformed());
        }
        Ok(())
    }
}

// ---- placement capabilities (ADR-0039, group 18) --------------------------------------------

/// **What a device is, for placement: its tiers, its charge, its alignment and its headroom
/// (ADR-0039).**
///
/// Answered on a device handle before anything is loaded on it. Tier one is the device's own
/// memory and is always present; tier two is host memory the device reads over the bus at the
/// same addresses, and is present only when `tier_count` is two. A backend whose device and host
/// share one memory reports one tier, and its host figures are zero — the report does not model
/// unified memory further (ADR-0039, the disposition's point 5).
///
/// **Every figure is a statement about the device, and none of them is a permission.** A host that
/// reads `device_free` has not reserved a byte of it; a host that reads the granule has not been
/// told how to place anything. The placement arithmetic that consumes these is the host's and
/// `tenta-placement`'s.
///
/// **A zero granule, alignment or headroom is refused, not defaulted** (the disposition's point 3):
/// a backend that does not know what its own driver charges cannot be placed on, and a default
/// chosen here would be a figure of some other device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PlacementCapabilitiesRepr {
    pub struct_size: usize,
    /// How many tiers the device has: one (its own memory, or one memory shared with the host) or
    /// two (its own memory and host memory it reads over the bus).
    pub tier_count: u32,
    /// Zero.
    pub reserved: u32,
    /// Bytes of the device's own memory free now, the smaller of the backend's counters.
    pub device_free: u64,
    /// Bytes of the device's own memory in all.
    pub device_total: u64,
    /// Bytes of host memory the device can be given, free now. Zero with one tier.
    pub host_free: u64,
    /// Bytes of host memory the device can be given in all. Zero with one tier.
    pub host_total: u64,
    /// What every device allocation is charged in: a buffer of `n` bytes costs `n` rounded up to a
    /// whole number of these.
    pub allocation_granule: u64,
    /// What a seam between the device's memory and host memory has to fall on, and what every
    /// allocation is rounded up to in the backend's own ledger. A power of two.
    pub alignment: u64,
    /// Bytes of the device's memory a fit leaves free for the driver and for later allocations.
    pub driver_headroom: u64,
    /// Positions one block of this backend's key and value pool holds — **or zero, for a backend
    /// that cuts no key and value pool at all** (TF-P02-068 phase C, slice S6; ADR-0039's
    /// amendment). `tenta-backend-cpu` runs no model and has no pool: any other number would be the
    /// block of a pool nobody cuts. A zero here describes the device, not a pool of no positions,
    /// and it cannot size one — a block's cost is [`KvBlockBytesRepr`]'s, which is refused for a
    /// block of no positions, and a host that reads a pool's figures holds that report's block to
    /// this one before it sizes anything (`tenta-serving`'s floor door).
    pub block_positions: u64,
    /// **ABI 19: positions one prompt pass of this backend's engine covers** — the prefill chunk a
    /// workspace policy may name (ADR-0039 amendment of 2026-10-06). Zero exactly when
    /// `block_positions` is zero (a backend that runs no model); otherwise a whole number of
    /// blocks. A backend refuses a policy whose chunk is zero or longer than this, never clamps.
    pub prefill_chunk_positions: u64,
}

impl PlacementCapabilitiesRepr {
    /// Tier one only: the device's own memory, or one memory the device shares with the host.
    pub const ONE_TIER: u32 = 1;
    /// Tier one and tier two: the device's own memory and host memory it reads over the bus.
    pub const TWO_TIERS: u32 = 2;

    /// The all-zero slot an out-parameter is armed with, which [`Self::admit`] refuses.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        tier_count: 0,
        reserved: 0,
        device_free: 0,
        device_total: 0,
        host_free: 0,
        host_total: 0,
        allocation_granule: 0,
        alignment: 0,
        driver_headroom: 0,
        block_positions: 0,
        prefill_chunk_positions: 0,
    };

    /// **Refuses a report that is not one**: a wrong size, a nonzero reserved word, a tier count
    /// that is neither one nor two, host figures under one tier, a tier with more free than it
    /// has, a device with no memory, a zero granule, alignment or headroom (the disposition's
    /// point 3), an alignment that is not a power of two or does not divide the granule, or a
    /// headroom larger than the device. **A zero `block_positions` is admitted** since slice S6: it
    /// says the backend cuts no key and value pool, which is a fact about a device and not a
    /// figure missing from one (see the field).
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetPlacementCapabilities,
        };
        crate::plugin::version::admit_struct_size(
            "PlacementCapabilitiesRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let tiers_hold = match self.tier_count {
            Self::ONE_TIER => self.host_free == 0 && self.host_total == 0,
            Self::TWO_TIERS => self.host_total > 0 && self.host_free <= self.host_total,
            _ => false,
        };
        if self.reserved != 0
            || !tiers_hold
            || self.device_total == 0
            || self.device_free > self.device_total
            || self.allocation_granule == 0
            || self.alignment == 0
            || !self.alignment.is_power_of_two()
            || !self.allocation_granule.is_multiple_of(self.alignment)
            || self.driver_headroom == 0
            || self.driver_headroom > self.device_total
            // ABI 19: a pass length exactly when there is a pool, and a whole number of its blocks.
            || (self.block_positions == 0) != (self.prefill_chunk_positions == 0)
            || (self.block_positions != 0
                && !self.prefill_chunk_positions.is_multiple_of(self.block_positions))
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **The key and value cache encoding pairs a backend computes (ABI 19, ADR-0039 amendment of
/// 2026-10-06).**
///
/// Bit `(key - 1) * 3 + (value - 1)` of `pairs` is set exactly when the backend computes the pair
/// (`key`, `value`) over the ABI 14 tags [`KvBlockBytesRepr::ENCODING_FP16`] (1),
/// [`KvBlockBytesRepr::ENCODING_INT4`] (2) and [`KvBlockBytesRepr::ENCODING_FP8_E4M3`] (3).
/// Bits 9..64 are zero. A host refuses, before any load, a pair the row does not name.
///
/// ```text
/// offset  width  field
/// 0       8      struct_size
/// 8       8      pairs
/// 16      8      reserved (zero)
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CacheEncodingRowRepr {
    pub struct_size: usize,
    pub pairs: u64,
    pub reserved: u64,
}

impl CacheEncodingRowRepr {
    /// The all-zero slot an out-parameter is armed with, which [`Self::admit`] refuses.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        pairs: 0,
        reserved: 0,
    };

    /// Bits this ABI names: the nine pairs of the three tags.
    pub const KNOWN_PAIRS: u64 = (1 << 9) - 1;

    /// The bit of the pair (`key`, `value`), or `None` for a tag this ABI does not define.
    #[must_use]
    pub const fn bit(key: u32, value: u32) -> Option<u64> {
        if KvBlockBytesRepr::defines(key) && KvBlockBytesRepr::defines(value) {
            Some(1 << ((key - 1) * 3 + (value - 1)))
        } else {
            None
        }
    }

    /// Whether the row names the pair (`key`, `value`).
    #[must_use]
    pub const fn names(&self, key: u32, value: u32) -> bool {
        match Self::bit(key, value) {
            Some(bit) => self.pairs & bit != 0,
            None => false,
        }
    }

    /// **Refuses a row that is not one by itself**: a wrong size, a nonzero reserved word or a bit
    /// past the nine pairs. Both hosting modes admit a row with this before returning it.
    pub fn admit(&self) -> PluginResult<()> {
        crate::plugin::version::admit_struct_size(
            "CacheEncodingRowRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| Self::malformed())?;
        if self.reserved != 0 || self.pairs & !Self::KNOWN_PAIRS != 0 {
            return Err(Self::malformed());
        }
        Ok(())
    }

    /// **Refuses a row that contradicts the device's placement report**: no pair for a backend
    /// that cuts a key and value pool (`block_positions` nonzero), or any pair for one that cuts
    /// none. Read beside the report a host has already admitted.
    pub fn admit_beside(&self, report: &PlacementCapabilitiesRepr) -> PluginResult<()> {
        self.admit()?;
        if (self.pairs != 0) != (report.block_positions != 0) {
            return Err(Self::malformed());
        }
        Ok(())
    }

    const fn malformed() -> PluginRefusal {
        PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetCacheEncodings,
        }
    }
}

/// **What one block of a key and value pool costs, in one encoding pair, for one model shape
/// (ADR-0039).**
///
/// The figures a host needs to size a cache before any load: how many layers hold a cache, what
/// one block of one layer's key half and value half costs, and the fixed tail each half carries
/// past its last block, which the kernels read into. A pool of `b` blocks costs, per cache layer,
/// `key_bytes_per_block * b + key_slack_bytes` for its keys and the same for its values — each
/// then charged at the device's granule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct KvBlockBytesRepr {
    pub struct_size: usize,
    /// The key encoding this answers for, as asked.
    pub key_encoding: u32,
    /// The value encoding this answers for, as asked.
    pub value_encoding: u32,
    /// Positions one block holds.
    pub block_positions: u64,
    /// Layers of this shape that hold a key and value cache.
    pub cache_layers: u64,
    /// Bytes one block of one layer's key half costs.
    pub key_bytes_per_block: u64,
    /// Bytes one block of one layer's value half costs.
    pub value_bytes_per_block: u64,
    /// Bytes each layer's key half carries past its last block.
    pub key_slack_bytes: u64,
    /// Bytes each layer's value half carries past its last block.
    pub value_slack_bytes: u64,
    /// **The most bytes a pool of this shape can reach** (ABI 74, ADR-0013 amendment of 2026-12-05 on a pool's reach),
    /// over every cache layer at this encoding pair, zero for no bound: the blocks the device's table addresses at
    /// their bytes. A host prices a pool no larger (as a declared position count caps it), so the room past it stays
    /// free for the card's other accounts.
    pub most_pool_bytes: u64,
}

impl KvBlockBytesRepr {
    /// Sixteen-bit floats, the pair every accepted kernel of this tree has always read.
    pub const ENCODING_FP16: u32 = 1;
    /// Four bits an element under a sixteen-bit scale a block of thirty-two (keys).
    pub const ENCODING_INT4: u32 = 2;
    /// One byte an element, `e4m3` (values).
    pub const ENCODING_FP8_E4M3: u32 = 3;

    /// The all-zero slot an out-parameter is armed with, which [`Self::admit`] refuses.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        key_encoding: 0,
        value_encoding: 0,
        block_positions: 0,
        cache_layers: 0,
        key_bytes_per_block: 0,
        value_bytes_per_block: 0,
        key_slack_bytes: 0,
        value_slack_bytes: 0,
        most_pool_bytes: 0,
    };

    /// **Whether `encoding` is a tag this ABI defines.** Zero and every other value are refused by
    /// the host before a backend is reached (ADR-0013: explicit tags).
    #[must_use]
    pub const fn defines(encoding: u32) -> bool {
        matches!(
            encoding,
            Self::ENCODING_FP16 | Self::ENCODING_INT4 | Self::ENCODING_FP8_E4M3
        )
    }

    /// **Refuses a report that is not an answer to what was asked**: a wrong size, an encoding pair
    /// other than the one asked for, a block of no positions, no cache layer or more than the shape
    /// has, a block that costs nothing, or a reach short of one block over the cache layers.
    pub fn admit(&self, key_encoding: u32, value_encoding: u32, layers: u64) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetKvBlockBytes,
        };
        crate::plugin::version::admit_struct_size(
            "KvBlockBytesRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.key_encoding != key_encoding
            || self.value_encoding != value_encoding
            || self.block_positions == 0
            || self.cache_layers == 0
            || self.cache_layers > layers
            || self.key_bytes_per_block == 0
            || self.value_bytes_per_block == 0
            || (self.most_pool_bytes != 0 && self.most_pool_bytes < self.one_block_bytes())
        {
            return Err(malformed());
        }
        Ok(())
    }

    /// **One block's bytes over every cache layer**, both halves (saturating).
    #[must_use]
    pub const fn one_block_bytes(&self) -> u64 {
        self.key_bytes_per_block
            .saturating_add(self.value_bytes_per_block)
            .saturating_mul(self.cache_layers)
    }

    /// **The bytes a pool of this shape is priced at most**: `bytes`, cut to the reach where the device names one.
    #[must_use]
    pub const fn within_reach(&self, bytes: u64) -> u64 {
        if self.most_pool_bytes != 0 && self.most_pool_bytes < bytes {
            self.most_pool_bytes
        } else {
            bytes
        }
    }
}

/// **The working set an engine opens for a model shape, before anything is loaded (ADR-0039).**
///
/// Everything the engine puts in the device's own memory beside the weights and the key and value
/// cache — activations, scratch, logits, tables, its queue's device buffers, its code — counted two
/// ways. `bytes` is the whole of it as the backend's own ledger counts an allocation (rounded to the
/// alignment): the figure `PlacementLedgerRepr::working` reports once the engine is open.
/// `budgeted` is what a budget is charged for it: the part the engine allocates once it has taken a
/// budget's baseline, as the driver charges it (each allocation rounded up to the granule). The two
/// differ both ways — the granule charges more, and what an engine opens before its baseline (on
/// `backends/amd`, its dispatch runner, on one card under a pool of seats) is charged to no budget —
/// and a floor a budget is held to is written in the second. Under `POOL_ONE_BUDGET` there is no
/// baseline, and a tensor group's host charges each rank its group answer's `working_budgeted`
/// beside its exchange, so there `budgeted` charges every allocation (`backends/amd` since
/// 2026-11-16, its runner included).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct WorkingSetRepr {
    pub struct_size: usize,
    /// How many device allocations make it up.
    pub allocations: u64,
    /// Their bytes, as the backend's ledger counts them.
    pub bytes: u64,
    /// What a budget is charged for them, as the driver charges it.
    pub budgeted: u64,
    /// **The bytes of the model's weight arena the backend keeps in host memory instead of on the
    /// device** (ABI 33): zero for a backend that keeps every weight on the device. Answered by
    /// the word that prices the working set from the shape (`plan_working_set_bytes`, from the
    /// shape plus the plan's weight-storage role; `working_set_bytes` answers zero), it is part of
    /// the arena the host's planner charges to the card today, so a host that reads it moves that
    /// many bytes from the card's weights to the host tier's demand. It may not exceed the arena
    /// ([`Self::admit_host_resident_beside`]).
    pub host_resident_weight_bytes: u64,
    /// **Every host byte the backend allocates for a workspace beyond its weights** (ABI 50): the streamed key/value
    /// store of a long context, a host piece of a split arena, staging buffers. Zero for a backend that holds none. Answered
    /// by the word that prices the working set from the shape (`plan_working_set_bytes`); the host charges it under
    /// `--ram`, on the host's start line, by name. It may not exceed [`Self::MOST_HOST_HELD_BYTES`]
    /// ([`Self::admit`]).
    pub host_held_bytes: u64,
    /// **The fixed parts of the working set, by kind** (ABI 51, ADR-0013 amendment of 2026-11-16, the memory contract's C6,
    /// `evidence/TF-P02-104/memory-contract-every-backend-20261116.md`): what the widest pass cuts once, prompt, batched step
    /// and verify together, the head's logits rows included (C1.3). Zero for a backend that does not split its working set
    /// yet; the four parts together never pass [`Self::budgeted`] ([`Self::admit`]), and the host prints what they leave as
    /// `unattributed`.
    pub pass_scratch_bytes: u64,
    /// **Recorded graphs** (C1.5): the widths the working set prices; zero for a backend that records none.
    pub graph_bytes: u64,
    /// **Code, argument arenas and queues** (C1.4): code objects or modules, argument arenas, queues, and the tables an id
    /// bound sizes.
    pub code_bytes: u64,
    /// **A tensor group rank's exchange** (C1): its staging and receive regions, flag and signal banks and gather slots;
    /// zero on one card.
    pub exchange_bytes: u64,
    /// **A second layout of the weights held for the model's life** (a C1.1 divergence named on the line, the CPU's prepared
    /// Q8 tiles): sized at the load from the room the pool leaves, so the pricing word answers zero for it and the sealed
    /// model's working set answers what was granted; outside the four parts' rule.
    pub weights_prepared_bytes: u64,
    /// **The weights as the backend uploads them to the device under this plan** (ABI 57, ADR-0013 amendment of
    /// 2026-11-18): every per-tensor allocation's rounding, a tied head uploaded a second time, a scale a block, a layout
    /// the backend builds at the load, less what it keeps in host memory (`host_resident_weight_bytes`). Zero means the
    /// manifest's arena, as before ABI 57; a backend answers it from the manifest the word is asked beside. Any figure is
    /// one (tighter or looser than the arena), but never more than the device's own memory
    /// ([`Self::admit_device_weights_within`], a fence).
    pub device_weight_bytes: u64,
}

impl WorkingSetRepr {
    /// The most host bytes a workspace may be said to hold (1 PiB): a figure past it is a broken answer.
    pub const MOST_HOST_HELD_BYTES: u64 = 1 << 50;

    /// The all-zero slot an out-parameter is armed with, which [`Self::admit`] refuses.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        allocations: 0,
        bytes: 0,
        budgeted: 0,
        host_resident_weight_bytes: 0,
        host_held_bytes: 0,
        pass_scratch_bytes: 0,
        graph_bytes: 0,
        code_bytes: 0,
        exchange_bytes: 0,
        weights_prepared_bytes: 0,
        device_weight_bytes: 0,
    };

    /// **The four parts the plan rule holds under [`Self::budgeted`]** (ABI 51): pass scratch, graphs, code and exchange,
    /// added saturating.
    #[must_use]
    pub const fn attributed_bytes(&self) -> u64 {
        self.pass_scratch_bytes
            .saturating_add(self.graph_bytes)
            .saturating_add(self.code_bytes)
            .saturating_add(self.exchange_bytes)
    }

    /// **Refuses a host-resident weight statement larger than the weight arena** the host holds
    /// beside the report (ABI 33), by name. The report alone does not know the arena (the shape
    /// carries no encodings), so the reader that holds the manifest's `weight_arena_bytes` asks.
    pub fn admit_host_resident_beside(&self, weight_arena_bytes: u64) -> PluginResult<()> {
        if self.host_resident_weight_bytes > weight_arena_bytes {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::PlanWorkingSetBytes,
            });
        }
        Ok(())
    }

    /// **Refuses a statement of the device's weights larger than the device** (ABI 57): `device_weight_bytes` past
    /// `device_total`, the device's own memory as its placement report answers it, is a broken answer, by name. Zero (the
    /// manifest's arena) is always admitted. The report alone does not know the device, so the reader that asked the word
    /// of a device holds it there, and an answer past it fences.
    pub fn admit_device_weights_within(&self, device_total: u64) -> PluginResult<()> {
        if self.device_weight_bytes > device_total {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::PlanWorkingSetBytes,
            });
        }
        Ok(())
    }

    /// **Refuses a report that is not one**: a wrong size, no allocation, or fewer bytes than
    /// allocations. What a budget is charged is held against the granule by the host that reads it
    /// beside the device's report, since only that report says what the granule is.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::WorkingSetBytes,
        };
        crate::plugin::version::admit_struct_size(
            "WorkingSetRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.allocations == 0
            || self.bytes < self.allocations
            || self.host_held_bytes > Self::MOST_HOST_HELD_BYTES
            // ABI 51: the parts are of the working set, never more than it
            || self.attributed_bytes() > self.budgeted
        {
            return Err(malformed());
        }
        Ok(())
    }
}

// ---- weight streaming (ADR-0040, group 19) ------------------------------------------------------

/// **What a streaming window costs in host memory, for a model shape — and what of a manifest's
/// arena never streams (ADR-0040).**
///
/// A backend that streams weights from a spill file stages each streamed unit — one layer's
/// contiguous extent of the weight arena — into one of `slots` host-memory slots the device reads
/// in place, and every slot is as large as the largest unit a model of this shape can have in any
/// encoding the backend's engine for it admits. The shape carries no encodings, so `unit_bytes` is
/// that bound, and **the backend cuts its slots at exactly this size**: what it reports is what it
/// allocates, and `window_bytes` adds every other host byte its staging holds, so a host that
/// charges `window_bytes` to the host tier charges what the window takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct StreamingWindowRepr {
    pub struct_size: usize,
    /// The slots the window was asked for, echoed.
    pub slots: u64,
    /// Bytes one slot holds: the largest streaming unit a model of this shape can have.
    pub unit_bytes: u64,
    /// What the window costs the host tier: at least `slots` slots of `unit_bytes`, each charged at
    /// the device's allocation granule, and whatever else the backend's staging holds in host
    /// memory besides them (the AMD backend: one more slot's worth, the buffer a unit is read into).
    pub window_bytes: u64,
    /// How many streaming units a model of this shape has: one per layer.
    pub units: u64,
    /// **The bytes of the manifest's weight arena that never stream** (ADR-0040, ABI 15): the part
    /// the backend keeps in host memory whenever anything streams — for the AMD backend the output
    /// head and the embedding, the tail of the arena past its last layer. Exact to the manifest
    /// the word was asked about, not a bound: with `window_bytes` it is the least host memory a
    /// load of that manifest that streams can be given, so a host holds a ceiling to it before the
    /// load rather than meeting the backend's refusal inside it.
    pub resident_bytes: u64,
}

impl StreamingWindowRepr {
    /// The all-zero slot an out-parameter is armed with, which [`Self::admit`] refuses.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        slots: 0,
        unit_bytes: 0,
        window_bytes: 0,
        units: 0,
        resident_bytes: 0,
    };

    /// **Refuses a report that is not an answer to what was asked**: a wrong size, another slot
    /// count than the one asked for, a slot of no bytes, a window smaller than its slots, or no
    /// unit or more units than the shape has layers. `resident_bytes` is the backend's statement of
    /// what it keeps in host memory; any figure is one, since a figure too low only lets a host
    /// hand a load a ceiling the backend then refuses inside the load, as before ABI 15 completed
    /// this word, and a figure too high only refuses before the load.
    pub fn admit(&self, slots: u64, layers: u64) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::StreamingWindowBytes,
        };
        crate::plugin::version::admit_struct_size(
            "StreamingWindowRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        if self.slots != slots
            || self.unit_bytes == 0
            || self
                .unit_bytes
                .checked_mul(self.slots)
                .is_none_or(|bytes| bytes > self.window_bytes)
            || self.units == 0
            || self.units > layers
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **The tiers a host sets on one load before its first write (ADR-0040).**
///
/// `host_bytes` is the most of the host tier the model's weights may take, the streaming window
/// included; `disk_bytes` the most of the disk the spill file may take, zero for no disk tier;
/// `spill_dir` the directory the backend makes its spill file in — an absolute UTF-8 path of at
/// most [`Self::SPILL_DIR_CAPACITY`] bytes, `spill_dir_len` of them, the rest zero, empty exactly
/// when there is no disk tier.
///
/// **Policy inputs, never authority** (ADR-0031's rule). The backend decides nothing the host did
/// not ask for with them: it keeps the weights on the device its ask gives it, puts at most
/// `host_bytes` less its window in host memory, and streams the rest from a file it makes itself in
/// the directory named, or refuses. It refuses a directory it cannot make an unnamed file in, and
/// it does not fall back to another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct WeightTiersRepr {
    pub struct_size: usize,
    /// The most of the host tier the weights may take, the streaming window included.
    pub host_bytes: u64,
    /// The most of the disk the spill file may take. Zero: no disk tier.
    pub disk_bytes: u64,
    /// How many bytes of `spill_dir` are the path.
    pub spill_dir_len: u32,
    /// Zero.
    pub reserved: u32,
    /// The spill directory, absolute and UTF-8, zero past `spill_dir_len`.
    pub spill_dir: [u8; Self::SPILL_DIR_CAPACITY],
}

impl WeightTiersRepr {
    /// The longest spill directory the ABI carries, in bytes.
    pub const SPILL_DIR_CAPACITY: usize = 1024;

    /// **Tiers with a disk tier in `directory`**, or the refusal of a directory the ABI cannot
    /// carry: not absolute, not UTF-8 in a form it can say, holding a NUL, or longer than
    /// [`Self::SPILL_DIR_CAPACITY`]. The same rule [`Self::admit`] holds a received value to.
    pub fn with_disk(host_bytes: u64, disk_bytes: u64, directory: &str) -> PluginResult<Self> {
        let mut spill_dir = [0_u8; Self::SPILL_DIR_CAPACITY];
        let bytes = directory.as_bytes();
        let target = spill_dir
            .get_mut(..bytes.len())
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SetWeightTiers,
            })?;
        target.copy_from_slice(bytes);
        let tiers = Self {
            struct_size: std::mem::size_of::<Self>(),
            host_bytes,
            disk_bytes,
            spill_dir_len: u32::try_from(bytes.len()).map_err(|_| {
                PluginRefusal::MalformedBuffer {
                    function: GroupFunction::SetWeightTiers,
                }
            })?,
            reserved: 0,
            spill_dir,
        };
        tiers.admit()?;
        Ok(tiers)
    }

    /// **A host ceiling and no disk tier.**
    #[must_use]
    pub const fn host_only(host_bytes: u64) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            host_bytes,
            disk_bytes: 0,
            spill_dir_len: 0,
            reserved: 0,
            spill_dir: [0; Self::SPILL_DIR_CAPACITY],
        }
    }

    /// **The spill directory**, once admitted; `None` with no disk tier.
    pub fn spill_dir(&self) -> PluginResult<Option<&str>> {
        self.admit()?;
        if self.disk_bytes == 0 {
            return Ok(None);
        }
        let length = usize::try_from(self.spill_dir_len).unwrap_or(usize::MAX);
        let bytes = self
            .spill_dir
            .get(..length)
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SetWeightTiers,
            })?;
        std::str::from_utf8(bytes)
            .map(Some)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::SetWeightTiers,
            })
    }

    /// **Refuses tiers that are not ones**, before any effect: a wrong size, a nonzero reserved
    /// word, a path longer than the array or with anything but zeros past its length, a disk tier
    /// with no directory or with no host room for its window, a directory with no disk tier, and a
    /// directory that is not absolute, not UTF-8 or holds a NUL.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::SetWeightTiers,
        };
        crate::plugin::version::admit_struct_size(
            "WeightTiersRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let length = usize::try_from(self.spill_dir_len).map_err(|_| malformed())?;
        if self.reserved != 0 || length > Self::SPILL_DIR_CAPACITY {
            return Err(malformed());
        }
        let (path, rest) = self.spill_dir.split_at(length);
        if rest.iter().any(|byte| *byte != 0) {
            return Err(malformed());
        }
        if self.disk_bytes == 0 {
            // No disk tier: no directory either, so a path never rides along unread.
            return if length == 0 {
                Ok(())
            } else {
                Err(malformed())
            };
        }
        if self.host_bytes == 0 || length == 0 {
            return Err(malformed());
        }
        let path = std::str::from_utf8(path).map_err(|_| malformed())?;
        // Absolute as the ABI spells it (a leading `/`) or as the platform does (a drive or a UNC
        // prefix on Windows); a value admitted before stays admitted.
        if !(path.starts_with('/') || std::path::Path::new(path).is_absolute())
            || path.contains('\0')
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **The directory a host sets on one load before its first write (ABI 66, group 46).**
///
/// The directory the backend makes this load's own unnamed disk files in (today the key/value disk
/// tier's, plan role `kv-disk-store`): an absolute UTF-8 path of at most
/// [`Self::DIRECTORY_CAPACITY`] bytes, `directory_len` of them, the rest zero, and **never empty**
/// (a load with no disk files of its own is set no directory).
///
/// **Policy input, never authority** (ADR-0031's rule, as [`WeightTiersRepr`]'s spill directory).
/// The backend refuses a directory it cannot make an unnamed file in, and it does not fall back to
/// another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct DiskDirectoryRepr {
    pub struct_size: usize,
    /// How many bytes of `directory` are the path; never zero.
    pub directory_len: u32,
    /// Zero.
    pub reserved: u32,
    /// The directory, absolute and UTF-8, zero past `directory_len`.
    pub directory: [u8; Self::DIRECTORY_CAPACITY],
}

impl DiskDirectoryRepr {
    /// The longest directory the ABI carries, in bytes.
    pub const DIRECTORY_CAPACITY: usize = 1024;

    /// **The directory `directory`**, or the refusal of one the ABI cannot carry: empty, not
    /// absolute, holding a NUL, or longer than [`Self::DIRECTORY_CAPACITY`]. The same rule
    /// [`Self::admit`] holds a received value to.
    pub fn of(directory: &str) -> PluginResult<Self> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::SetDiskDirectory,
        };
        let mut path = [0_u8; Self::DIRECTORY_CAPACITY];
        let bytes = directory.as_bytes();
        path.get_mut(..bytes.len())
            .ok_or_else(malformed)?
            .copy_from_slice(bytes);
        let value = Self {
            struct_size: std::mem::size_of::<Self>(),
            directory_len: u32::try_from(bytes.len()).map_err(|_| malformed())?,
            reserved: 0,
            directory: path,
        };
        value.admit()?;
        Ok(value)
    }

    /// **The directory**, once admitted.
    pub fn directory(&self) -> PluginResult<&str> {
        self.admit()?;
        let length = usize::try_from(self.directory_len).unwrap_or(usize::MAX);
        let bytes = self
            .directory
            .get(..length)
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SetDiskDirectory,
            })?;
        std::str::from_utf8(bytes).map_err(|_| PluginRefusal::MalformedBuffer {
            function: GroupFunction::SetDiskDirectory,
        })
    }

    /// **Refuses a directory that is not one**, before any effect: a wrong size, a nonzero reserved
    /// word, an empty path, a path longer than the array or with anything but zeros past its
    /// length, and a path that is not absolute, not UTF-8 or holds a NUL ([`WeightTiersRepr::admit`]'s
    /// rule for its spill directory).
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::SetDiskDirectory,
        };
        crate::plugin::version::admit_struct_size(
            "DiskDirectoryRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let length = usize::try_from(self.directory_len).map_err(|_| malformed())?;
        if self.reserved != 0 || length == 0 || length > Self::DIRECTORY_CAPACITY {
            return Err(malformed());
        }
        let (path, rest) = self.directory.split_at(length);
        if rest.iter().any(|byte| *byte != 0) {
            return Err(malformed());
        }
        let path = std::str::from_utf8(path).map_err(|_| malformed())?;
        // Absolute as the ABI spells it (a leading `/`) or as the platform does (a drive or a UNC
        // prefix on Windows).
        if !(path.starts_with('/') || std::path::Path::new(path).is_absolute())
            || path.contains('\0')
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **The bytes of a seat's model a disk tier streams, as the backend placed them (ADR-0040,
/// group 19).**
///
/// Answered on a seat, beside the placement ledger of the same seat: the weights in neither the
/// device's memory nor host memory, staged from the spill file while a step reads them. Zero for a
/// model whose load set no disk tier, and for every model of a backend that streams nothing.
///
/// **The figure the ledger needs to balance** (ADR-0040 §4): with it the host holds
/// `PlacementLedgerRepr::weights_in_host` to exactly the arena less the device's part less this,
/// for every load — and holds this to the disk ceiling it set on the model's load, zero for a load
/// it set none on. Descriptive; it grants nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct WeightsOnDiskRepr {
    pub struct_size: usize,
    /// Bytes of the model's weight arena its spill file streams.
    pub weights_on_disk: u64,
}

impl WeightsOnDiskRepr {
    /// The all-zero slot an out-parameter is armed with, which [`Self::admit`] refuses.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        weights_on_disk: 0,
    };

    /// **Refuses a report that is not one**: a wrong size. What the figure may be is held against
    /// the ledger and the load's disk ceiling by the host that reads both.
    pub fn admit(&self) -> PluginResult<()> {
        crate::plugin::version::admit_struct_size(
            "WeightsOnDiskRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetWeightsOnDisk,
        })
    }
}

// ---- unit tiers (ABI 47, group 19, ADR-0068 section 13.2) --------------------------------------

/// **The most routing-profile counts `plan_unit_tiers` carries** (ABI 47): one `u32` an expert
/// unit, at most 1 MiB of counts. A longer profile is refused before the backend is reached.
pub const UNIT_PROFILE_MAX_COUNTS: usize = 1024 * 1024 / std::mem::size_of::<u32>();

/// **The identity numbers of the routed-stream profile** (ADR-0068 section 13.4), held in the
/// device crate so the codec, the converter and every backend's refusal name one value: the
/// resident profile kind, its schedule class and its binding schema.
/// [`ModelArtifactLoadCapabilityRepr::KNOWN_SCHEDULE_CLASSES`] holds its bit since NVIDIA's `Stream`
/// engine computes it (TF-P02-140); a backend that does not refuses the profile by this name.
pub mod stream_profile {
    /// The resident profile's name.
    pub const NAME: &str = "qwen4-exp";
    /// The resident profile kind and recipe kind (kind 13 is the transducer draft's).
    pub const KIND: u32 = 14;
    /// The schedule class: the routed engine's feed-forward beside a recurrence, over a
    /// hyper-connected residual stream.
    pub const SCHEDULE_CLASS: u32 = 5;
    /// The binding schema's id, version 1.
    pub const BINDING_SCHEMA: &str = "decode-routed-stream";
}

/// The unit class of one expert's gate, up and down planes with their scales (ADR-0068 section
/// 4.1): the class index of the per-class figures of the three unit-tier representations.
pub const UNIT_CLASS_EXPERT: usize = 0;
/// The unit class of one n-gram table row.
pub const UNIT_CLASS_TABLE_ROW: usize = 1;
/// The unit class of one embedding row.
pub const UNIT_CLASS_EMBEDDING_ROW: usize = 2;
/// How many unit classes the ABI names.
pub const UNIT_CLASSES: usize = 3;

/// **One unit class of a model as a load will place it** (ABI 47): the bytes one unit takes in
/// every home (the same bytes in card memory, host memory and on disk) and how many units the
/// model has. A class the model has none of is all zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct UnitClassRepr {
    pub unit_bytes: u64,
    pub units: u64,
}

/// **What `plan_unit_tiers` answers** (ABI 47, group 19, ADR-0068 section 13.2): before any load,
/// for a model shape, the manifest the load will begin with and a routing profile, each unit
/// class's unit bytes and count ([`UNIT_CLASS_EXPERT`] and the two after it), the bytes of the
/// arena that never move (the dense part, the routers and norms, resident on every card that needs
/// them), and how many profile counts the backend read (zero for no profile, otherwise the
/// expert units). Descriptive, like the placement words: it grants and reserves nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct UnitTierPlanRepr {
    pub struct_size: usize,
    pub classes: [UnitClassRepr; UNIT_CLASSES],
    pub fixed_bytes: u64,
    pub profile_counts: u64,
}

impl UnitTierPlanRepr {
    /// The all-zero slot an out-parameter is armed with, which [`Self::admit`] refuses.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        classes: [UnitClassRepr {
            unit_bytes: 0,
            units: 0,
        }; UNIT_CLASSES],
        fixed_bytes: 0,
        profile_counts: 0,
    };

    /// **Refuses a plan that is not one for the profile it was asked under**: a wrong size, a
    /// class with units of no bytes or bytes of no units, a class whose units' bytes overflow, no
    /// expert unit at all, or a profile count that is neither zero for no profile nor the expert
    /// units for `profile` counts.
    pub fn admit(&self, profile: usize) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::PlanUnitTiers,
        };
        crate::plugin::version::admit_struct_size(
            "UnitTierPlanRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let experts = self.classes[UNIT_CLASS_EXPERT];
        if self.classes.iter().any(|class| {
            (class.units == 0) != (class.unit_bytes == 0)
                || class.units.checked_mul(class.unit_bytes).is_none()
        }) || experts.units == 0
            || self.profile_counts != profile as u64
            || (profile != 0 && self.profile_counts != experts.units)
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **How many units of one class each home holds** (ABI 47, ADR-0068 section 4.2): exactly one
/// home a unit, so the three add up to the class's units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct UnitHomeCountsRepr {
    pub card: u64,
    pub host: u64,
    pub disk: u64,
}

impl UnitHomeCountsRepr {
    /// The units the three homes hold together, or `None` past `u64`.
    #[must_use]
    pub fn total(&self) -> Option<u64> {
        self.card.checked_add(self.host)?.checked_add(self.disk)
    }
}

/// **What `set_unit_homes` takes** (ABI 47, group 19, ADR-0068 section 13.2): between
/// `begin_model_load` and the first chunk, per unit class how many units the card, host and disk
/// homes hold, the slots of the card pool (copies of the owning card's host- or disk-homed expert
/// units) and of the host cache (disk-homed units and table rows), and the routing profile's
/// content address the homes were derived from (`profile_present` zero and an all-zero address for
/// none). The homes are cut at load: the placement ledger stays constant while units move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct UnitHomesRepr {
    pub struct_size: usize,
    pub classes: [UnitHomeCountsRepr; UNIT_CLASSES],
    pub card_pool_slots: u64,
    pub host_cache_slots: u64,
    pub profile_present: u32,
    pub reserved: u32,
    pub profile: ContentHashRepr,
}

impl UnitHomesRepr {
    /// **Refuses homes that are not ones**, in both hosting modes before the backend is reached: a
    /// wrong size, a nonzero reserved word, a class whose homes overflow, no expert unit homed, a
    /// card pool with no expert unit off the card, a host cache with nothing on disk, and a profile
    /// flag past one or an address that disagrees with it. That the homes add up to the model's
    /// units is the backend's to refuse, `INVALID` with no effect: only it read the manifest.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = || PluginRefusal::MalformedBuffer {
            function: GroupFunction::SetUnitHomes,
        };
        crate::plugin::version::admit_struct_size(
            "UnitHomesRepr",
            std::mem::size_of::<Self>(),
            self.struct_size,
        )
        .map_err(|_| malformed())?;
        let experts = self.classes[UNIT_CLASS_EXPERT];
        let mut disk = 0_u64;
        for class in &self.classes {
            class.total().ok_or_else(malformed)?;
            disk = disk.checked_add(class.disk).ok_or_else(malformed)?;
        }
        let profile_sound = match self.profile_present {
            0 => self.profile == ContentHashRepr::ZERO,
            1 => self.profile.to_hash().is_ok(),
            _ => false,
        };
        if self.reserved != 0
            || experts.total() == Some(0)
            || (self.card_pool_slots != 0 && experts.host == 0 && experts.disk == 0)
            || (self.host_cache_slots != 0 && disk == 0)
            || !profile_sound
        {
            return Err(malformed());
        }
        Ok(())
    }
}

/// **The bytes of one unit class in each home** (ABI 47, ADR-0068 section 4.7).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct UnitTierBytesRepr {
    pub card_bytes: u64,
    pub host_bytes: u64,
    pub disk_bytes: u64,
}

/// **What `get_unit_tiers` answers** (ABI 47, group 19, ADR-0068 section 13.2): on a seat, its
/// model's homes by class in bytes, the card pool's and the host cache's bytes, and descriptive
/// counters since the load (rows that found their unit on the card, units the CPU computed, units a
/// card read over the link, units copied into the pool, disk reads). The bytes are held against
/// the ledger as `get_weights_on_disk` is (ADR-0040 section 4: the card homes and the pool are in
/// the ledger's card part, the host homes and the cache in its host part, the disk homes in the
/// disk share); the counters describe and are never held to anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct UnitTierLedgerRepr {
    pub struct_size: usize,
    pub classes: [UnitTierBytesRepr; UNIT_CLASSES],
    pub card_pool_bytes: u64,
    pub host_cache_bytes: u64,
    pub hits: u64,
    pub cpu_computed: u64,
    pub link_read: u64,
    pub copied: u64,
    pub disk_reads: u64,
}

impl UnitTierLedgerRepr {
    /// The all-zero slot an out-parameter is armed with, which [`Self::admit`] refuses.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        classes: [UnitTierBytesRepr {
            card_bytes: 0,
            host_bytes: 0,
            disk_bytes: 0,
        }; UNIT_CLASSES],
        card_pool_bytes: 0,
        host_cache_bytes: 0,
        hits: 0,
        cpu_computed: 0,
        link_read: 0,
        copied: 0,
        disk_reads: 0,
    };

    /// The bytes every class's disk home holds, or `None` past `u64`.
    #[must_use]
    pub fn disk_bytes(&self) -> Option<u64> {
        self.classes
            .iter()
            .try_fold(0_u64, |sum, class| sum.checked_add(class.disk_bytes))
    }

    /// The bytes of every home and both caches, or `None` past `u64`.
    #[must_use]
    pub fn placed_bytes(&self) -> Option<u64> {
        self.classes.iter().try_fold(
            self.card_pool_bytes.checked_add(self.host_cache_bytes)?,
            |sum, class| {
                sum.checked_add(class.card_bytes)?
                    .checked_add(class.host_bytes)?
                    .checked_add(class.disk_bytes)
            },
        )
    }
}

/// **A seat's unit tiers, admitted** (ABI 47, ADR-0068 section 13.2), in both hosting modes by this
/// one rule: a report that is one (its size, figures that add up without overflow), no more on disk
/// than the disk ceiling set on the model's load (as `get_weights_on_disk` is held), and, for a
/// model whose load set no homes, nothing placed by unit at all.
pub fn admit_unit_tiers(
    answer: &UnitTierLedgerRepr,
    ceiling: u64,
    homes_set: bool,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer {
        function: GroupFunction::GetUnitTiers,
    };
    crate::plugin::version::admit_struct_size(
        "UnitTierLedgerRepr",
        std::mem::size_of::<UnitTierLedgerRepr>(),
        answer.struct_size,
    )
    .map_err(|_| malformed())?;
    let placed = answer.placed_bytes().ok_or_else(malformed)?;
    let disk = answer.disk_bytes().ok_or_else(malformed)?;
    if disk > ceiling || (!homes_set && placed != 0) {
        return Err(malformed());
    }
    Ok(())
}

// ---- the step payload framing --------------------------------------------------------------

/// The magic of the step payload's framing: `u32::from_le_bytes(*b"TFS1")`.
///
/// **The step payload is not a `#[repr(C)]` struct.** It is the variable-length bytes an
/// `execute` input buffer carries for one model step: a header, [`STEP_PAYLOAD_HEADER_BYTES`]
/// wide, followed by `token_count` little-endian `u32` tokens. This is still "everything that
/// crosses the boundary, in the layout it crosses in" — the module's own charter — so it lives
/// here rather than as a private copy in whichever crate happens to write or read it first.
///
/// ```text
/// offset  width      meaning
/// 0..4    u32 LE     magic = u32::from_le_bytes(*b"TFS1")   (dumps as "TFS1")
/// 4..8    u32 LE     token_count = n
/// 8..16   u64 LE     first_position - the position the FIRST token occupies
/// 16..16+4n  n x u32 LE   the chunk's tokens, in order
/// ```
///
/// `tenta_serving::execute::step_payload` writes it and
/// `tenta_backend_amd::plugin::resident::decode_step_payload` reads it; both crates depend on
/// `tenta-device` directly, so both import this constant instead of declaring their own copy.
pub const STEP_PAYLOAD_MAGIC: u32 = u32::from_le_bytes(*b"TFS1");

/// Bytes the [`STEP_PAYLOAD_MAGIC`] header occupies before the first token word.
pub const STEP_PAYLOAD_HEADER_BYTES: usize = 16;

/// The magic of the seat framing a model-bound executor writes (ADR-0034 Stage 2):
/// `u32::from_le_bytes(*b"TFS2")`.
///
/// The same header with the seat the step belongs to at bytes `16..20` and a reserved zero word
/// at `20..24`.
///
/// ```text
/// offset  width      meaning
/// 0..4    u32 LE     magic = u32::from_le_bytes(*b"TFS2")   (dumps as "TFS2")
/// 4..8    u32 LE     token_count = n
/// 8..16   u64 LE     first_position - the position the FIRST token occupies
/// 16..20  u32 LE     seat - `RequestSlotId::get()`, the same number group 15's seat context names
/// 20..24  u32 LE     reserved, zero
/// 24..24+4n  n x u32 LE   the chunk's tokens, in order
/// ```
///
/// **Why the seat rides in the payload and not in a new call.** A bound executable's steps are
/// ordinary `execute`s: the payload is the one thing that already crosses per step, it is already
/// framed, and a backend that reads the seat from it reads it from the same bytes it reads the
/// position from — so the seat and the position of a step cannot come from two places that
/// disagree. A second, seat-addressed entry point would be a second road to the same dispatch.
///
/// The two magics are not interchangeable. An executor with a model binding writes this one and
/// no other; one without writes [`STEP_PAYLOAD_MAGIC`], whose seat is zero by the Stage 1 rule. A
/// backend refuses the seat framing on an executable that names no model and the plain one on an
/// executable that does, so a step can never run on a seat nobody named.
pub const STEP_PAYLOAD_SEAT_MAGIC: u32 = u32::from_le_bytes(*b"TFS2");

/// Where the seat word of the [`STEP_PAYLOAD_SEAT_MAGIC`] header sits: right after the plain
/// header's sixteen bytes, which the seat framing keeps unchanged.
pub const STEP_PAYLOAD_SEAT_OFFSET: usize = STEP_PAYLOAD_HEADER_BYTES;

/// Where the reserved zero word of the [`STEP_PAYLOAD_SEAT_MAGIC`] header sits: after the seat.
pub const STEP_PAYLOAD_SEAT_RESERVED_OFFSET: usize = STEP_PAYLOAD_SEAT_OFFSET + 4;

/// Bytes the [`STEP_PAYLOAD_SEAT_MAGIC`] header occupies before the first token word.
///
/// Derived from the two offsets above rather than written as a number of its own, so the writer
/// and the reader of the seat framing cannot place its words at two different offsets.
pub const STEP_PAYLOAD_SEAT_HEADER_BYTES: usize = STEP_PAYLOAD_SEAT_RESERVED_OFFSET + 4;

/// A borrowed slice, as it crosses C.
///
/// The pointer belongs to whoever produced it and stays valid until the matching free function is
/// called; the length is in elements. Nothing on this side reads it without checking both — see
/// [`crate::plugin::ffi`].
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct SliceRepr<T> {
    pub ptr: *const T,
    pub len: usize,
}

impl<T> SliceRepr<T> {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            ptr: std::ptr::null(),
            len: 0,
        }
    }

    /// A descriptor over a slice this side owns. The lifetime is the caller's business, which is
    /// why this is the only constructor and why it takes a reference.
    #[must_use]
    pub const fn of(values: &[T]) -> Self {
        Self {
            ptr: values.as_ptr(),
            len: values.len(),
        }
    }
}

/// A borrowed *mutable* slice, as it crosses C.
///
/// The other direction of [`SliceRepr`], and it exists for one reason: an ABI whose only slice was
/// `*const T` could hand a plugin an input and had nowhere to receive an output. The buffer belongs
/// to the caller and is valid for the duration of the call only; the callee writes into it and says
/// how much it wrote, and nothing on this side reads past that.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MutSliceRepr<T> {
    pub ptr: *mut T,
    pub len: usize,
}

impl<T> MutSliceRepr<T> {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
        }
    }

    /// A descriptor over a slice this side owns and lends for the duration of one call.
    #[must_use]
    pub const fn of(values: &mut [T]) -> Self {
        Self {
            ptr: values.as_mut_ptr(),
            len: values.len(),
        }
    }
}

/// One buffer an execution reads or writes, as it crosses.
///
/// This is the type whose absence made the whole ABI unable to carry a workload: before it,
/// `ExecuteInfoRepr` named an identity, preconditions and publication contracts, and no buffer at
/// all, so a backend could be told *which* submission to run and never told what to run it on.
///
/// It names a range of an allocation the plugin issued from `alloc`, not a host address: the host
/// side of the crossing is [`crate::plugin::groups::GroupFunction::CopyFromHost`] and
/// [`crate::plugin::groups::GroupFunction::CopyToHost`], which are the only two functions that move
/// bytes between this process and a device. Keeping the two apart is deliberate — an execute that
/// carried host pointers would be an execute whose buffers a plugin could still be reading after
/// the call returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ExecutionBufferRepr {
    /// The allocation this range lives in, as the plugin's `alloc` named it. Never zero.
    pub allocation: u64,
    pub offset: u64,
    pub length: u64,
    /// Which slot of the executable's binding schema this buffer fills.
    pub slot: u32,
    /// How the execution touches it: [`Self::ACCESS_READ`], [`Self::ACCESS_WRITE`] or
    /// [`Self::ACCESS_READ_WRITE`]. Zero is the unset field and is refused, never assumed.
    pub access: u32,
}

impl ExecutionBufferRepr {
    /// The unset field. Never a legal value on the wire.
    pub const ACCESS_UNSET: u32 = 0;
    pub const ACCESS_READ: u32 = 1;
    pub const ACCESS_WRITE: u32 = 2;
    pub const ACCESS_READ_WRITE: u32 = 3;

    /// The access modes this build defines.
    pub const ACCESS_ALL: [u32; 3] = [
        Self::ACCESS_READ,
        Self::ACCESS_WRITE,
        Self::ACCESS_READ_WRITE,
    ];

    /// A buffer this side is declaring.
    #[must_use]
    pub const fn new(allocation: u64, offset: u64, length: u64, slot: u32, access: u32) -> Self {
        Self {
            allocation,
            offset,
            length,
            slot,
            access,
        }
    }

    /// Whether the execution may read this buffer.
    #[must_use]
    pub const fn is_readable(self) -> bool {
        self.access == Self::ACCESS_READ || self.access == Self::ACCESS_READ_WRITE
    }

    /// Whether the execution may write this buffer.
    #[must_use]
    pub const fn is_writable(self) -> bool {
        self.access == Self::ACCESS_WRITE || self.access == Self::ACCESS_READ_WRITE
    }

    /// The end of the range, refusing one that does not fit in a `u64`.
    pub fn end(self) -> PluginResult<u64> {
        self.offset
            .checked_add(self.length)
            .ok_or(PluginRefusal::ExecutionBufferMalformed { buffer: self })
    }

    /// Admits a buffer descriptor, refusing every shape an execution cannot honour.
    ///
    /// A zero allocation is the null handle; a zero length is a buffer that carries nothing and is
    /// therefore a caller that meant something else; an unset or unknown access mode is refused
    /// rather than read as "probably read". Each is a refusal and none is a default, because the
    /// alternative to refusing here is a backend that silently runs against the wrong bytes.
    pub fn admit(self) -> PluginResult<Self> {
        if self.allocation == 0
            || self.length == 0
            || !Self::ACCESS_ALL.contains(&self.access)
            || self.end().is_err()
        {
            return Err(PluginRefusal::ExecutionBufferMalformed { buffer: self });
        }
        Ok(self)
    }
}

/// A 32-byte digest as it crosses C.
///
/// A `ContentHash` carries a schema domain as well as bytes, and the domain is a Rust value. What
/// crosses is the digest and the domain's name, separately, so the far side cannot fabricate a
/// domain by writing bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ContentHashRepr {
    pub digest: [u8; 32],
    /// The schema domain's name, padded with zeros.
    ///
    /// Thirty-two bytes, which is a *limit on the names that may cross*, not a truncation: a longer
    /// name is [`crate::plugin::error::PluginRefusal::SchemaNameTooLong`] rather than a silently
    /// shortened domain. The limit is real and has already bitten — the executor's attempt key was
    /// minted under a 39-character domain and could not be represented at all, which is fixed on
    /// that side by naming the schema within the limit. Widening this field is an ABI layout change
    /// and belongs to a version bump taken deliberately, with the backends that read it.
    pub schema_name: [u8; Self::SCHEMA_NAME_CAPACITY],
    pub schema_version: u32,
    pub schema_name_len: u32,
}

impl ContentHashRepr {
    /// How long a schema name may be on this wire.
    pub const SCHEMA_NAME_CAPACITY: usize = 32;

    pub const ZERO: Self = Self {
        digest: [0; 32],
        schema_name: [0; Self::SCHEMA_NAME_CAPACITY],
        schema_version: 0,
        schema_name_len: 0,
    };

    /// Writes a hash into its wire form, refusing a schema name that does not fit.
    pub fn of(hash: &ContentHash) -> PluginResult<Self> {
        let name = hash.domain().name();
        let bytes = name.as_bytes();
        if bytes.len() > Self::SCHEMA_NAME_CAPACITY {
            return Err(PluginRefusal::SchemaNameTooLong {
                length: bytes.len(),
            });
        }
        let mut schema_name = [0_u8; Self::SCHEMA_NAME_CAPACITY];
        schema_name
            .get_mut(..bytes.len())
            .ok_or(PluginRefusal::MalformedBuffer {
                function: crate::plugin::groups::GroupFunction::GetDescriptor,
            })?
            .copy_from_slice(bytes);
        Ok(Self {
            digest: *hash.digest(),
            schema_name,
            schema_version: hash.domain().version(),
            schema_name_len: u32::try_from(bytes.len()).map_err(|_| {
                PluginRefusal::SchemaNameTooLong {
                    length: bytes.len(),
                }
            })?,
        })
    }

    /// Reads a hash back, refusing a name that is not the name it declares.
    pub fn to_hash(self) -> PluginResult<ContentHash> {
        let function = GroupFunction::GetDescriptor;
        let len = usize::try_from(self.schema_name_len).unwrap_or(usize::MAX);
        let bytes = self
            .schema_name
            .get(..len)
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        if self
            .schema_name
            .get(len..)
            .is_none_or(|tail| tail.iter().any(|byte| *byte != 0))
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let name =
            std::str::from_utf8(bytes).map_err(|_| PluginRefusal::MalformedBuffer { function })?;
        let schema = tenta_core_types::SchemaId::new(name, self.schema_version)
            .map_err(PluginRefusal::Core)?;
        let hash = ContentHash::new(schema, self.digest);
        if Self::of(&hash)? != self {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(hash)
    }
}

/// An artifact descriptor as it crosses the ABI boundary.
///
/// An executable region is named by its content address (`hash`) and delivered beside it as bytes.
/// `bytes` is borrowed for the duration of the call only; the callee may not hold the pointer past
/// the return. The callee verifies that `hash` matches the digest of `bytes` and refuses a mismatch.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ArtifactRepr {
    pub hash: ContentHashRepr,
    pub bytes: *const u8,
    pub len: u64,
}

impl ArtifactRepr {
    pub const NULL: Self = Self {
        hash: ContentHashRepr::ZERO,
        bytes: std::ptr::null(),
        len: 0,
    };

    /// An artifact descriptor over a content address and borrowed bytes.
    #[must_use]
    pub const fn of(hash: ContentHashRepr, bytes: &[u8]) -> Self {
        Self {
            hash,
            bytes: bytes.as_ptr(),
            len: bytes.len() as u64,
        }
    }

    /// An artifact descriptor carrying only the content address without bytes.
    #[must_use]
    pub const fn from_hash(hash: ContentHashRepr) -> Self {
        Self {
            hash,
            bytes: std::ptr::null(),
            len: 0,
        }
    }
}

/// The security context and tenant, carried together because they travel together.
///
/// Invariant 18 is that these survive every handle resolution, every binding and every resource
/// crossing this boundary. They are one struct so that "carry the context" cannot mean "carry half
/// of it", and [`SecurityEnvelope::unchanged`] is what a caller compares on the way back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SecurityEnvelope {
    pub security_context: u64,
    pub tenant: u64,
}

impl SecurityEnvelope {
    /// The envelope of a context and a tenant this side holds.
    #[must_use]
    pub fn of(security_context: SecurityContextId, tenant: TenantId) -> Self {
        Self {
            security_context: security_context.get(),
            tenant: tenant.get(),
        }
    }

    /// Reads the envelope back into typed identities, refusing zero.
    pub fn into_ids(self) -> PluginResult<(SecurityContextId, TenantId)> {
        let context = SecurityContextId::new(self.security_context).map_err(PluginRefusal::Core)?;
        let tenant = TenantId::new(self.tenant).map_err(PluginRefusal::Core)?;
        Ok((context, tenant))
    }

    /// Refuses an envelope that is not the one that was sent.
    ///
    /// Both halves are checked and each has its own refusal, because a swapped tenant and a swapped
    /// context are two different failures and a caller that logs "denied" for both learns nothing.
    ///
    /// What came back is carried raw. It used to be converted to a typed identity with an
    /// `unwrap_or(expected)` fallback, and the fallback fired for the one answer this check exists
    /// to catch: a plugin that returns zero is not a legal `SecurityContextId`, so the refusal
    /// reported the expected value as the observed one and said, in effect, that nothing changed.
    pub fn unchanged(self, observed: Self) -> PluginResult<()> {
        if self.security_context != observed.security_context {
            let (expected, _) = self.into_ids()?;
            return Err(PluginRefusal::SecurityContextAltered {
                expected,
                observed: observed.security_context,
            });
        }
        if self.tenant != observed.tenant {
            let (_, expected) = self.into_ids()?;
            return Err(PluginRefusal::TenantAltered {
                expected,
                observed: observed.tenant,
            });
        }
        Ok(())
    }
}

/// The identity of one submission, as chapter 34 gives it.
///
/// This is what makes a dispatch attributable: the intent it belongs to, the snapshot it was
/// planned against, the attempt it is, and the state read leases that pin what it resolved.
///
/// No `PartialEq`: it holds a slice descriptor, and comparing two of those would compare pointers.
/// Whether two identities are the same submission is [`BackendSubmitIdentity::same_submission`],
/// which compares the identity and not the addresses it happens to be holding.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BackendSubmitIdentity {
    pub struct_size: usize,
    pub submission_intent: u64,
    pub snapshot_hash: ContentHashRepr,
    pub attempt: OperationAttemptKeyRepr,
    pub state_read_lease_ids: SliceRepr<u64>,
    pub security: SecurityEnvelope,
}

impl BackendSubmitIdentity {
    /// Whether two identities name the same submission of the same plan against the same attempt.
    ///
    /// The lease slice is deliberately not part of it: two descriptors over the same leases are
    /// two addresses, and an equality that compared them would answer "different" for a message
    /// that made a round trip through the bridge.
    #[must_use]
    pub fn same_submission(&self, other: &Self) -> bool {
        self.submission_intent == other.submission_intent
            && self.snapshot_hash == other.snapshot_hash
            && self.attempt == other.attempt
            && self.security == other.security
    }
}

/// The key of one operation attempt.
///
/// `portable_identity` is separate from the rest for the reason chapter 15 gives: a new incarnation
/// answering for an old one's attempt is answering about the same operation, and a store keyed by
/// the whole key would report `Unknown` for every attempt of every incarnation that has restarted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct OperationAttemptKeyRepr {
    pub operation_kind: u32,
    pub sequence: u32,
    pub incarnation: u64,
    pub recovery_domain: u64,
    pub portable_identity: ContentHashRepr,
}

/// Where a recovery domain is, as it crosses.
///
/// The certificate's attestation crosses with it, and the time is the domain's own microseconds —
/// never a process clock reading. `is_attested` is not a courtesy flag: the bridge refuses a
/// position that does not carry one, because on the far side of a socket there is otherwise no way
/// to tell an attestation from a `now()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RecoveryDomainPositionRepr {
    pub domain: u64,
    pub sequence: u64,
    pub micros_since_domain_epoch: u64,
    pub attestation: ContentHashRepr,
    pub is_attested: u32,
    /// What the domain does with a non-terminal attempt when another incarnation takes it over,
    /// as a code. Zero is not a value: it is the unset field, and it is refused on decode the same
    /// way an unknown code is, because "assume portable" would have a takeover silently keep
    /// answering `InFlight` for attempts of a process that is gone.
    pub takeover_semantics: u32,
}

impl RecoveryDomainPositionRepr {
    /// The unset field. Never a legal value on the wire.
    pub const TAKEOVER_UNSET: u32 = 0;
    /// The new incarnation inherits the start record, the sequence and the remaining deadline.
    pub const TAKEOVER_PORTABLE_WITHIN_RECOVERY_DOMAIN: u32 = 1;
    /// The new incarnation publishes `Ambiguous` at once for every non-terminal attempt.
    pub const TAKEOVER_AMBIGUOUS_ON_PROVIDER_TAKEOVER: u32 = 2;

    /// The codes this build defines.
    pub const TAKEOVER_ALL: [u32; 2] = [
        Self::TAKEOVER_PORTABLE_WITHIN_RECOVERY_DOMAIN,
        Self::TAKEOVER_AMBIGUOUS_ON_PROVIDER_TAKEOVER,
    ];

    /// Admits a takeover code, refusing the unset field and every code this build does not know.
    pub fn admit_takeover_semantics(code: u32) -> PluginResult<u32> {
        if Self::TAKEOVER_ALL.contains(&code) {
            return Ok(code);
        }
        Err(PluginRefusal::UnknownVariant {
            subject: VariantSubject::TakeoverSemantics,
        })
    }
}

/// What a backend promises about one kind of operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct AttemptRecoveryOperationCapabilityRepr {
    pub operation_kind: u32,
    pub level: u32,
    pub in_flight_lease_millis: u64,
    pub max_resolution_millis: u64,
    pub has_in_flight_lease: u32,
    pub has_max_resolution: u32,
}

/// The status of one attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct BackendAttemptStatusRepr {
    pub tag: u32,
    pub result_hash: ContentHashRepr,
    pub start_record: ContentHashRepr,
    pub resolution_deadline_micros: u64,
}

impl BackendAttemptStatusRepr {
    pub const UNKNOWN: u32 = 0;
    pub const IN_FLIGHT: u32 = 1;
    pub const SUCCEEDED: u32 = 2;
    pub const FAILED: u32 = 3;
    pub const AMBIGUOUS: u32 = 4;

    /// The tags this build defines. A tag outside them is a refusal, never a default.
    pub const ALL: [u32; 5] = [
        Self::UNKNOWN,
        Self::IN_FLIGHT,
        Self::SUCCEEDED,
        Self::FAILED,
        Self::AMBIGUOUS,
    ];

    pub fn admit_tag(tag: u32) -> PluginResult<u32> {
        if Self::ALL.contains(&tag) {
            return Ok(tag);
        }
        Err(PluginRefusal::UnknownVariant {
            subject: VariantSubject::AttemptStatus,
        })
    }
}

/// A representation requirement, whole.
///
/// Chapter 34 requires this to cross atomically: the exact/lossy edge, the error contract, the
/// phase, the layout and the memory space or tier are one requirement, and a boundary that carried
/// them as five arguments would let four of them arrive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct StateRepresentationRequirementRepr {
    pub struct_size: usize,
    pub is_exact: u32,
    pub error_contract: u32,
    pub phase: u32,
    pub layout_class: u32,
    pub memory_space: u64,
    pub tier: u32,
    pub profile: ProfileRefRepr,
}

/// A profile reference, whole.
///
/// Identity is all four fields plus the body hash — the pattern this tree has paid for repeatedly
/// is a reference by name that lets a body change underneath it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ProfileRefRepr {
    pub name: [u8; 32],
    pub name_len: u32,
    pub version: u32,
    pub body_hash: ContentHashRepr,
    pub schema_ref: ContentHashRepr,
}

impl ProfileRefRepr {
    /// A reference with a name that fits.
    pub fn new(
        name: &str,
        version: u32,
        body_hash: ContentHashRepr,
        schema_ref: ContentHashRepr,
    ) -> PluginResult<Self> {
        let bytes = name.as_bytes();
        let mut buffer = [0_u8; 32];
        let slot = buffer
            .get_mut(..bytes.len())
            .ok_or(PluginRefusal::ProfileNotAllowlisted)?;
        slot.copy_from_slice(bytes);
        Ok(Self {
            name: buffer,
            name_len: u32::try_from(bytes.len())
                .map_err(|_| PluginRefusal::ProfileNotAllowlisted)?,
            version,
            body_hash,
            schema_ref,
        })
    }

    /// The name, read back with its declared length checked.
    pub fn name(&self) -> PluginResult<&str> {
        let len = usize::try_from(self.name_len).unwrap_or(usize::MAX);
        let bytes = self
            .name
            .get(..len)
            .ok_or(PluginRefusal::ProfileNotAllowlisted)?;
        std::str::from_utf8(bytes).map_err(|_| PluginRefusal::ProfileNotAllowlisted)
    }

    /// Validates every identity component before a profile reference is compared or used.
    pub fn admit(&self) -> PluginResult<()> {
        let name = self.name()?;
        let name_len = usize::try_from(self.name_len).unwrap_or(usize::MAX);
        if name.is_empty()
            || self
                .name
                .get(name_len..)
                .is_none_or(|tail| tail.iter().any(|byte| *byte != 0))
            || self.version == 0
        {
            return Err(PluginRefusal::ProfileNotAllowlisted);
        }
        let body = self.body_hash.to_hash()?;
        if ContentHashRepr::of(&body)? != self.body_hash {
            return Err(PluginRefusal::ProfileNotAllowlisted);
        }
        let schema = self.schema_ref.to_hash()?;
        if ContentHashRepr::of(&schema)? != self.schema_ref {
            return Err(PluginRefusal::ProfileNotAllowlisted);
        }
        Ok(())
    }
}

/// A durability proof: the manifest it is a proof *of*, and what proved it.
///
/// A write that succeeded is not this. Chapter 34 says the persistent group returns a proof for the
/// exact canonical manifest hash, and the two fields here are what makes "for the exact manifest"
/// checkable rather than asserted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct DurabilityProofRepr {
    pub manifest_hash: ContentHashRepr,
    pub proof: ContentHashRepr,
    pub durability_class: u32,
    pub is_present: u32,
}

#[cfg(test)]
mod source_control_tests {
    use super::{SourceOperationContext, SourceParentReply, SourceParentRequest};
    use crate::plugin::groups::GroupFunction;
    use crate::plugin::status::Status;

    fn context() -> SourceOperationContext {
        SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 2,
            parent_incarnation: 3,
            row_id: 4,
            row_incarnation: 5,
            transport_incarnation: 6,
            operation_nonce: 7,
        }
    }

    fn reserve() -> SourceParentRequest {
        SourceParentRequest {
            struct_size: std::mem::size_of::<SourceParentRequest>() as u64,
            revision: 1,
            kind: 2,
            operation: context(),
            sequence: 1,
            site: 8,
            allocation_nonce: 0,
            owner_observation: 0,
            native_plan: 0,
            receipt: 0,
        }
    }

    #[test]
    fn installation_context_cannot_enter_an_active_source_operation() {
        let function = GroupFunction::InstallSourceParent;
        let mut actual = context();
        actual.row_id = 0;
        actual.row_incarnation = 0;
        actual.operation_nonce = 0;
        assert!(actual.admit_installation(function).is_ok());
        assert!(actual.admit_operation(function).is_err());
        actual.reserved = 1;
        assert!(actual.admit_installation(function).is_err());
    }

    #[test]
    fn reserve_refuses_unused_fields_and_unknown_closed_kind() {
        let function = GroupFunction::BeginModelLoad;
        let mut actual = reserve();
        assert!(actual.admit_fields(function).is_ok());
        actual.allocation_nonce = 9;
        assert!(actual.admit_fields(function).is_err());
        actual.allocation_nonce = 0;
        actual.kind = 10;
        assert!(actual.admit_fields(function).is_err());
    }

    #[test]
    fn reserved_site_reply_is_distinct_from_completed_operation() {
        let function = GroupFunction::BeginModelLoad;
        let request = reserve();
        let mut reply = SourceParentReply {
            struct_size: std::mem::size_of::<SourceParentReply>() as u64,
            revision: 1,
            status: Status::OK.0,
            operation: request.operation,
            sequence: request.sequence,
            phase: 1,
            outcome: 4,
            receipt: 9,
            reserved: 0,
        };
        assert!(reply.admit_for(&request, Status::OK, function).is_ok());
        reply.outcome = 1;
        assert!(reply.admit_for(&request, Status::OK, function).is_err());
        reply.outcome = 4;
        assert!(
            reply
                .admit_for(&request, Status::INVALID, function)
                .is_err()
        );
        reply.receipt = 0;
        assert!(reply.admit_for(&request, Status::OK, function).is_err());
    }
}

#[cfg(test)]
mod nano_placement_tests {
    use super::*;
    #[test]
    fn only_dedicated_placement_words_accept_the_exact_nano_shape() {
        let shape = ModelShapeRepr::nemochonk_nano();
        for word in [
            GroupFunction::GetKvBlockBytes,
            GroupFunction::PlanWorkingSetBytes,
            GroupFunction::PlanStageWorkingSet,
            GroupFunction::GetTensorPlacement,
            GroupFunction::StreamingWindowBytes,
        ] {
            assert!(shape.admit_for(word).is_err());
            assert!(shape.admit_placement_shape(word).is_ok());
            let mut changed = shape;
            changed.gdp[0] ^= 1;
            assert!(changed.admit_placement_shape(word).is_err());
        }
        for word in [GroupFunction::WorkingSetBytes, GroupFunction::PlanUnitTiers] {
            assert!(shape.admit_placement_shape(word).is_err());
        }
    }
}
