// =============================================================================
// File: vision_card_tests.rs
// Description: The vision tower as a resident model of the AMD plugin's words on the card (ADR-0065 S3): the Qwen 3.8 mmproj loaded through begin_model_load, write_model_chunk and seal_model under `qwen3vl-vision-tower`, a seat bound, image windows encoded into the seat's region (two appended), the rows compared with the CPU oracle, the region, the ledger and drop_cross, and the refusals: a mel window on the tower, an image window on Whisper, a bad grid, a wrong patch vector and rows past the region; and (ADR-0065 Amendment A, ABI 38) the Qwen 3.8 text model paired with the tower by attach_tower, its prefill substituting the tower seat's half rows for the image pads, a greedy answer, the pairing's refusals and the prefill speed with an image; three seats with images against their solo runs, on one card and on an in-process tensor pair whose every rank substitutes the rows.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::vision_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **In-process hosting only.** The test reaches the backend through the in-process adapter, the
//! C tables and the host-side admission every word crosses (the answer of `encode_features` is
//! held to the region `get_cross_region` declares). The worker bridge carries group 32 with its own
//! codec tests (`tenta-device`), and no Whisper test of any backend drives a model through a worker
//! either; a worker run is left to the serving slice that loads the tower from `tenta serve`.
//!
//! **Inputs.** `TENTA_MMPROJ_BF16` (default `<test models>/mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf`),
//! `TF_WHISPER_GGML` (default the readiness copy of whisper.cpp's `ggml-base.bin`) and the evidence's
//! `qwen-vl-reference/patches-128x96.f32` (the 8 x 6 patch grid of the 128 x 96 reference image).

use super::executor;
use super::hosting;
use std::path::PathBuf;
use std::time::Instant;
use tenta_device::plugin::api::BindInfoRepr;
use tenta_device::plugin::hosting::{
    BackendAdapter, InProcessAdapter, SourceParentInstallReply, TrustedModelTransport,
};
use tenta_device::plugin::repr::{
    ArtifactRepr, CROSS_REGION_FLAG_EMBEDDING_ROWS, CROSS_REGION_FLAG_IMAGE_WINDOWS,
    CROSS_REGION_FLAG_MULTI_WINDOW, ContentHashRepr, DeviceHandle, ExecutableHandle,
    ExecutionBufferRepr, FeatureWindowInput, ModelHandle, ModelLoadContextRepr, ModelSnapshotRepr,
    ProfileRefRepr, SeatContextRepr, SliceRepr, SourceOperationContext, SourceParentEndpoint,
    SourceParentReply, SourceParentRequest, WorkspaceHandle, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::ExecutionManifest;
use tenta_serving::error::ServingResult;

pub(super) fn path(variable: &str, default: &str) -> PathBuf {
    std::env::var_os(variable).map_or_else(|| PathBuf::from(default), PathBuf::from)
}

fn floats(file: &PathBuf) -> Vec<f32> {
    std::fs::read(file)
        .unwrap_or_else(|error| panic!("{}: {error}", file.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

extern "C" fn no_source_authority(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

/// One model resident through the words, bound to an executable of its own.
pub(super) struct Resident {
    pub(super) model: ModelHandle,
    pub(super) workspace: WorkspaceHandle,
    pub(super) executable: ExecutableHandle,
}

/// The AMD plugin behind the in-process adapter, one device open with a source parent installed.
pub(super) struct Host {
    pub(super) adapter: InProcessAdapter,
    security: tenta_device::plugin::repr::SecurityEnvelope,
    pub(super) device: DeviceHandle,
    /// **The second card, when the host opened a pair** ([`Host::open_pair`]): a load asked to span
    /// it runs as an in-process tensor group of two ranks, rank zero on [`Host::device`].
    pub(super) peer: Option<DeviceHandle>,
    installation: SourceOperationContext,
    loads: u64,
    /// **The compute-precision plan the next loads carry** (ABI 22 group 24), set between their begin
    /// and their first chunk; `None` loads with no plan.
    pub(super) plan: Option<Vec<tenta_device::plugin::repr::PrecisionRoleRepr>>,
    /// **The pool the next loads' workspace names** (its kind and value); `None` is a whole pool of
    /// the seats' windows.
    pub(super) pool: Option<(u32, u64)>,
    /// **A span by layers of the next loads over the pair** (ABI 21 `span_model`): the first layer
    /// the second card holds; `None` loads on one card (or as a tensor group where asked).
    pub(super) layers_span: Option<u32>,
    /// **The directory the next loads are told for their unnamed disk files** (ABI 66 group 46
    /// `set_disk_directory`), before their plan and their first chunk; `None` tells none.
    pub(super) disk_directory: Option<std::path::PathBuf>,
}

impl Host {
    /// **Why the device's last load, open or execution was refused** (ABI 42 group 39), for a
    /// panic message: a bare status names no cause.
    pub(super) fn refusal_detail(&mut self) -> String {
        match self.adapter.refusal_reason(self.device) {
            Ok(record) => String::from_utf8_lossy(
                record
                    .detail
                    .get(..record.detail_len as usize)
                    .unwrap_or_default(),
            )
            .into_owned(),
            Err(error) => format!("no reason: {error:?}"),
        }
    }

    pub(super) fn open() -> Self {
        Self::open_on(false)
    }

    /// The second card of a pair the host opened ([`Host::open_pair`]).
    pub(super) fn peer(&self) -> Option<DeviceHandle> {
        self.peer
    }

    /// The first card as [`Host::open`] opens it, and the second card beside it for a pair.
    pub(super) fn open_pair() -> Self {
        Self::open_on(true)
    }

    fn open_on(pair: bool) -> Self {
        Self::open_from(crate::discovery::Device::First, pair)
    }

    /// **One card, named, as [`Host::open`] opens the first**: the card a one-card test runs on
    /// when it is not the first (`trap_handler_card_tests` on `0000:07:00.0` alone).
    pub(super) fn open_card(device: crate::discovery::Device) -> Self {
        Self::open_from(device, false)
    }

    /// `device` as the host's device, and the second card beside it for a pair (only beside the
    /// first).
    fn open_from(device: crate::discovery::Device, pair: bool) -> Self {
        assert!(
            !pair || device == crate::discovery::Device::First,
            "a pair is opened from the first card"
        );
        let world = super::AmdWorld::on(device).expect("the card is here");
        let mut adapter = hosting::in_process_adapter(1).expect("the AMD plugin hosts");
        let backend = adapter.create(world.create_info(1)).expect("the backend");
        let device = adapter
            .open_device(backend, world.physical_device, world.security)
            .expect("the device");
        let peer = pair.then(|| {
            let second = super::AmdWorld::on(crate::discovery::Device::Second)
                .expect("the second card is here");
            adapter
                .open_device(backend, second.physical_device, world.security)
                .expect("the second device")
        });
        Self::installed(adapter, world.security, device, peer)
    }

    /// **The CPU plugin behind its own in-process adapter**, held as this host holds the card's: the
    /// oracle a card test compares the card's answers with through the same words.
    pub(super) fn open_cpu() -> Self {
        let world = tenta_backend_cpu::CpuWorld::fixed();
        let mut adapter = tenta_backend_cpu::in_process_adapter(1).expect("the CPU plugin hosts");
        let backend = adapter.create(world.create_info(1)).expect("the backend");
        let device = adapter
            .open_device(backend, world.physical_device, world.security)
            .expect("the device");
        Self::installed(adapter, world.security, device, None)
    }

    /// The host over an opened device, with the source parent installed.
    fn installed(
        mut adapter: InProcessAdapter,
        security: tenta_device::plugin::repr::SecurityEnvelope,
        device: DeviceHandle,
        peer: Option<DeviceHandle>,
    ) -> Self {
        let installation = SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 91,
            parent_incarnation: 1,
            row_id: 0,
            row_incarnation: 0,
            transport_incarnation: adapter.generation(),
            operation_nonce: 0,
        };
        static PARENT: u8 = 1;
        let endpoint = SourceParentEndpoint {
            struct_size: std::mem::size_of::<SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
            callback: Some(no_source_authority),
        };
        let mut installed = None;
        adapter
            .install_source_parent(device, &endpoint, &installation, &mut installed)
            .expect("installed");
        assert!(matches!(
            installed,
            Some(SourceParentInstallReply::Returned(Status::OK))
        ));
        Self {
            adapter,
            security,
            device,
            peer,
            installation,
            loads: 0,
            plan: None,
            pool: None,
            layers_span: None,
            disk_directory: None,
        }
    }

    /// **Loads one artifact through the model-load words over `seats` seats** and binds an
    /// executable to it, as the host's serving executor does.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        &mut self,
        manifest: &ExecutionManifest,
        snapshot: &ModelSnapshotRepr,
        context_positions: u64,
        row_bytes: u64,
        seats: u32,
        prefill_chunk: u64,
        chunks: impl FnOnce(
            &mut dyn FnMut(u32, u64, &[u8], tenta_core_types::ContentHash) -> ServingResult<()>,
        ) -> ServingResult<()>,
    ) -> Resident {
        self.load_spanning(
            manifest,
            snapshot,
            context_positions,
            row_bytes,
            seats,
            prefill_chunk,
            false,
            chunks,
        )
    }

    /// [`Host::load`], and with `tensor` the load spans the host's pair as an in-process tensor
    /// group (`span_tensor` between `begin_model_load` and the first chunk, rank zero the first
    /// card), as `tenta --devices 0,1 --span tensor` loads it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_spanning(
        &mut self,
        manifest: &ExecutionManifest,
        snapshot: &ModelSnapshotRepr,
        context_positions: u64,
        row_bytes: u64,
        seats: u32,
        prefill_chunk: u64,
        tensor: bool,
        chunks: impl FnOnce(
            &mut dyn FnMut(u32, u64, &[u8], tenta_core_types::ContentHash) -> ServingResult<()>,
        ) -> ServingResult<()>,
    ) -> Resident {
        self.try_load_spanning(
            manifest,
            snapshot,
            context_positions,
            row_bytes,
            seats,
            prefill_chunk,
            tensor,
            chunks,
        )
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"))
    }

    /// [`Host::load_spanning`], answering a refused seal with its refusal and the device's reason
    /// (ABI 42) instead of panicking.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_load_spanning(
        &mut self,
        manifest: &ExecutionManifest,
        snapshot: &ModelSnapshotRepr,
        context_positions: u64,
        row_bytes: u64,
        seats: u32,
        prefill_chunk: u64,
        tensor: bool,
        chunks: impl FnOnce(
            &mut dyn FnMut(u32, u64, &[u8], tenta_core_types::ContentHash) -> ServingResult<()>,
        ) -> ServingResult<()>,
    ) -> Result<Resident, super::async_card_tests::SealRefused> {
        self.loads += 1;
        let context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: self.security,
            device_incarnation: self.device.generation(),
            source_operation: SourceOperationContext {
                row_id: 1,
                row_incarnation: 1,
                operation_nonce: self.loads,
                ..self.installation
            },
        };
        let capability = self
            .adapter
            .get_model_load_capability(self.device, snapshot.profile, &context.source_operation)
            .expect("the profile's capability row");
        for tensor in &manifest.tensors {
            assert!(capability.advertises(tensor.encoding), "{}", tensor.name);
        }
        assert_ne!(
            capability.supported_schedule_classes & (1 << manifest.schedule_class),
            0
        );
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: self
                .pool
                .map_or(WorkspacePolicyRepr::POOL_WHOLE, |(kind, _)| kind),
            pool_reserved: 0,
            pool_value: self.pool.map_or(0, |(_, value)| value),
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats,
            seats_reserved: 0,
            selected_context: context_positions,
            prefill_chunk_tokens: prefill_chunk,
        };
        let address =
            ContentHashRepr::of(&manifest.content_address().expect("an address")).expect("a hash");
        let mut reply = None;
        let pair = self
            .adapter
            .begin_model_load(
                self.device,
                &context,
                &manifest.encode().expect("encoded"),
                address,
                snapshot,
                &policy,
                &mut reply,
            )
            .expect("begun");
        if tensor {
            let peer = self.peer.expect("a pair was opened");
            self.adapter
                .span_tensor(
                    pair.load,
                    &context,
                    &[
                        tenta_device::plugin::repr::TensorRankRepr::new(self.device),
                        tenta_device::plugin::repr::TensorRankRepr::new(peer),
                    ],
                )
                .expect("the load spans the pair as a tensor group");
        } else if let Some(end) = self.layers_span {
            let peer = self.peer.expect("a pair was opened");
            let layers = u32::try_from(snapshot.shape.layers).expect("the layers");
            self.adapter
                .span_model(
                    pair.load,
                    &context,
                    &[
                        tenta_device::plugin::repr::DeviceStageRepr::new(self.device, end),
                        tenta_device::plugin::repr::DeviceStageRepr::new(peer, layers),
                    ],
                )
                .expect("the load spans the pair by layers");
        }
        if let Some(directory) = self.disk_directory.clone() {
            let repr = tenta_device::plugin::repr::DiskDirectoryRepr::of(
                directory.to_str().expect("a path of text"),
            )
            .expect("a directory the word takes");
            if let Err(error) = self.adapter.set_disk_directory(pair.load, &context, &repr) {
                panic!(
                    "the disk directory is taken: {error:?}: {}",
                    self.refusal_detail()
                );
            }
        }
        if let Some(plan) = self.plan.clone() {
            let mut answer = plan.clone();
            if let Err(error) =
                self.adapter
                    .set_precision_plan(pair.load, &context, &plan, &mut answer)
            {
                panic!("the plan is taken: {error:?}: {}", self.refusal_detail());
            }
        }
        let adapter = &mut self.adapter;
        // the first chunk the backend refuses (a cut refused at the last write), answered as the
        // seal's refusal with the device's reason
        let mut refused = None;
        chunks(&mut |component, offset, bytes, chunk| {
            if refused.is_none()
                && let Err(refusal) = adapter.write_model_chunk(
                    pair.load,
                    &context,
                    component,
                    offset,
                    bytes,
                    ContentHashRepr::of(&chunk).expect("a hash"),
                )
            {
                refused = Some(refusal);
            }
            Ok(())
        })
        .expect("the artifact's chunks");
        if let Some(refusal) = refused {
            return Err((refusal, self.refusal_detail()));
        }
        let model = match self.adapter.seal_model(pair.load, pair.workspace, &context) {
            Ok(model) => model,
            Err(refusal) => return Err((refusal, self.refusal_detail())),
        };
        let executable = self
            .adapter
            .compile_region(self.device, &ArtifactRepr::NULL)
            .expect("a resident executable");
        let input = self.adapter.alloc(self.device, 4096).expect("an input");
        let output = self
            .adapter
            .alloc(self.device, row_bytes)
            .expect("an output");
        let buffers = [
            ExecutionBufferRepr::new(input, 0, 4096, 0, ExecutionBufferRepr::ACCESS_READ),
            ExecutionBufferRepr::new(output, 0, row_bytes, 1, ExecutionBufferRepr::ACCESS_WRITE),
        ];
        let info = BindInfoRepr {
            struct_size: std::mem::size_of::<BindInfoRepr>(),
            constraint_profile: ProfileRefRepr::new(
                "decoder",
                1,
                ContentHashRepr::ZERO,
                ContentHashRepr::ZERO,
            )
            .expect("the decoder profile"),
            carries_exact_requirement: 0,
            security: self.security,
            allocations: SliceRepr::empty(),
        };
        self.adapter
            .bind(executable, &info, &buffers)
            .expect("bound");
        let resident = Resident {
            model,
            workspace: pair.workspace,
            executable,
        };
        let seat = self.seat(&resident, 0);
        self.adapter
            .bind_model(executable, &seat)
            .expect("the executable bound to its model");
        Ok(resident)
    }

    /// **A model-load context as a load's**, each one a fresh operation.
    pub(super) fn context(&mut self) -> ModelLoadContextRepr {
        self.loads += 1;
        ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: self.security,
            device_incarnation: self.device.generation(),
            source_operation: SourceOperationContext {
                row_id: 1,
                row_incarnation: 1,
                operation_nonce: self.loads,
                ..self.installation
            },
        }
    }

    pub(super) fn seat(&self, resident: &Resident, slot: u32) -> SeatContextRepr {
        SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: self.security,
            device_incarnation: self.device.generation(),
            model: resident.model,
            workspace: resident.workspace,
            slot,
            reserved: 0,
        }
    }

    pub(super) fn encode(
        &mut self,
        resident: &Resident,
        slot: u32,
        window: &FeatureWindowInput<'_>,
    ) -> Result<u64, Status> {
        let seat = self.seat(resident, slot);
        self.adapter
            .encode_features(resident.executable, &seat, window)
            .map_err(|refusal| refusal.status())
    }
}

/// The rows a seat of the tower holds, read inside the backend.
fn seat_rows(resident: &Resident, slot: usize) -> Vec<f32> {
    let mut backend = executor::backend();
    let model = backend
        .resident_model(resident.model.0.raw)
        .expect("the tower is resident");
    model
        .vision_model()
        .expect("a vision tower")
        .rows(slot)
        .expect("the seat's rows")
}

/// **The tower model itself**, inside the backend: `f` over it under the backend's lock.
fn with_tower<T>(
    resident: &Resident,
    f: impl FnOnce(&mut crate::kernels::vision_model::AmdVisionModel) -> T,
) -> T {
    let mut backend = executor::backend();
    let model = backend
        .resident_model(resident.model.0.raw)
        .expect("the tower is resident");
    f(model.vision_model_mut().expect("a vision tower"))
}

/// The Qwen 3.8 tower's row pool: two of the largest images, `2 · 4,096 · 5,120 · 2` bytes,
/// whatever the seats.
const TOWER_POOL_BYTES: u64 = 83_886_080;

/// **The bytes the tower seats' ranges span now**, the placement ledger held to charge the whole
/// row pool in host memory whatever they span.
fn in_use(host: &mut Host, resident: &Resident) -> u64 {
    let ledger = host
        .adapter
        .get_placement_ledger(&host.seat(resident, 0))
        .expect("the ledger");
    assert_eq!(
        ledger.cache, TOWER_POOL_BYTES,
        "the ledger charges the row pool"
    );
    assert_eq!(
        ledger.cache_in_host, ledger.cache,
        "the pool is host memory"
    );
    with_tower(resident, |vision| vision.region_bytes_in_use())
}

/// `seat`'s range of the tower's pool as `(first unit, units)`.
fn range_of(resident: &Resident, seat: usize) -> Option<(u64, u64)> {
    with_tower(resident, |vision| vision.region_range(seat)).map(|range| (range.start, range.units))
}

/// The windows a seat of the tower holds, read inside the backend.
fn seat_windows(resident: &Resident, slot: usize) -> Vec<(u16, u16)> {
    let mut backend = executor::backend();
    let model = backend
        .resident_model(resident.model.0.raw)
        .expect("the tower is resident");
    model
        .vision_model()
        .and_then(|vision| vision.seat(slot))
        .expect("a vision seat")
        .windows
        .clone()
}

/// The worst cosine of `got` against `want`, row by row.
fn worst_cosine(got: &[f32], want: &[f32], width: usize) -> f64 {
    assert_eq!(got.len(), want.len());
    got.chunks_exact(width)
        .zip(want.chunks_exact(width))
        .map(|(g, w)| {
            let (mut dot, mut gg, mut ww) = (0.0_f64, 0.0_f64, 0.0_f64);
            for (a, b) in g.iter().zip(w) {
                let (a, b) = (f64::from(*a), f64::from(*b));
                dot += a * b;
                gg += a * a;
                ww += b * b;
            }
            dot / (gg.sqrt() * ww.sqrt())
        })
        .fold(1.0, f64::min)
}

/// A smooth synthetic image's patches, in merge-group order (the engine-level check's pattern).
fn synthetic_patches(grid_w: usize, grid_h: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(grid_w * grid_h * 768);
    for t in 0..grid_w * grid_h {
        let (row, col) = crate::kernels::vision_tower::merge_position(t, grid_w);
        for c in 0..3 {
            for ky in 0..16 {
                for kx in 0..16 {
                    let (y, x) = ((row * 16 + ky) as f32, (col * 16 + kx) as f32);
                    let v = 0.6 * (x * 0.05 + c as f32).sin() * (y * 0.031).cos()
                        + 0.3 * ((x + y) * 0.013 * (c + 1) as f32).sin();
                    out.push(v.clamp(-1.0, 1.0));
                }
            }
        }
    }
    out
}

/// **The vision tower through the plugin's words**: the mmproj loaded and sealed under its own
/// profile, the region declared, two windows appended into one seat and the same window alone into
/// another, every row within cosine 0.9999 of the CPU oracle, the ledger charging the tower's one
/// row pool whatever the seats hold, each seat's region a range of it of exactly its rows in
/// 4,096-byte units (none at the seal, moved by a second window with the first window's rows
/// carried bit for bit, given back by `drop_cross`), a window no contiguous range holds answered
/// `BUSY` (`tower-region-exhausted`) with the seat unchanged, and every refusal by name — with a
/// Whisper model resident beside it that refuses an image window.
#[test]
#[ignore = "opens /dev/kfd and needs the 931 MB Qwen 3.8 mmproj and the Whisper base file"]
fn the_vision_tower_answers_image_windows_through_group_32() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mmproj = path(
        "TENTA_MMPROJ_BF16",
        tenta_test_models::path("mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf"),
    );
    let began = Instant::now();
    let (artifact, file) = tenta_serving::vision_artifact::vision_artifact_from_path(&mmproj)
        .expect("the mmproj artifact");
    println!(
        "vision-s3 artifact ms={:.0}",
        began.elapsed().as_secs_f64() * 1e3
    );
    let vision = artifact.vision().expect("the block").clone();
    let width = vision.projection as usize;
    let mut host = Host::open();
    let began = Instant::now();
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        artifact.metadata.shape.context as u64,
        width as u64 * 4,
        2,
        64,
        |write| artifact.for_each_chunk(&file, write),
    );
    println!(
        "vision-s3 load+seal ms={:.0}",
        began.elapsed().as_secs_f64() * 1e3
    );
    drop(file);

    // the region a seat holds: rows of the text model's width, several image windows
    let region = host
        .adapter
        .get_cross_region(&host.seat(&tower, 0))
        .expect("the region");
    assert_eq!(
        (
            region.needs_cross,
            region.bins,
            region.frames,
            region.cross_positions,
            region.row_width
        ),
        (1, 768, 16_384, 4096, 5120)
    );
    // half rows, the text model's activation type (ADR-0065 Amendment A): at most 40 MiB a seat
    assert_eq!(region.bytes, 4096 * 5120 * 2);
    assert_eq!(
        region.flags,
        CROSS_REGION_FLAG_EMBEDDING_ROWS
            | CROSS_REGION_FLAG_MULTI_WINDOW
            | CROSS_REGION_FLAG_IMAGE_WINDOWS
    );
    let ledger = host
        .adapter
        .get_placement_ledger(&host.seat(&tower, 0))
        .expect("the ledger");
    println!(
        "vision-s3 ledger weights={} cache={} cache_in_host={} working={} host={} consistent={}",
        ledger.weights,
        ledger.cache,
        ledger.cache_in_host,
        ledger.working,
        ledger.host,
        ledger.consistent
    );
    // one row pool for the tower, two of the largest images whatever the seats
    assert_eq!(ledger.cache, 2 * region.bytes, "the row pool");
    assert_eq!(
        in_use(&mut host, &tower),
        0,
        "no seat holds a range before a window"
    );
    assert!(ledger.weights > 900 << 20, "the half planes and vectors");

    // the reference window: 8 x 6 patches of the 128 x 96 image, 12 rows
    let patches = floats(&PathBuf::from(format!(
        "{}/../../../evidence/TF-P02-104/qwen-vl-reference/patches-128x96.f32",
        env!("CARGO_MANIFEST_DIR")
    )));
    let image = FeatureWindowInput::image(8, 6, 768, &patches);
    let began = Instant::now();
    assert_eq!(host.encode(&tower, 0, &image), Ok(12));
    println!(
        "vision-s3 encode grid=8x6 ms={:.1}",
        began.elapsed().as_secs_f64() * 1e3
    );
    let first = seat_rows(&tower, 0);
    assert_eq!(first.len(), 12 * width);
    // 12 rows of 10,240 bytes: exactly 30 pages
    assert_eq!(in_use(&mut host, &tower), 122_880, "one region of 12 rows");
    assert_eq!(range_of(&tower, 0), Some((0, 30)), "first fit");
    // a second window appends: 6 x 6 patches, 9 more rows after the first window's
    let six = synthetic_patches(6, 6);
    assert_eq!(
        host.encode(&tower, 0, &FeatureWindowInput::image(6, 6, 768, &six)),
        Ok(9)
    );
    let both = seat_rows(&tower, 0);
    assert_eq!(both.len(), 21 * width);
    assert_eq!(seat_windows(&tower, 0), vec![(8, 6), (6, 6)]);
    // 21 rows, 215,040 bytes rounded up to 53 pages; the 12-row region given back
    assert_eq!(
        in_use(&mut host, &tower),
        217_088,
        "the region grew to 21 rows"
    );
    assert_eq!(
        range_of(&tower, 0),
        Some((30, 53)),
        "a new range past the old, which was given back"
    );
    assert!(
        both[..12 * width]
            .iter()
            .zip(&first)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "appending moved the first window's rows"
    );
    // the same window alone on the other seat answers the same bits
    assert_eq!(host.encode(&tower, 1, &image), Ok(12));
    assert_eq!(
        in_use(&mut host, &tower),
        217_088 + 122_880,
        "two seats' regions"
    );
    let alone = seat_rows(&tower, 1);
    assert!(
        alone
            .iter()
            .zip(&first)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "a window's rows depend on its seat"
    );

    // the rows against the CPU oracle
    let began = Instant::now();
    let oracle = tenta_vision_tower::VisionTower::load(&mmproj).expect("the oracle");
    let want_first = oracle.forward(8, 6, &patches).expect("the oracle's 8 x 6");
    let want_six = oracle.forward(6, 6, &six).expect("the oracle's 6 x 6");
    println!(
        "vision-s3 oracle ms={:.0}",
        began.elapsed().as_secs_f64() * 1e3
    );
    let cosine_first = worst_cosine(&both[..12 * width], &want_first, width);
    let cosine_six = worst_cosine(&both[12 * width..], &want_six, width);
    println!(
        "vision-s3 card-vs-oracle 8x6 worst-cosine={cosine_first:.6} 6x6 worst-cosine={cosine_six:.6}"
    );
    assert!(cosine_first >= 0.9999, "8x6: {cosine_first}");
    assert!(cosine_six >= 0.9999, "6x6: {cosine_six}");

    // the refusals, each before any work and none fencing the session
    let mel = vec![0.0_f32; 80 * 3000];
    assert_eq!(
        host.encode(&tower, 0, &FeatureWindowInput::mel(80, 3000, &mel)),
        Err(Status::INVALID),
        "a mel window on the tower"
    );
    let wrong = vec![0.0_f32; 48 * 1024];
    assert_eq!(
        host.encode(&tower, 0, &FeatureWindowInput::image(8, 6, 1024, &wrong)),
        Err(Status::INVALID),
        "a patch vector of 1024 values"
    );
    let odd = vec![0.0_f32; 42 * 768];
    assert_eq!(
        host.encode(&tower, 0, &FeatureWindowInput::image(7, 6, 768, &odd)),
        Err(Status::INVALID),
        "an odd grid side"
    );
    let past = vec![0.0_f32; 130 * 128 * 768];
    assert_eq!(
        host.encode(&tower, 0, &FeatureWindowInput::image(130, 128, 768, &past)),
        Err(Status::INVALID),
        "more patches than a window holds"
    );
    assert_eq!(
        seat_rows(&tower, 0).len(),
        21 * width,
        "the refusals moved nothing"
    );
    // no contiguous range: the pool cut to what the seats span now (seat 1 at units 0..30, seat 0
    // at 30..83), so 33 rows (83 units) beside seat 0's own find none
    assert_eq!(range_of(&tower, 0), Some((30, 53)));
    assert_eq!(range_of(&tower, 1), Some((0, 30)));
    let live = in_use(&mut host, &tower);
    with_tower(&tower, |vision| vision.set_region_capacity(live));
    assert_eq!(
        host.encode(&tower, 0, &image),
        Err(Status::BUSY),
        "tower-region-exhausted"
    );
    let kept = seat_rows(&tower, 0);
    assert!(
        kept.len() == both.len()
            && kept
                .iter()
                .zip(&both)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "an exhausted region moved the seat's rows"
    );
    assert_eq!(seat_windows(&tower, 0), vec![(8, 6), (6, 6)]);
    assert_eq!(
        in_use(&mut host, &tower),
        live,
        "an exhausted region holds nothing more"
    );
    // the cap lifted, the same window lands after the 21 rows, which keep their bits
    assert_eq!(
        range_of(&tower, 0),
        Some((30, 53)),
        "the seat's range unchanged"
    );
    with_tower(&tower, |vision| vision.set_region_capacity(u64::MAX));
    assert_eq!(
        host.encode(&tower, 0, &image),
        Ok(12),
        "BUSY fenced nothing"
    );
    let grown = seat_rows(&tower, 0);
    assert_eq!(grown.len(), 33 * width);
    assert!(
        grown[..21 * width]
            .iter()
            .zip(&both)
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && grown[21 * width..]
                .iter()
                .zip(&first)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the grown region's rows"
    );
    // 33 rows: 337,920 bytes in 83 pages
    assert_eq!(in_use(&mut host, &tower), 339_968 + 122_880);
    assert_eq!(range_of(&tower, 0), Some((83, 83)));
    // the largest window takes half the pool; nothing was promised for one more, and no run is left to move the rows to
    host.adapter
        .drop_cross(&host.seat(&tower, 1))
        .expect("dropped");
    assert!(
        seat_rows(&tower, 1).is_empty(),
        "drop_cross empties the seat"
    );
    assert_eq!(
        in_use(&mut host, &tower),
        339_968,
        "drop_cross gives the region back"
    );
    let largest = synthetic_patches(128, 128);
    let began = Instant::now();
    assert_eq!(
        host.encode(
            &tower,
            1,
            &FeatureWindowInput::image(128, 128, 768, &largest)
        ),
        Ok(4096)
    );
    println!(
        "vision-s3 encode grid=128x128 ms={:.1}",
        began.elapsed().as_secs_f64() * 1e3
    );
    drop(largest);
    assert_eq!(
        host.encode(&tower, 1, &image),
        Err(Status::BUSY),
        "tower-region-exhausted"
    );
    assert_eq!(seat_rows(&tower, 1).len(), 4096 * width);
    assert_eq!(
        in_use(&mut host, &tower),
        339_968 + (40 << 20),
        "half the pool"
    );
    // after drop_cross a seat takes a window again and answers the first call's bits
    host.adapter
        .drop_cross(&host.seat(&tower, 1))
        .expect("dropped");
    assert_eq!(host.encode(&tower, 1, &image), Ok(12));
    assert!(
        seat_rows(&tower, 1)
            .iter()
            .zip(&first)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "a dropped and refilled seat answers other bits"
    );

    // a Whisper model beside the tower refuses an image window by name
    let (speech, bytes) = tenta_serving::whisper_artifact::artifact_from_path(&path(
        "TF_WHISPER_GGML",
        tenta_test_models::path("whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin"),
    ))
    .expect("the Whisper artifact");
    let whisper = host.load(
        &speech.manifest,
        &speech.load_snapshot().expect("the snapshot"),
        speech.metadata.shape.context as u64,
        speech.metadata.shape.vocabulary as u64 * 4,
        1,
        64,
        |write| speech.for_each_chunk(&bytes, write),
    );
    assert_eq!(
        host.encode(&whisper, 0, &image),
        Err(Status::INVALID),
        "an image window on Whisper"
    );
    let whisper_region = host
        .adapter
        .get_cross_region(&host.seat(&whisper, 0))
        .expect("Whisper's region");
    assert_eq!(
        (whisper_region.flags, whisper_region.row_width),
        (0, 0),
        "Whisper's region is cross keys and values"
    );
    // the tower still answers after every refusal
    assert_eq!(host.encode(&tower, 0, &image), Ok(12));
    // every region given back: the seats hold nothing
    for slot in 0..2 {
        host.adapter
            .drop_cross(&host.seat(&tower, slot))
            .expect("dropped");
    }
    assert_eq!(in_use(&mut host, &tower), 0, "every region given back");

    // ---- the host's promise: drop_cross, reserve_seat of every window's rows, the windows in
    // place, then drop_cross and a zero promise ---------------------------------------------------
    let (seat0, seat1) = (host.seat(&tower, 0), host.seat(&tower, 1));
    let reserve = |host: &mut Host, seat: &SeatContextRepr, rows: u64| {
        host.adapter
            .reserve_seat(seat, rows)
            .map(|answer| {
                (
                    answer.granted,
                    answer.blocks_wanted,
                    answer.blocks_available,
                )
            })
            .map_err(|refusal| refusal.status())
    };
    host.adapter.drop_cross(&seat0).expect("dropped");
    assert_eq!(reserve(&mut host, &seat0, 21), Ok((1, 0, 0)), "granted");
    assert_eq!(
        range_of(&tower, 0),
        Some((0, 53)),
        "the promise is the range"
    );
    assert_eq!(in_use(&mut host, &tower), 217_088);
    assert_eq!(host.encode(&tower, 0, &image), Ok(12));
    assert_eq!(
        host.encode(&tower, 0, &FeatureWindowInput::image(6, 6, 768, &six)),
        Ok(9)
    );
    assert_eq!(range_of(&tower, 0), Some((0, 53)), "both windows in place");
    let promised = seat_rows(&tower, 0);
    assert!(
        promised.len() == both.len()
            && promised
                .iter()
                .zip(&both)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "windows written in place answer the moved windows' bits"
    );
    assert_eq!(
        reserve(&mut host, &seat0, 12),
        Err(Status::INVALID),
        "tower-seat-holds-rows: a promise over held rows"
    );
    assert_eq!(
        reserve(&mut host, &seat0, 0),
        Ok((1, 0, 0)),
        "a zero promise over held rows keeps them"
    );
    assert_eq!(seat_rows(&tower, 0).len(), 21 * width);
    // the pool holds 8,192 rows: a promise past it answers the pool's rows; the rest of the pool
    // (20,427 units after seat 0's 53) holds 8,170 whole rows
    assert_eq!(reserve(&mut host, &seat1, 9000), Ok((0, 9000, 8192)));
    assert_eq!(reserve(&mut host, &seat1, 8171), Ok((0, 8171, 8170)));
    assert_eq!(range_of(&tower, 1), None, "a shortfall cuts nothing");
    assert_eq!(reserve(&mut host, &seat1, 8170), Ok((1, 0, 0)));
    // two seats fill the pool: a window past seat 0's promise finds no range
    assert_eq!(
        host.encode(&tower, 0, &image),
        Err(Status::BUSY),
        "tower-region-exhausted"
    );
    assert_eq!(range_of(&tower, 0), Some((0, 53)));
    assert_eq!(seat_rows(&tower, 0).len(), 21 * width, "the seat unchanged");
    // seat 1's promise given back, the window moves seat 0 to a range of 33 rows
    assert_eq!(reserve(&mut host, &seat1, 0), Ok((1, 0, 0)));
    assert_eq!(range_of(&tower, 1), None);
    assert_eq!(host.encode(&tower, 0, &image), Ok(12));
    assert_eq!(range_of(&tower, 0), Some((53, 83)));
    host.adapter.drop_cross(&seat0).expect("dropped");
    assert_eq!(reserve(&mut host, &seat0, 0), Ok((1, 0, 0)));
    assert_eq!(in_use(&mut host, &tower), 0, "every promise given back");

    // ---- one request of two pictures of 146 x 110 patches: promised together, both are taken, the second with the bits of
    // the first; a third is more than the pool holds ----------------------------------------------------------------------
    let large = synthetic_patches(146, 110);
    let picture = FeatureWindowInput::image(146, 110, 768, &large);
    assert_eq!(reserve(&mut host, &seat0, 8030), Ok((1, 0, 0)));
    for _ in 0..2 {
        assert_eq!(host.encode(&tower, 0, &picture), Ok(4015));
    }
    let rows = seat_rows(&tower, 0);
    let (first, second) = rows.split_at(4015 * width);
    assert_eq!(first.len(), second.len());
    assert!(
        first
            .iter()
            .zip(second)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert_eq!(
        host.encode(&tower, 0, &picture),
        Err(Status::INVALID),
        "image-rows-past-the-region"
    );
    assert_eq!(seat_rows(&tower, 0).len(), 8030 * width);
    host.adapter.drop_cross(&seat0).expect("dropped");
    drop(host);
    executor::reset();
}

/// **A window stopped at its blocks' ends leaves the bits of a whole one** (ABI 91), over the word and on the card: every
/// call but the last answers the ordinary `BUSY` with the whole sentence and leaves the seat without a row; another seat's
/// window between two segments, and a seat given back, make the first begin again; and the rows are bit for bit those of
/// one call.
///
/// **Mutation caught:** a segment that begins a block too late or runs one twice, a residual stream taken from the other
/// seat's window, a stop that leaves its range with the seat, a seat given back whose window goes on.
#[test]
#[ignore = "opens /dev/kfd and needs the 931 MB Qwen 3.8 mmproj and NemoChonk Nano's of 1.2 GB"]
fn a_window_stopped_at_its_blocks_ends_leaves_the_bits_of_a_whole_one() {
    stops_leave_the_bits("mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf", 768, [768, 32]);
    stops_leave_the_bits(NANO_TOWER, 588, [32 * 24 + 23, 8 * 4 + 3]);
}

/// The tower of the file `mmproj`, whose patches have `values` and which leaves `rows` of the two windows, stops and goes on.
fn stops_leave_the_bits(mmproj: &str, values: u32, rows: [u64; 2]) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mmproj = tenta_test_models::path(mmproj);
    let (artifact, file) =
        tenta_serving::vision_artifact::vision_artifact_from_path(&PathBuf::from(mmproj))
            .expect("the mmproj artifact");
    let vision = artifact.vision().expect("the block").clone();
    let (width, blocks) = (vision.projection as usize, vision.blocks as usize);
    let mut host = Host::open();
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        artifact.metadata.shape.context as u64,
        width as u64 * 4,
        2,
        64,
        |write| artifact.for_each_chunk(&file, write),
    );
    let patches = |across: usize, down: usize| {
        let mut own = synthetic_patches(across, down);
        own.truncate(across * down * values as usize);
        own
    };
    let (own, other) = (patches(64, 48), patches(16, 8));
    let window = FeatureWindowInput::image(64, 48, values, &own);
    let beside = FeatureWindowInput::image(16, 8, values, &other);
    let bits = |rows: Vec<f32>| rows.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    assert_eq!(host.encode(&tower, 0, &window), Ok(rows[0]));
    let whole = bits(seat_rows(&tower, 0));
    assert_eq!(host.encode(&tower, 1, &beside), Ok(rows[1]));
    let whole_beside = bits(seat_rows(&tower, 1));
    let give_back = |host: &mut Host, slot: u32| {
        let seat = host.seat(&tower, slot);
        host.adapter.drop_cross(&seat).expect("the rows given back");
    };
    // the segments a window of this budget takes, the seat empty until the last
    let segments = |host: &mut Host, cut_ms: u16| {
        let mut calls = 1;
        while let Err(status) = host.encode(&tower, 0, &window.within(cut_ms)) {
            assert_eq!(status, Status::BUSY);
            assert_eq!(
                host.refusal_detail(),
                tenta_device::plugin::repr::TOWER_PASS_CUT
            );
            assert_eq!(
                range_of(&tower, 0),
                None,
                "a pass that stopped left a range"
            );
            calls += 1;
            assert!(calls <= blocks + 1, "the pass does not go on");
        }
        calls
    };
    let mut taken = Vec::new();
    for cut_ms in [1, 25, u16::MAX] {
        give_back(&mut host, 0);
        taken.push(segments(&mut host, cut_ms));
        assert!(
            bits(seat_rows(&tower, 0)) == whole,
            "{cut_ms} ms: {taken:?} segments"
        );
    }
    assert!(
        taken[0] > taken[1] && taken[1] > 1 && taken[2] == 1,
        "{taken:?}"
    );
    // another seat's window takes the tower, then the seat is given back: the first begins again each time
    for given_back in [false, true] {
        give_back(&mut host, 0);
        for _ in 0..3 {
            assert_eq!(host.encode(&tower, 0, &window.within(1)), Err(Status::BUSY));
        }
        if given_back {
            give_back(&mut host, 0);
        } else {
            give_back(&mut host, 1);
            assert_eq!(host.encode(&tower, 1, &beside), Ok(rows[1]));
            assert!(
                bits(seat_rows(&tower, 1)) == whole_beside,
                "the window between"
            );
        }
        let again = segments(&mut host, 1);
        assert!(
            again >= taken[0],
            "{again} segments of a window begun again"
        );
        assert!(bits(seat_rows(&tower, 0)) == whole, "{again} segments");
        taken.push(again);
    }
    println!(
        "vision-stop values={values} grid=64x48 segments at 1 ms, 25 ms, whole, after a window between, after a drop: {taken:?}"
    );
    drop(host);
    executor::reset();
}

/// NemoChonk Nano's vision tower as its file stores it.
pub(super) const NANO_TOWER: &str = "whole/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf";

/// A picture of smooth waves, or of the steps of print, as Nano's tower takes it: patches of 14 by 14 in raster order.
pub(super) fn nano_patches(across: usize, down: usize, steps: bool) -> Vec<f32> {
    (0..across * down * 588)
        .map(|value| {
            let (patch, own) = (value / 588, value % 588);
            let x = (patch % across * 14 + own % 14) as f32;
            let y = (patch / across * 14 + own % 196 / 14) as f32;
            let wave = (x * 0.05 + (own / 196) as f32).sin() + (y * 0.031).cos();
            if steps { wave.signum() * 1.7 } else { wave }
        })
        .collect()
}

/// **Nano's tower answers the CPU oracle's rows** from its `Q8_0` mmproj over the plugin's words: two pictures behind one
/// another in one seat, wider than high and the other way round. The oracle's products are `f32`, so a row is held to a
/// cosine, not to its bits. A picture's rows are the same bits behind any other picture; a side past the tower's is
/// refused, and the seat stays as it was.
///
/// **Mutation caught:** a key turned by its column where its row stands, the merger's second line left out, a break row
/// written behind the last line, a table of the picture before left on the card.
#[test]
#[ignore = "opens /dev/kfd and needs NemoChonk Nano's mmproj of 1.2 GB"]
fn nanos_tower_answers_the_oracles_rows() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let path = tenta_test_models::path(NANO_TOWER);
    let windows = [(16, 6, false), (6, 12, true)]
        .map(|(across, down, steps)| (across, down, nano_patches(across, down, steps)));
    let named = windows
        .each_ref()
        .map(|(across, down, patches)| (*across, *down, patches.as_slice()));
    let oracle = tenta_vision_tower::nemochonk_rows(path, &named).expect("the oracle");
    let (artifact, file) =
        tenta_serving::vision_artifact::vision_artifact_from_path(&PathBuf::from(path))
            .expect("the mmproj artifact");
    let width = artifact.vision().expect("the block").projection as usize;
    let mut host = Host::open();
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        artifact.metadata.shape.context as u64,
        width as u64 * 4,
        2,
        64,
        |write| artifact.for_each_chunk(&file, write),
    );
    let window = |own: usize| {
        let (across, down, patches) = named[own];
        FeatureWindowInput::image(across as u16, down as u16, 588, patches)
    };
    let rows = named.map(|(across, down, _)| across * down / 4 + down / 2 - 1);
    for (own, left) in rows.into_iter().enumerate() {
        assert_eq!(host.encode(&tower, 1, &window(own)), Ok(left as u64));
    }
    let mine = seat_rows(&tower, 1);
    let worst = worst_cosine(&mine, &oracle.concat(), width);
    println!("nano-tower rows={rows:?} worst cosine={worst:.6}");
    assert!(worst >= 0.9999, "{worst}");
    let bits = |rows: &[f32]| rows.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    let large = nano_patches(110, 110, true);
    let whole = FeatureWindowInput::image(110, 110, 588, &large);
    assert_eq!(host.encode(&tower, 0, &whole), Ok(3079));
    let seat = host.seat(&tower, 0);
    host.adapter.drop_cross(&seat).expect("the rows given back");
    assert_eq!(host.encode(&tower, 0, &window(1)), Ok(rows[1] as u64));
    assert!(bits(&seat_rows(&tower, 0)) == bits(&mine[rows[0] * width..]));
    let wide = nano_patches(112, 2, false);
    let past = FeatureWindowInput::image(112, 2, 588, &wide);
    assert!(host.encode(&tower, 0, &past).is_err());
    assert_eq!(seat_rows(&tower, 0).len(), rows[1] * width);
    drop(host);
    executor::reset();
}

// ---- ABI 38: the tower attached to the Qwen 3.8 text model (ADR-0065 Amendment A, slice S5) ----

/// The lowest index of the largest value of a logits row: the greedy pick.
pub(super) fn argmax(row: &[f32]) -> u32 {
    let mut best = 0_usize;
    for (index, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = index;
        }
    }
    best as u32
}

impl Host {
    /// One `prefill_rows` call of one chunk on `slot`, answering the row when it decides.
    pub(super) fn prefill(
        &mut self,
        resident: &Resident,
        slot: u32,
        first: u64,
        tokens: &[u32],
        decides: bool,
        vocabulary: usize,
    ) -> Result<Option<Vec<f32>>, Status> {
        let seat = self.seat(resident, 0);
        let chunk = tenta_device::plugin::repr::PrefillChunkInput {
            slot,
            decides,
            decode_row: false,
            first_position: first,
            tokens,
            prompt_end: first + tokens.len() as u64,
        };
        let mut row = vec![0.0_f32; vocabulary];
        let mut rows: Vec<&mut [f32]> = if decides {
            vec![row.as_mut_slice()]
        } else {
            Vec::new()
        };
        self.adapter
            .prefill_rows(resident.executable, &seat, &[chunk], &mut rows)
            .map_err(|refusal| refusal.status())?;
        Ok(decides.then_some(row))
    }

    /// **[`Self::prefill`] carrying a cut budget of `cut_ms` milliseconds** (ABI 80): `Ok(None)` where the backend cut
    /// the pass at a layer's end (its ordinary `BUSY` recorded `a-prompt-pass-cut`, nothing committed), the deciding
    /// row where it ran to its end; any other refusal panics naming the device's record.
    pub(super) fn prefill_cut(
        &mut self,
        resident: &Resident,
        slot: u32,
        first: u64,
        tokens: &[u32],
        cut_ms: u16,
        vocabulary: usize,
    ) -> Option<Vec<f32>> {
        let seat = self.seat(resident, 0);
        let chunk = tenta_device::plugin::repr::PrefillChunkInput {
            slot,
            decides: true,
            decode_row: false,
            first_position: first,
            tokens,
            prompt_end: first + tokens.len() as u64,
        };
        let mut row = vec![0.0_f32; vocabulary];
        match self.adapter.prefill_rows_cut(
            resident.executable,
            &seat,
            &[chunk],
            &mut [row.as_mut_slice()],
            cut_ms,
        ) {
            Ok(_) => Some(row),
            Err(refusal) => {
                let reason = self
                    .adapter
                    .refusal_reason(self.device)
                    .ok()
                    .and_then(|record| record.text().map(str::to_owned))
                    .unwrap_or_default();
                assert!(
                    refusal.status() == Status::BUSY
                        && reason == tenta_device::plugin::repr::PROMPT_PASS_CUT,
                    "a cut prompt call: {refusal:?}: {reason}"
                );
                None
            }
        }
    }

    /// A whole prompt on `slot` from position zero in calls of at most `chunk` tokens, answering
    /// the last call's row.
    pub(super) fn prompt(
        &mut self,
        resident: &Resident,
        slot: u32,
        tokens: &[u32],
        chunk: usize,
        vocabulary: usize,
    ) -> Result<Vec<f32>, Status> {
        let mut first = 0_usize;
        let mut last = None;
        for piece in tokens.chunks(chunk) {
            let decides = first + piece.len() == tokens.len();
            last = self.prefill(resident, slot, first as u64, piece, decides, vocabulary)?;
            first += piece.len();
        }
        last.ok_or(Status::INVALID)
    }

    /// One step of `token` at `position` on `slot`, answering its row.
    pub(super) fn step(
        &mut self,
        resident: &Resident,
        slot: u32,
        token: u32,
        position: u64,
        vocabulary: usize,
    ) -> Result<Vec<f32>, Status> {
        let seat = self.seat(resident, 0);
        let step = tenta_device::plugin::repr::BatchedStepRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::BatchedStepRepr>(),
            slot,
            token,
            position,
        };
        let mut row = vec![0.0_f32; vocabulary];
        let mut presence = [0_u8; 1];
        self.adapter
            .step_rows(
                resident.executable,
                &seat,
                &[step],
                &mut [row.as_mut_slice()],
                &mut presence,
            )
            .map_err(|refusal| refusal.status())?;
        Ok(row)
    }

    /// The seat cut to nothing and given its promise for `positions`.
    pub(super) fn fresh_seat(&mut self, resident: &Resident, slot: u32, positions: u64) {
        let seat = self.seat(resident, slot);
        self.adapter
            .truncate_seat(&seat, 0)
            .expect("cut to nothing");
        let reservation = self
            .adapter
            .reserve_seat(&seat, positions)
            .expect("the promise");
        assert_eq!(reservation.granted, 1, "the pool holds the prompt");
    }
}

/// **The Qwen 3.8 text model reading the tower's rows through `attach_tower`** (ABI 38, ADR-0065
/// Amendment A): the 27B text model and the mmproj loaded beside each other on card 0, the pairing's
/// refusals (roles reversed, a prompt with pads and no rows, a step before every row is consumed, a
/// detach over consumed rows), the reference image's twelve rows substituted for twelve
/// `<|image_pad|>` tokens across two prefill calls, a greedy answer printed as the model says it,
/// and the prefill speed of a prompt with an image of 12 and of 256 rows (rows counted as tokens)
/// beside the tower's own time.
#[test]
#[ignore = "opens /dev/kfd and needs the 19 GB Qwen 3.8 Q4_K_M file and the 931 MB mmproj"]
fn the_text_model_reads_the_towers_rows_through_attach_tower() {
    use crate::plugin::image_rows::QWEN35_IMAGE_PAD_TOKEN;
    use std::rc::Rc;
    use tenta_device::plugin::repr::{ContentHashRepr, ModelHandle, WorkspaceHandle};
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::ports::{PromptEncoder, PromptText};
    use tenta_serving::producer::ManifestProducer;

    let _lock = executor::plugin_lock();
    executor::reset();
    let mmproj = path(
        "TENTA_MMPROJ_BF16",
        tenta_test_models::path("mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf"),
    );
    let qwen = path(
        "TENTA_QWEN38",
        tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf"),
    );
    let mut host = Host::open();

    // ---- the tower, one seat ------------------------------------------------------------------
    let (artifact, file) = tenta_serving::vision_artifact::vision_artifact_from_path(&mmproj)
        .expect("the mmproj artifact");
    let width = artifact.vision().expect("the block").projection as usize;
    let began = Instant::now();
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        artifact.metadata.shape.context as u64,
        width as u64 * 4,
        1,
        64,
        |write| artifact.for_each_chunk(&file, write),
    );
    drop(file);
    println!(
        "vision-s5 tower load+seal ms={:.0}",
        began.elapsed().as_secs_f64() * 1e3
    );

    // ---- the text model, one seat -------------------------------------------------------------
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, &qwen),
        "the text model is admitted: {:?}",
        original.refusal()
    );
    let model = Rc::clone(original.model().expect("the admitted model"));
    let snapshot = model.snapshot().expect("a snapshot");
    let vocabulary = snapshot.shape().vocabulary;
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").expect("a schema id"),
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("a sealed schema");
    let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
    let began = Instant::now();
    let text = host.load(
        produced.manifest(),
        &super::tests::snapshot_repr(&snapshot),
        4096,
        vocabulary as u64 * 4,
        1,
        crate::kernels::working::CHUNK_TOKENS as u64,
        |write| {
            produced
                .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                    write(chunk.component, chunk.offset, chunk.bytes, chunk.hash)
                        .map_err(|error| format!("{error:?}"))?;
                    Ok(())
                })
                .expect("every chunk was written");
            Ok(())
        },
    );
    println!(
        "vision-s5 text load+seal ms={:.0}",
        began.elapsed().as_secs_f64() * 1e3
    );
    assert_eq!(
        ContentHashRepr::of(produced.content_address()).ok(),
        ContentHashRepr::of(&produced.manifest().content_address().expect("an address")).ok()
    );

    // ---- the prompt, from the model's own tokenizer --------------------------------------------
    let encoder = model.encoder_without_framing().expect("an encoder");
    let encode = |text: &str| encoder.encode(&PromptText::markup(text)).expect("encoded");
    assert_eq!(
        encode("<|image_pad|>"),
        vec![QWEN35_IMAGE_PAD_TOKEN],
        "the profile's image placeholder is the tokenizer's"
    );
    // a line of text ahead of the image, so a 16-token group boundary of the chunked delta rule
    // falls inside the twelve-row run and the run can be cut there (a pass of a recurrent model
    // starts only on that grid, `kernels::schedule::admit_group_origin`)
    let prefix = encode("<|im_start|>user\nHere is a photograph.\n<|vision_start|>");
    let suffix = encode(
        "<|vision_end|>Describe this image in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    let prompt_of = |rows: usize| -> Vec<u32> {
        let mut tokens = prefix.clone();
        tokens.extend(std::iter::repeat_n(QWEN35_IMAGE_PAD_TOKEN, rows));
        tokens.extend_from_slice(&suffix);
        tokens
    };
    let spell = |tokens: &[u32]| -> String {
        let bytes: Vec<u8> = tokens
            .iter()
            .flat_map(|token| model.token_bytes(*token).expect("a token's bytes"))
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    };

    // ---- the pairing's refusals -----------------------------------------------------------------
    let text_seat = host.seat(&text, 0);
    let tower_seat = host.seat(&tower, 0);
    assert_eq!(
        host.adapter
            .attach_tower(&tower_seat, &text_seat)
            .map_err(|refusal| refusal.status()),
        Err(Status::INVALID),
        "the roles reversed: the tower takes no rows and the text model is no tower"
    );
    host.adapter
        .attach_tower(&text_seat, &tower_seat)
        .expect("the tower attached");
    host.adapter
        .attach_tower(&text_seat, &tower_seat)
        .expect("the same pairing answered again");
    let prompt = prompt_of(12);
    host.fresh_seat(&text, 0, prompt.len() as u64 + 64);
    assert_eq!(
        host.prompt(&text, 0, &prompt, 256, vocabulary).err(),
        Some(Status::INVALID),
        "image pads with no rows in the tower seat"
    );

    // ---- the reference image: 8 x 6 patches, 12 rows --------------------------------------------
    let patches = floats(&PathBuf::from(format!(
        "{}/../../../evidence/TF-P02-104/qwen-vl-reference/patches-128x96.f32",
        env!("CARGO_MANIFEST_DIR")
    )));
    let began = Instant::now();
    assert_eq!(
        host.encode(&tower, 0, &FeatureWindowInput::image(8, 6, 768, &patches)),
        Ok(12)
    );
    println!(
        "vision-s5 tower grid=8x6 rows=12 ms={:.1}",
        began.elapsed().as_secs_f64() * 1e3
    );
    // a pairing over a tower seat that holds a region is busy; the standing pairing is answered
    let detached = SeatContextRepr {
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        ..tower_seat
    };
    host.adapter
        .attach_tower(&text_seat, &detached)
        .expect("a detach before any row is consumed");
    assert_eq!(
        host.adapter
            .attach_tower(&text_seat, &tower_seat)
            .map_err(|refusal| refusal.status()),
        Err(Status::INVALID),
        "attach-busy: the tower seat holds a region"
    );
    host.adapter.drop_cross(&tower_seat).expect("dropped");
    host.adapter
        .attach_tower(&text_seat, &tower_seat)
        .expect("attached again on empty seats");
    assert_eq!(
        host.encode(&tower, 0, &FeatureWindowInput::image(8, 6, 768, &patches)),
        Ok(12)
    );

    // the run crosses two calls: the first ends inside it, on the delta rule's group grid
    let split = prefix
        .len()
        .next_multiple_of(crate::kernels::schedule::DELTA_GROUP_TOKENS);
    assert!(
        split > prefix.len() && split < prefix.len() + 12,
        "the group boundary {split} falls inside the run of twelve pads after {} tokens",
        prefix.len()
    );
    host.fresh_seat(&text, 0, prompt.len() as u64 + 64);
    let began = Instant::now();
    host.prefill(&text, 0, 0, &prompt[..split], false, vocabulary)
        .expect("the first call, ending inside the run");
    assert_eq!(
        host.step(&text, 0, 13, split as u64, vocabulary).err(),
        Some(Status::INVALID),
        "speech-rows-unconsumed: a step inside the run"
    );
    assert_eq!(
        host.prefill(
            &text,
            0,
            split as u64,
            &prompt[split + 1..],
            true,
            vocabulary
        )
        .err(),
        Some(Status::INVALID),
        "speech-rows-mismatch: a call that drops a pad of the run"
    );
    let row = host
        .prefill(&text, 0, split as u64, &prompt[split..], true, vocabulary)
        .expect("the run continued")
        .expect("a deciding row");
    let prefill_ms = began.elapsed().as_secs_f64() * 1e3;
    // a detach while the seat holds positions that consumed rows is busy
    assert_eq!(
        host.adapter
            .attach_tower(&text_seat, &detached)
            .map_err(|refusal| refusal.status()),
        Err(Status::INVALID),
        "attach-busy: consumed rows in held positions"
    );
    let im_end = encode("<|im_end|>")[0];
    let mut answer = Vec::new();
    let mut token = argmax(&row);
    let began = Instant::now();
    for position in prompt.len()..prompt.len() + 32 {
        answer.push(token);
        if token == im_end {
            break;
        }
        let row = host
            .step(&text, 0, token, position as u64, vocabulary)
            .expect("a step after every row is consumed");
        token = argmax(&row);
    }
    let decode_ms = began.elapsed().as_secs_f64() * 1e3;
    println!(
        "vision-s5 answer prompt={} tokens prefill-ms={prefill_ms:.1} decode-tokens={} decode-ms={decode_ms:.1} ids={answer:?}",
        prompt.len(),
        answer.len()
    );
    println!("vision-s5 answer text={:?}", spell(&answer));

    // ---- prefill speed with an image, rows counted as prompt tokens ------------------------------
    let filler = encode(" the")[0];
    for (label, grid_w, grid_h, patches) in [
        ("128x96", 8_usize, 6_usize, patches.clone()),
        ("512x512-synthetic", 32, 32, synthetic_patches(32, 32)),
    ] {
        let rows = grid_w * grid_h / 4;
        let prompt = prompt_of(rows);
        let text_only: Vec<u32> = prompt
            .iter()
            .map(|token| {
                if *token == QWEN35_IMAGE_PAD_TOKEN {
                    filler
                } else {
                    *token
                }
            })
            .collect();
        for round in 0..2 {
            host.adapter.drop_cross(&tower_seat).expect("dropped");
            host.fresh_seat(&text, 0, prompt.len() as u64 + 64);
            let began = Instant::now();
            assert_eq!(
                host.encode(
                    &tower,
                    0,
                    &FeatureWindowInput::image(grid_w as u16, grid_h as u16, 768, &patches)
                ),
                Ok(rows as u64)
            );
            let tower_ms = began.elapsed().as_secs_f64() * 1e3;
            let began = Instant::now();
            let row = host
                .prompt(&text, 0, &prompt, 256, vocabulary)
                .expect("the image prompt");
            let image_ms = began.elapsed().as_secs_f64() * 1e3;
            // the same length of text alone, rows replaced by an ordinary token
            host.adapter.drop_cross(&tower_seat).expect("dropped");
            host.fresh_seat(&text, 0, prompt.len() as u64 + 64);
            let began = Instant::now();
            host.prompt(&text, 0, &text_only, 256, vocabulary)
                .expect("the text prompt");
            let text_ms = began.elapsed().as_secs_f64() * 1e3;
            let tokens = prompt.len() as f64;
            println!(
                "vision-s5 speed image={label} round={round} rows={rows} prompt-tokens={} tower-ms={tower_ms:.1} \
                 prefill-ms={image_ms:.1} prefill-tok/s={:.0} tower+prefill-ms={:.1} combined-tok/s={:.0} \
                 text-only-prefill-ms={text_ms:.1} text-only-tok/s={:.0} first-token={}",
                prompt.len(),
                tokens / (image_ms / 1e3),
                tower_ms + image_ms,
                tokens / ((tower_ms + image_ms) / 1e3),
                tokens / (text_ms / 1e3),
                argmax(&row),
            );
        }
    }
    drop(host);
    executor::reset();
}

/// **Three client seats with images at once** (ABI 38): the text model and the tower each over
/// three seats, seat `s` paired with seat `s`; seat 0 holds one 12-row image, seat 1 one 48-row
/// image, seat 2 both in two runs. Each prompt is first run alone on seat 0 (greedy tokens and the
/// deciding logits row recorded), then all three are prefilled in interleaved 64-token calls and
/// decoded together in one `step_rows` call per step. Every seat's first row and tokens must equal
/// its solo run bit for bit; a seat whose tower seat is empty is refused.
#[test]
#[ignore = "opens /dev/kfd and needs the 19 GB Qwen 3.8 Q4_K_M file and the 931 MB mmproj"]
fn three_seats_with_images_answer_as_they_do_alone() {
    three_seats_with_images(false);
}

/// **[`three_seats_with_images_answer_as_they_do_alone`] on an in-process tensor pair** (ABI 38 on
/// ABI 23 group 25): the text model spans both cards as a tensor group of two ranks (rank zero on
/// card 0, the tower's card), every rank substituting the same tower rows after its own lookup and
/// turning its share of the heads through the IMROPE rotary. The pair's identity rule is that it
/// equals itself across cuts and batches (not the one card's bits), so every seat's interleaved
/// first row and batched tokens must equal that seat's solo run on the pair bit for bit; the tower
/// is refused on a group where it is not on rank zero's card by the admission's own unit test.
///
/// Both cards: run with no other GPU process on either (`flock` both card locks).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs the 19 GB Qwen 3.8 Q4_K_M file and the 931 MB mmproj"]
fn three_seats_with_images_answer_as_they_do_alone_on_a_tensor_pair() {
    three_seats_with_images(true);
}

/// The body of the two three-seat tests: the text model on one card, or spanning the host's pair as
/// a tensor group (`pair`).
fn three_seats_with_images(pair: bool) {
    use crate::plugin::image_rows::QWEN35_IMAGE_PAD_TOKEN as PAD;
    use std::rc::Rc;
    use tenta_device::plugin::repr::BatchedStepRepr;
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::ports::{PromptEncoder, PromptText};
    use tenta_serving::producer::ManifestProducer;

    const SEATS: u32 = 3;
    const STEPS: usize = 16;
    let _lock = executor::plugin_lock();
    executor::reset();
    let mmproj = path(
        "TENTA_MMPROJ_BF16",
        tenta_test_models::path("mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf"),
    );
    let qwen = path(
        "TENTA_QWEN38",
        tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf"),
    );
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    let label = if pair {
        "vision-multi-tp2"
    } else {
        "vision-multi"
    };
    let (artifact, file) = tenta_serving::vision_artifact::vision_artifact_from_path(&mmproj)
        .expect("the mmproj artifact");
    let width = artifact.vision().expect("the block").projection as usize;
    // the tower on the first card: one card's, or the pair's rank zero
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        artifact.metadata.shape.context as u64,
        width as u64 * 4,
        SEATS,
        64,
        |write| artifact.for_each_chunk(&file, write),
    );
    drop(file);

    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, &qwen),
        "{:?}",
        original.refusal()
    );
    let model = Rc::clone(original.model().expect("the admitted model"));
    let snapshot = model.snapshot().expect("a snapshot");
    let vocabulary = snapshot.shape().vocabulary;
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").expect("a schema id"),
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("a sealed schema");
    let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
    let text = host.load_spanning(
        produced.manifest(),
        &super::tests::snapshot_repr(&snapshot),
        4096,
        vocabulary as u64 * 4,
        SEATS,
        crate::kernels::working::CHUNK_TOKENS as u64,
        pair,
        |write| {
            produced
                .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                    write(chunk.component, chunk.offset, chunk.bytes, chunk.hash)
                        .map_err(|error| format!("{error:?}"))?;
                    Ok(())
                })
                .expect("every chunk was written");
            Ok(())
        },
    );
    {
        // the pair's load is a tensor group of two in-process ranks, its rank zero the tower's card
        let mut backend = executor::backend();
        let text_model = backend
            .resident_model(text.model.0.raw)
            .expect("the text model is resident");
        let (tensor, ranks, card) = (
            text_model.tensor,
            text_model.stage_count(),
            text_model.physical,
        );
        let tower_card = backend
            .resident_model(tower.model.0.raw)
            .expect("the tower is resident")
            .physical;
        assert_eq!(
            (tensor, ranks),
            if pair { (true, 2) } else { (false, 1) },
            "the text model's placement"
        );
        assert_eq!(card, tower_card, "the tower on rank zero's card");
    }

    let encoder = model.encoder_without_framing().expect("an encoder");
    let encode = |text: &str| encoder.encode(&PromptText::markup(text)).expect("encoded");
    let prefix = encode("<|im_start|>user\n<|vision_start|>");
    let middle = encode("<|vision_end|> and <|vision_start|>");
    let suffix = encode(
        "<|vision_end|>Describe what you see in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    let im_end = encode("<|im_end|>")[0];
    let reference = floats(&PathBuf::from(format!(
        "{}/../../../evidence/TF-P02-104/qwen-vl-reference/patches-128x96.f32",
        env!("CARGO_MANIFEST_DIR")
    )));
    let synthetic = synthetic_patches(16, 12);
    // (grid, patches) of the images each seat holds, in window order
    let images: [Vec<(u16, u16, &[f32])>; 3] = [
        vec![(8, 6, &reference)],
        vec![(16, 12, &synthetic)],
        vec![(8, 6, &reference), (16, 12, &synthetic)],
    ];
    let prompts: Vec<Vec<u32>> = images
        .iter()
        .map(|windows| {
            let mut tokens = prefix.clone();
            for (index, (w, h, _)) in windows.iter().enumerate() {
                if index > 0 {
                    tokens.extend_from_slice(&middle);
                }
                let rows = usize::from(*w) * usize::from(*h) / 4;
                tokens.extend(std::iter::repeat_n(PAD, rows));
            }
            tokens.extend_from_slice(&suffix);
            tokens
        })
        .collect();

    let pair = |host: &mut Host, slot: u32| {
        let text_seat = host.seat(&text, slot);
        let tower_seat = host.seat(&tower, slot);
        host.adapter
            .attach_tower(&text_seat, &tower_seat)
            .expect("the pairing");
    };
    // ---- solo runs on seat 0 ------------------------------------------------------------------
    pair(&mut host, 0);
    let mut solo: Vec<(Vec<f32>, Vec<u32>)> = Vec::new();
    for (index, prompt) in prompts.iter().enumerate() {
        let tower_seat = host.seat(&tower, 0);
        host.adapter.drop_cross(&tower_seat).expect("dropped");
        for (w, h, patches) in &images[index] {
            host.encode(&tower, 0, &FeatureWindowInput::image(*w, *h, 768, patches))
                .expect("the window");
        }
        host.fresh_seat(&text, 0, prompt.len() as u64 + 64);
        let first = host
            .prompt(&text, 0, prompt, 64, vocabulary)
            .expect("the solo prompt");
        let mut token = argmax(&first);
        let mut tokens = Vec::new();
        for position in prompt.len()..prompt.len() + STEPS {
            tokens.push(token);
            let row = host
                .step(&text, 0, token, position as u64, vocabulary)
                .expect("a solo step");
            token = argmax(&row);
        }
        println!("{label} solo seat-prompt={index} ids={tokens:?}");
        solo.push((first, tokens));
    }

    // ---- the empty tower seat is refused -----------------------------------------------------
    // the one pairing (slot 0 of both) joins seat s to seat s
    for slot in 0..SEATS {
        host.fresh_seat(&text, slot, 1024);
    }
    let tower_seat = host.seat(&tower, 1);
    host.adapter.drop_cross(&tower_seat).expect("dropped");
    assert_eq!(
        host.prompt(&text, 1, &prompts[1], 64, vocabulary).err(),
        Some(Status::INVALID),
        "pads and an empty tower seat"
    );

    // ---- all three at once --------------------------------------------------------------------
    for slot in 0..SEATS {
        let tower_seat = host.seat(&tower, slot);
        host.adapter.drop_cross(&tower_seat).expect("dropped");
        for (w, h, patches) in &images[slot as usize] {
            host.encode(
                &tower,
                slot,
                &FeatureWindowInput::image(*w, *h, 768, patches),
            )
            .expect("the window");
        }
        host.fresh_seat(&text, slot, prompts[slot as usize].len() as u64 + 64);
    }
    let began = Instant::now();
    let mut firsts: Vec<Option<Vec<f32>>> = vec![None; SEATS as usize];
    let mut done = [0_usize; 3];
    while (0..3).any(|s| done[s] < prompts[s].len()) {
        for s in 0..3_usize {
            if done[s] >= prompts[s].len() {
                continue;
            }
            let end = (done[s] + 64).min(prompts[s].len());
            let decides = end == prompts[s].len();
            let row = host
                .prefill(
                    &text,
                    s as u32,
                    done[s] as u64,
                    &prompts[s][done[s]..end],
                    decides,
                    vocabulary,
                )
                .expect("an interleaved chunk");
            if decides {
                firsts[s] = row;
            }
            done[s] = end;
        }
    }
    let prefill_ms = began.elapsed().as_secs_f64() * 1e3;
    let total: usize = prompts.iter().map(Vec::len).sum();
    println!(
        "{label} prefill tokens={total} ms={prefill_ms:.1} tok/s={:.0}",
        total as f64 / (prefill_ms / 1e3)
    );
    for s in 0..3 {
        assert_eq!(
            firsts[s].as_deref(),
            Some(solo[s].0.as_slice()),
            "seat {s}: the deciding row equals its solo run"
        );
    }
    let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); 3];
    let mut next: Vec<u32> = firsts
        .iter()
        .map(|row| argmax(row.as_deref().expect("a row")))
        .collect();
    let began = Instant::now();
    for step in 0..STEPS {
        let steps: Vec<BatchedStepRepr> = (0..3)
            .map(|s| BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot: s as u32,
                token: next[s],
                position: (prompts[s].len() + step) as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; 3];
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        let mut presence = [0_u8; 3];
        let seat = host.seat(&text, 0);
        host.adapter
            .step_rows(text.executable, &seat, &steps, &mut views, &mut presence)
            .expect("a batched step");
        for s in 0..3 {
            tokens[s].push(next[s]);
            next[s] = argmax(&rows[s]);
        }
    }
    let decode_ms = began.elapsed().as_secs_f64() * 1e3;
    println!(
        "{label} decode steps={STEPS} seats=3 ms={decode_ms:.1} tok/s={:.1}",
        (STEPS * 3) as f64 / (decode_ms / 1e3)
    );
    for s in 0..3 {
        println!("{label} batched seat={s} ids={:?}", tokens[s]);
        assert_eq!(tokens[s], solo[s].1, "seat {s}: tokens equal its solo run");
    }
    let _ = im_end;
    drop(host);
    executor::reset();
}
