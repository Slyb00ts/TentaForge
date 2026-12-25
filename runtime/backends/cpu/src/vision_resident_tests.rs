// =============================================================================
// File: vision_resident_tests.rs
// Description: The CPU vision tower through the plugin's words on the in-process adapter (ADR-0065): a tiny qwen3vl_merger mmproj and (by hand) the real Qwen 3.8 BF16 mmproj loaded through begin_model_load, write_model_chunk and seal_model, image windows encoded into seats (appended, two seats, the same bits alone), the rows against the reference tower and libmtmd's rows, the region, the ledger, drop_cross and the seat words, every refusal by name, and the tower's speed.
// Example: cargo test --release -p tenta-backend-cpu --lib vision_resident -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **Inputs of the ignored tests.** `TENTA_MMPROJ_BF16` (default
//! `<test models>/mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf`), `TF_WHISPER_GGML` (default the
//! readiness copy of whisper.cpp's `ggml-base.bin`) and the evidence's `qwen-vl-reference` patches
//! and libmtmd rows. The rows a seat holds are read inside the backend: no word answers them (an
//! attached text model would read them; the CPU has none yet).

use crate::matrix::CpuWorld;
use crate::vision_tiny_mmproj::{TINY, synthetic_patches, write_tiny_mmproj};
use crate::{executor, host, hosting};
use std::path::{Path, PathBuf};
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

pub(crate) fn path(variable: &str, default: &str) -> PathBuf {
    std::env::var_os(variable).map_or_else(|| PathBuf::from(default), PathBuf::from)
}

pub(crate) fn evidence(file: &str) -> PathBuf {
    PathBuf::from(format!(
        "{}/../../../evidence/TF-P02-104/qwen-vl-reference/{file}",
        env!("CARGO_MANIFEST_DIR")
    ))
}

pub(crate) fn floats(file: &Path) -> Vec<f32> {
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
pub(crate) struct Resident {
    pub model: ModelHandle,
    pub workspace: WorkspaceHandle,
    pub executable: ExecutableHandle,
    pub context: ModelLoadContextRepr,
}

/// The CPU plugin behind the in-process adapter, its device open with a source parent installed.
pub(crate) struct Host {
    pub adapter: InProcessAdapter,
    world: CpuWorld,
    pub device: DeviceHandle,
    installation: SourceOperationContext,
    loads: u64,
}

impl Host {
    pub(crate) fn open() -> Self {
        let world = CpuWorld::fixed();
        let mut adapter = hosting::in_process_adapter(1).expect("an adapter");
        let backend = adapter.create(world.create_info(1)).expect("the backend");
        let device = adapter
            .open_device(backend, world.physical_device, world.security)
            .expect("the device");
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
            world,
            device,
            installation,
            loads: 0,
        }
    }

    fn context(&mut self) -> ModelLoadContextRepr {
        self.loads += 1;
        ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: self.world.security,
            device_incarnation: self.device.generation(),
            source_operation: SourceOperationContext {
                row_id: 1,
                row_incarnation: 1,
                operation_nonce: self.loads,
                ..self.installation
            },
        }
    }

    /// **Loads one artifact through the model-load words over `seats` seats** for a selected
    /// context of `positions` and binds an executable to it, as the host's serving executor does.
    pub(crate) fn load(
        &mut self,
        manifest: &ExecutionManifest,
        snapshot: &ModelSnapshotRepr,
        positions: u64,
        seats: u32,
        chunks: impl FnOnce(
            &mut dyn FnMut(u32, u64, &[u8], tenta_core_types::ContentHash) -> ServingResult<()>,
        ) -> ServingResult<()>,
    ) -> Resident {
        let context = self.context();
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
            pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
            pool_reserved: 0,
            pool_value: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats,
            seats_reserved: 0,
            selected_context: positions,
            prefill_chunk_tokens: 64,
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
        let adapter = &mut self.adapter;
        chunks(&mut |component, offset, bytes, chunk| {
            adapter
                .write_model_chunk(
                    pair.load,
                    &context,
                    component,
                    offset,
                    bytes,
                    ContentHashRepr::of(&chunk).expect("a hash"),
                )
                .expect("a chunk written");
            Ok(())
        })
        .expect("the artifact's chunks");
        let model = self
            .adapter
            .seal_model(pair.load, pair.workspace, &context)
            .expect("sealed");
        let executable = self
            .adapter
            .compile_region(self.device, &ArtifactRepr::NULL)
            .expect("a resident executable");
        let input = self.adapter.alloc(self.device, 4096).expect("an input");
        let output = self.adapter.alloc(self.device, 4096).expect("an output");
        let buffers = [
            ExecutionBufferRepr::new(input, 0, 4096, 0, ExecutionBufferRepr::ACCESS_READ),
            ExecutionBufferRepr::new(output, 0, 4096, 1, ExecutionBufferRepr::ACCESS_WRITE),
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
            security: self.world.security,
            allocations: SliceRepr::empty(),
        };
        self.adapter
            .bind(executable, &info, &buffers)
            .expect("bound");
        let resident = Resident {
            model,
            workspace: pair.workspace,
            executable,
            context,
        };
        let seat = self.seat(&resident, 0);
        self.adapter
            .bind_model(executable, &seat)
            .expect("the executable bound to its model");
        resident
    }

    pub(crate) fn seat(&self, resident: &Resident, slot: u32) -> SeatContextRepr {
        SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: self.world.security,
            device_incarnation: self.device.generation(),
            model: resident.model,
            workspace: resident.workspace,
            slot,
            reserved: 0,
        }
    }

    pub(crate) fn encode(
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

    /// The workspace and the model released, and the executable bound to them unloaded, so the
    /// load's arenas are given back.
    fn release(&mut self, resident: &Resident) {
        self.adapter
            .release_workspace(resident.workspace, &resident.context)
            .expect("the workspace released");
        self.adapter
            .release_model(resident.model, &resident.context)
            .expect("the model released");
        self.adapter
            .unload_region(resident.executable)
            .expect("the executable unloaded");
    }
}

/// The rows a seat of the tower holds, read inside the backend.
fn seat_rows(resident: &Resident, slot: usize) -> Vec<f32> {
    let backend = executor::backend();
    let load = backend.residents().models[&resident.model.0.raw];
    let row = &backend.residents().loads[&load];
    let width = row.vision.as_ref().expect("a tower").shape().output;
    let pool = row
        .vision_store
        .as_ref()
        .expect("the store")
        .shared()
        .read();
    row.vision_seats[slot]
        .as_ref()
        .expect("the seat is home")
        .held_rows(&pool, width)
        .to_vec()
}

/// The windows a seat of the tower holds, read inside the backend.
fn seat_windows(resident: &Resident, slot: usize) -> Vec<(u16, u16)> {
    let backend = executor::backend();
    let load = backend.residents().models[&resident.model.0.raw];
    backend.residents().loads[&load].vision_seats[slot]
        .as_ref()
        .expect("the seat is home")
        .windows()
        .to_vec()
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

/// The largest absolute difference of `got` from `want`, over the largest magnitude of `want`.
fn relative_error(got: &[f32], want: &[f32]) -> f64 {
    let scale = want.iter().fold(0.0_f64, |m, v| m.max(f64::from(v.abs())));
    got.iter()
        .zip(want)
        .fold(0.0_f64, |m, (a, b)| m.max(f64::from((a - b).abs())))
        / scale
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

// ---- a tiny tower, every rule, in every gate run -------------------------------------------------

/// **A tiny tower through the CPU plugin's words answers the reference tower's rows**: the profile's
/// capability row, the load and seal, the region and the ledger, two windows appended into one seat
/// and the first alone into another (the same bits), every row within cosine 0.999999 of the
/// oracle, every refusal by name with nothing moved, `drop_cross` and the seat words emptying a seat,
/// a refilled seat answering the first bits, and the release giving the budget back.
#[test]
fn a_tiny_tower_answers_the_reference_rows_through_the_words() {
    let _lock = host::plugin_lock();
    host::reset();
    let path =
        std::env::temp_dir().join(format!("tenta-cpu-vision-{}-tiny.gguf", std::process::id()));
    write_tiny_mmproj(&path);
    let artifact = tenta_serving::vision_artifact::vision_artifact_from_path(&path);
    let oracle = tenta_vision_tower::VisionTower::load(&path);
    let _ = std::fs::remove_file(&path);
    let (artifact, file) = artifact.expect("the tiny artifact");
    let oracle = oracle.expect("the oracle");
    let (width, patch) = (TINY.6 as usize, TINY.4 as usize);
    let values = 3 * patch * patch;

    let mut host = Host::open();
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        64,
        2,
        |write| artifact.for_each_chunk(&file, write),
    );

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
            region.row_width,
            region.bytes
        ),
        (
            1,
            values as u32,
            64,
            4096,
            width as u32,
            4096 * width as u64 * 4
        ),
        "rows of the projection, f32, windows of up to the load's 64 patches"
    );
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
    assert_eq!(
        ledger.cache,
        2 * region.bytes,
        "the one pool of two maximal regions, whatever the seats"
    );
    assert!(ledger.working > 0, "the one working window");
    assert!(ledger.weights > 0 && ledger.consistent == 1);
    {
        // the workspace's backing is the one pool and the one working window, page by page, as
        // allocated: nothing a seat
        let backend = executor::backend();
        let load = backend.residents().models[&tower.model.0.raw];
        let row = &backend.residents().loads[&load];
        let shape = *row.vision.as_ref().expect("a tower").shape();
        let page = crate::placement::page_bytes();
        let charge = |bytes: u64| bytes.div_ceil(page) * page;
        assert_eq!(shape.pool_bytes(), 2 * shape.region_bytes());
        assert_eq!(
            row.workspace_backed,
            charge(shape.pool_bytes()) + charge(shape.window_bytes(64))
        );
        assert!(row.model_backed <= row.model_reserved);
        assert_eq!(ledger.working, row.workspace_backed - ledger.cache);
        // the seal gave the constants span and its coverage map back (C5): the tower holds its planes in the arena and
        // the vectors, tables and taps it copied, and the windows below read nothing else
        let copied = charge(row.vision.as_ref().expect("a tower").copied_bytes());
        assert!(copied > 0, "the tower copies its vectors out of the span");
        crate::encoder_load::tests::assert_constants_held_once(row, copied, "tiny tower");
        assert_eq!(
            ledger.weights, row.model_backed,
            "the ledger's weights are the model's charge"
        );
    }

    // two windows into seat 0: 4 x 2 patches (2 rows), then 2 x 2 (1 row)
    let first = synthetic_patches(4, 2, patch);
    let second = synthetic_patches(2, 2, patch);
    assert_eq!(
        host.encode(
            &tower,
            0,
            &FeatureWindowInput::image(4, 2, values as u32, &first)
        ),
        Ok(2)
    );
    let alone = seat_rows(&tower, 0);
    assert_eq!(
        host.encode(
            &tower,
            0,
            &FeatureWindowInput::image(2, 2, values as u32, &second)
        ),
        Ok(1)
    );
    let both = seat_rows(&tower, 0);
    assert_eq!(both.len(), 3 * width);
    assert_eq!(seat_windows(&tower, 0), vec![(4, 2), (2, 2)]);
    assert!(
        same_bits(&both[..2 * width], &alone),
        "appending moved rows"
    );
    assert_eq!(
        host.encode(
            &tower,
            1,
            &FeatureWindowInput::image(4, 2, values as u32, &first)
        ),
        Ok(2)
    );
    assert!(
        same_bits(&seat_rows(&tower, 1), &alone),
        "rows depend on the seat"
    );

    // the oracle
    let want_first = oracle.forward(4, 2, &first).expect("the oracle's 4 x 2");
    let want_second = oracle.forward(2, 2, &second).expect("the oracle's 2 x 2");
    let (c1, c2) = (
        worst_cosine(&both[..2 * width], &want_first, width),
        worst_cosine(&both[2 * width..], &want_second, width),
    );
    let (e1, e2) = (
        relative_error(&both[..2 * width], &want_first),
        relative_error(&both[2 * width..], &want_second),
    );
    println!("tiny tower vs oracle: cosine {c1:.9} {c2:.9}, relative error {e1:.2e} {e2:.2e}");
    assert!(c1 >= 0.999_999 && c2 >= 0.999_999, "{c1} {c2}");
    assert!(e1 < 1e-4 && e2 < 1e-4, "{e1} {e2}");
    // a larger window: 8 x 8 (16 rows) against the oracle, on the other seat
    host.adapter
        .drop_cross(&host.seat(&tower, 1))
        .expect("dropped");
    let large = synthetic_patches(8, 8, patch);
    assert_eq!(
        host.encode(
            &tower,
            1,
            &FeatureWindowInput::image(8, 8, values as u32, &large)
        ),
        Ok(16)
    );
    let want = oracle.forward(8, 8, &large).expect("the oracle's 8 x 8");
    let cosine = worst_cosine(&seat_rows(&tower, 1), &want, width);
    assert!(cosine >= 0.999_999, "8 x 8: {cosine}");

    // the refusals, each before any work: INVALID by name, the seat untouched
    let mel = vec![0.0_f32; 80 * 3000];
    let refusals: [(&str, FeatureWindowInput<'_>); 4] = [
        ("a mel window", FeatureWindowInput::mel(80, 3000, &mel)),
        (
            "another patch vector",
            FeatureWindowInput::image(4, 2, 64, &mel[..8 * 64]),
        ),
        (
            "an odd grid side",
            FeatureWindowInput::image(3, 2, values as u32, &mel[..6 * values]),
        ),
        (
            "a window past the load's 64 patches",
            FeatureWindowInput::image(10, 8, values as u32, &mel[..80 * values]),
        ),
    ];
    for (why, window) in &refusals {
        assert_eq!(
            host.encode(&tower, 0, window),
            Err(Status::INVALID),
            "{why}"
        );
    }
    let mut poisoned = first.clone();
    poisoned[5] = f32::NAN;
    assert_eq!(
        host.encode(
            &tower,
            0,
            &FeatureWindowInput::image(4, 2, values as u32, &poisoned)
        ),
        Err(Status::INVALID),
        "a non-finite patch value"
    );
    assert!(
        same_bits(&seat_rows(&tower, 0), &both),
        "the refusals moved nothing"
    );
    assert_eq!(seat_windows(&tower, 0), vec![(4, 2), (2, 2)]);

    // the seat words: a tower seat holds no positions; truncation to zero keeps its rows
    let seat = host.seat(&tower, 0);
    assert!(host.adapter.truncate_seat(&seat, 1).is_err());
    host.adapter
        .truncate_seat(&seat, 0)
        .expect("cut to nothing");
    assert_eq!(seat_rows(&tower, 0).len(), 3 * width);
    // drop_cross empties the seat; a refilled seat answers the first call's bits
    host.adapter.drop_cross(&seat).expect("dropped");
    assert!(seat_rows(&tower, 0).is_empty() && seat_windows(&tower, 0).is_empty());
    assert_eq!(
        host.encode(
            &tower,
            0,
            &FeatureWindowInput::image(4, 2, values as u32, &first)
        ),
        Ok(2)
    );
    assert!(same_bits(&seat_rows(&tower, 0), &alone), "a refilled seat");
    // a release of the seat drops its rows too
    host.adapter.release_seat(&seat).expect("released");
    assert!(seat_rows(&tower, 0).is_empty());

    // the group 20 encode word is not the tower's
    let tokens = [1_u32, 2, 3];
    let input = tenta_device::plugin::repr::EncodeInput {
        tokens: &tokens,
        output: tenta_device::plugin::repr::EncodeOutput::Hidden,
    };
    let mut out = vec![0.0_f32; width];
    assert!(
        host.adapter
            .encode(tower.executable, &seat, &[input], &mut [out.as_mut_slice()])
            .is_err(),
        "a tower encodes image windows, not tokens"
    );
    // the tower still answers after every refusal: seat 1 holds 16 rows and takes 2 more
    assert_eq!(
        host.encode(
            &tower,
            1,
            &FeatureWindowInput::image(4, 2, values as u32, &first)
        ),
        Ok(2)
    );
    assert_eq!(seat_windows(&tower, 1), vec![(8, 8), (4, 2)]);

    // the release gives back exactly what the load charged, but the acknowledgement's own page
    let (charged, before) = {
        let backend = executor::backend();
        let load = backend.residents().models[&tower.model.0.raw];
        let row = &backend.residents().loads[&load];
        (
            (
                row.model_reserved + row.workspace_reserved,
                row.model_backed + row.workspace_backed,
            ),
            backend.resident_memory_observation(),
        )
    };
    host.release(&tower);
    let after = executor::backend().resident_memory_observation();
    let page = crate::placement::page_bytes();
    assert_eq!(
        before.0 - after.0,
        charged.0 - page,
        "the reservation came back"
    );
    assert_eq!(before.1 - after.1, charged.1, "the backing came back");
    drop(host);
    host::reset();
}

/// The loaded tower behind `resident`, read inside the backend.
/// **The working-set word beside the tower's manifest answers what its begin reserves, to the byte** (ABI 57 and 58): the
/// tiny tower loaded through the words over two seats and windows of up to 64 patches; the word, asked through the
/// adapter beside the encoded manifest and the metadata it names (decoded for pricing in the plugin), answers the load's
/// workspace reservation (the one pool and the one working window, whatever the seats), all of it `pass_scratch`, and its
/// `device_weight_bytes` the model charge the sealed load holds; the same at one seat and at 32. The shape alone answers
/// no tower (its encoders' sizing refuses or prices a text encoder).
///
/// **Mutation caught:** the pool or the window left out of the word's figure, a seat priced, the shape's sizing kept
/// beside a manifest, or the constants span left in the weights.
#[test]
fn the_working_set_word_beside_the_manifest_is_what_the_towers_begin_reserves() {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let _lock = host::plugin_lock();
    host::reset();
    let path = std::env::temp_dir().join(format!(
        "tenta-cpu-vision-{}-tiny-word.gguf",
        std::process::id()
    ));
    write_tiny_mmproj(&path);
    let artifact = tenta_serving::vision_artifact::vision_artifact_from_path(&path);
    let _ = std::fs::remove_file(&path);
    let (artifact, file) = artifact.expect("the tiny artifact");
    let snapshot = artifact.load_snapshot().expect("the snapshot");
    let mut host = Host::open();
    let tower = host.load(&artifact.manifest, &snapshot, 64, 2, |write| {
        artifact.for_each_chunk(&file, write)
    });
    let encoded = artifact.manifest.encode().expect("encoded");
    let address = ContentHashRepr::of(&artifact.manifest.content_address().expect("an address"))
        .expect("a hash");
    let section = artifact
        .manifest
        .sections
        .iter()
        .find(|section| section.kind == 1)
        .expect("the resident-metadata section");
    let named = ContentHashRepr::of(&section.hash).expect("a hash");
    let plan = [Role::request(
        role::WEIGHT_STORAGE,
        Role::PREFERRED,
        Role::NATIVE,
        [0; 4],
    )];
    let (reserved, weights) = {
        let backend = executor::backend();
        let load = backend.residents().models[&tower.model.0.raw];
        let row = &backend.residents().loads[&load];
        (
            row.workspace_reserved,
            row.model_reserved - row.prepared_charge,
        )
    };
    for seats in [1, 2, 32] {
        let priced = host
            .adapter
            .plan_working_set(
                host.device,
                &snapshot.shape,
                Some((&encoded, address)),
                Some((&artifact.metadata_bytes, named)),
                seats,
                64,
                &plan,
            )
            .expect("the word's answer");
        assert_eq!(
            (priced.bytes, priced.budgeted, priced.pass_scratch_bytes),
            (reserved, reserved, reserved),
            "{seats} seats: the one pool and the one working window the begin reserved"
        );
        assert_eq!(
            priced.device_weight_bytes, weights,
            "{seats} seats: the model charge the sealed load holds"
        );
    }
    let shape_alone =
        host.adapter
            .plan_working_set(host.device, &snapshot.shape, None, None, 2, 64, &plan);
    assert!(
        shape_alone.is_err() || shape_alone.is_ok_and(|answer| answer.bytes != reserved),
        "the shape alone does not say the tower's figure"
    );
    host.release(&tower);
    host::reset();
}

fn tower_model(resident: &Resident) -> std::sync::Arc<crate::vision_engine::VisionModel> {
    let backend = executor::backend();
    let load = backend.residents().models[&resident.model.0.raw];
    std::sync::Arc::clone(
        backend.residents().loads[&load]
            .vision
            .as_ref()
            .expect("a tower"),
    )
}

/// `window`'s rows from a fresh seat of `model` for windows of up to `patches` patches, leasing at
/// most `participants` participants at `isa`'s level.
fn rows_with(
    model: &crate::vision_engine::VisionModel,
    patches: usize,
    window: &FeatureWindowInput<'_>,
    participants: usize,
    isa: tenta_cpu_simd::Isa,
) -> Vec<f32> {
    let mut store = model.store(patches).expect("a store");
    let mut seat = crate::vision_engine::CpuVisionSeat::default();
    let rows = model
        .encode_with(&mut store, &mut seat, window, participants, isa)
        .expect("the window");
    let pool = store.shared().read();
    seat.held_rows(&pool, model.shape().output)[..rows * model.shape().output].to_vec()
}

/// **A window's rows are the same bits on one thread and on sixteen, and the two fused levels
/// agree bit for bit**: the tiny tower over a 32 x 32 window (1,024 patches, so every product and
/// the attention are cut into many tasks) at 1, 2, 3 and 16 participants answers one set of bits;
/// the AVX-512 and the AVX2-with-FMA3 bodies take the same lane-wise steps and answer the same
/// bits; every level the machine has (the scalar fallback included) stays within cosine 0.999999 of
/// the reference tower.
///
/// **Mutation caught:** a cut or a reduction that depends on the participant count, an attention
/// block that reads another block's queries, a vector level whose tile changes a lane's order.
#[test]
fn the_rows_do_not_depend_on_the_threads_and_the_fused_levels_agree() {
    let _lock = host::plugin_lock();
    host::reset();
    let path = std::env::temp_dir().join(format!(
        "tenta-cpu-vision-{}-threads.gguf",
        std::process::id()
    ));
    write_tiny_mmproj(&path);
    let artifact = tenta_serving::vision_artifact::vision_artifact_from_path(&path);
    let oracle = tenta_vision_tower::VisionTower::load(&path);
    let _ = std::fs::remove_file(&path);
    let (artifact, file) = artifact.expect("the tiny artifact");
    let oracle = oracle.expect("the oracle");
    let (width, patch) = (TINY.6 as usize, TINY.4 as usize);
    let values = 3 * patch * patch;
    let mut host = Host::open();
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        1024,
        1,
        |write| artifact.for_each_chunk(&file, write),
    );
    let model = tower_model(&tower);
    let patches = synthetic_patches(32, 32, patch);
    let window = FeatureWindowInput::image(32, 32, values as u32, &patches);
    let isa = tenta_cpu_simd::Isa::detect();

    let one = rows_with(&model, 1024, &window, 1, isa);
    assert_eq!(one.len(), 256 * width);
    for participants in [2, 3, 16] {
        assert!(
            same_bits(&rows_with(&model, 1024, &window, participants, isa), &one),
            "{participants} participants moved a bit"
        );
    }
    // a side longer than 128 patches, each way, against the oracle
    for (across, down) in [(146_u16, 6_u16), (6, 146)] {
        let (w, h) = (usize::from(across), usize::from(down));
        let patches = synthetic_patches(w, h, patch);
        let window = FeatureWindowInput::image(across, down, values as u32, &patches);
        let rows = rows_with(&model, 1024, &window, 16, isa);
        let want = oracle.forward(w, h, &patches).expect("the oracle's rows");
        assert_eq!(rows.len(), want.len());
        let cosine = worst_cosine(&rows, &want, width);
        assert!(cosine >= 0.999_999, "{w} x {h}: {cosine}");
    }
    // the words' own road (the backend's participants) answers the same bits
    assert_eq!(host.encode(&tower, 0, &window), Ok(256));
    assert!(same_bits(&seat_rows(&tower, 0), &one), "the words' rows");

    let want = oracle
        .forward(32, 32, &patches)
        .expect("the oracle's 32 x 32");
    let mut fused = Vec::new();
    for level in isa.available_levels() {
        let at = isa.restricted_to(level).expect("an available level");
        let rows = rows_with(&model, 1024, &window, 16, at);
        let cosine = worst_cosine(&rows, &want, width);
        println!("vision-cpu level={} worst-cosine={cosine:.8}", level.name());
        assert!(cosine >= 0.999_999, "{}: {cosine}", level.name());
        let is_fused = match level {
            tenta_cpu_simd::SimdLevel::Avx512 => true,
            tenta_cpu_simd::SimdLevel::Avx2 => at.avx2_fma().is_some(),
            _ => false,
        };
        if is_fused {
            fused.push((level, rows));
        }
    }
    // NEON's bodies round as the scalar fallback does: the tower's rows are the scalar level's bits
    #[cfg(target_arch = "aarch64")]
    {
        let neon = isa.restricted_to(tenta_cpu_simd::SimdLevel::Neon);
        let scalar = isa.restricted_to(tenta_cpu_simd::SimdLevel::Scalar);
        if let (Some(neon), Some(scalar)) = (neon, scalar) {
            assert!(
                same_bits(
                    &rows_with(&model, 1024, &window, 16, neon),
                    &rows_with(&model, 1024, &window, 16, scalar)
                ),
                "NEON and the scalar fallback differ"
            );
        }
    }
    for pair in fused.windows(2) {
        assert!(
            same_bits(&pair[0].1, &pair[1].1),
            "{} and {} differ",
            pair[0].0.name(),
            pair[1].0.name()
        );
    }
    drop(model);
    host.release(&tower);
    drop(host);
    host::reset();
}

/// **A window stopped at its blocks' ends leaves the bits of a whole one** (ABI 91), over the word: every call but the last
/// answers the ordinary `BUSY` with the whole sentence and leaves the seat without a row; a window of another seat between
/// two segments, and a seat given back, make the first begin again; and the rows are bit for bit those of one call.
///
/// **Mutation caught:** a segment that begins a block too late or runs one twice, a residual stream taken from the other
/// seat's window, a stop that leaves its rows in the pool, a seat given back whose window goes on.
#[test]
fn a_window_stopped_at_its_blocks_ends_leaves_the_bits_of_a_whole_one() {
    let _lock = host::plugin_lock();
    host::reset();
    let path = std::env::temp_dir().join(format!(
        "tenta-cpu-vision-{}-stops.gguf",
        std::process::id()
    ));
    write_tiny_mmproj(&path);
    let artifact = tenta_serving::vision_artifact::vision_artifact_from_path(&path);
    let _ = std::fs::remove_file(&path);
    let (artifact, file) = artifact.expect("the tiny artifact");
    let mut host = Host::open();
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        1024,
        2,
        |write| artifact.for_each_chunk(&file, write),
    );
    let blocks = tower_model(&tower).shape().blocks;
    assert!(blocks >= 2, "a tower that can stop");
    let patch = TINY.4 as usize;
    let values = (3 * patch * patch) as u32;
    let (own, other) = (
        synthetic_patches(32, 32, patch),
        synthetic_patches(16, 8, patch),
    );
    let window = FeatureWindowInput::image(32, 32, values, &own);
    let beside = FeatureWindowInput::image(16, 8, values, &other);
    assert_eq!(host.encode(&tower, 0, &window), Ok(256));
    let whole = seat_rows(&tower, 0);
    assert_eq!(host.encode(&tower, 1, &beside), Ok(32));
    let whole_beside = seat_rows(&tower, 1);
    for slot in [0, 1] {
        host.adapter
            .drop_cross(&host.seat(&tower, slot))
            .expect("the rows given back");
    }

    // the first segment of a tower that timed a block of its own: the budget of nothing it can hold is one block
    let least = window.within(1);
    let seat = host.seat(&tower, 0);
    let stopped = crate::vision_resident::encode_features(tower.executable, &seat, &least)
        .expect_err("a segment");
    assert_eq!(
        (stopped.status(), stopped.reason.as_str()),
        (Status::BUSY, tenta_device::plugin::repr::TOWER_PASS_CUT)
    );
    assert!(
        seat_rows(&tower, 0).is_empty(),
        "a pass that stopped left rows"
    );
    // another seat's window takes the working window, whole; then the first is given back and begun again
    assert_eq!(host.encode(&tower, 1, &beside), Ok(32));
    assert!(same_bits(&seat_rows(&tower, 1), &whole_beside));
    let segments = |host: &mut Host| {
        let mut calls = 1;
        while let Err(status) = host.encode(&tower, 0, &least) {
            assert_eq!(status, Status::BUSY);
            assert!(seat_rows(&tower, 0).is_empty());
            calls += 1;
            assert!(calls <= blocks + 1, "the pass does not go on");
        }
        calls
    };
    let calls = segments(&mut host);
    assert!(same_bits(&seat_rows(&tower, 0), &whole), "{calls} segments");
    host.adapter.drop_cross(&seat).expect("the rows given back");
    let stopped = crate::vision_resident::encode_features(tower.executable, &seat, &least);
    let given_back = stopped.is_err();
    host.adapter.drop_cross(&seat).expect("the window given up");
    let again = segments(&mut host);
    assert!(same_bits(&seat_rows(&tower, 0), &whole), "{again} segments");
    println!(
        "tiny tower of {blocks} blocks: {calls} segments, then {again} (given back: {given_back})"
    );
    // a budget no segment passes is one call
    host.adapter.drop_cross(&seat).expect("the rows given back");
    assert_eq!(host.encode(&tower, 0, &window.within(u16::MAX)), Ok(256));
    assert!(same_bits(&seat_rows(&tower, 0), &whole));
    host.release(&tower);
    drop(host);
    host::reset();
}

/// The range of the pool a seat of the tower holds, read inside the backend.
fn seat_range(resident: &Resident, slot: usize) -> Option<crate::vision_engine::RowRange> {
    let backend = executor::backend();
    let load = backend.residents().models[&resident.model.0.raw];
    backend.residents().loads[&load].vision_seats[slot]
        .as_ref()
        .expect("the seat is home")
        .range()
}

/// **The host's flow through the words, on one pool for every seat**: the workspace is the same
/// bytes for one seat and for four; `drop_cross` then `reserve_seat(rows)` carves the request's
/// range, its windows land in it in order (the range unmoved) with the bits an unreserved seat
/// answers; a request the pool cannot hold now is answered `granted == 0` with the rows wanted and
/// the longest free run (one larger than the pool with the pool's rows), and is granted once the
/// other seat gives its range back with `drop_cross` and `reserve_seat(0)`; a window with no range
/// anywhere is `BUSY` (`tower-region-exhausted`) with the seat unchanged; and two windows on two
/// seats at once, from two threads, take the one working window in turn and answer their own bits.
///
/// **Mutation caught:** a per-seat charge, a reserved window carving a new range, a shortfall that
/// changes the seat, a BUSY that fences or moves rows, two windows sharing the working window at
/// once.
#[test]
fn one_pool_serves_every_seat_in_the_hosts_order() {
    let _lock = host::plugin_lock();
    host::reset();
    let path =
        std::env::temp_dir().join(format!("tenta-cpu-vision-{}-pool.gguf", std::process::id()));
    write_tiny_mmproj(&path);
    let artifact = tenta_serving::vision_artifact::vision_artifact_from_path(&path);
    let _ = std::fs::remove_file(&path);
    let (artifact, file) = artifact.expect("the tiny artifact");
    let patch = TINY.4 as usize;
    let values = 3 * patch * patch;
    let snapshot = artifact.load_snapshot().expect("the snapshot");

    let mut host = Host::open();
    let backed = |resident: &Resident| {
        let backend = executor::backend();
        let load = backend.residents().models[&resident.model.0.raw];
        backend.residents().loads[&load].workspace_backed
    };
    let one = host.load(&artifact.manifest, &snapshot, 1024, 1, |write| {
        artifact.for_each_chunk(&file, write)
    });
    let one_seat = backed(&one);
    host.release(&one);
    let tower = host.load(&artifact.manifest, &snapshot, 1024, 4, |write| {
        artifact.for_each_chunk(&file, write)
    });
    assert_eq!(backed(&tower), one_seat, "a seat costs nothing");
    let (max_rows, pool_rows) = {
        let model = tower_model(&tower);
        (model.shape().max_rows, model.shape().pool_rows())
    };
    assert_eq!(pool_rows, 2 * max_rows);

    // the unreserved bits: a 32 x 32 window then an 8 x 8 one on seat 3
    let (big, small) = (
        synthetic_patches(32, 32, patch),
        synthetic_patches(8, 8, patch),
    );
    let big_window = FeatureWindowInput::image(32, 32, values as u32, &big);
    let small_window = FeatureWindowInput::image(8, 8, values as u32, &small);
    assert_eq!(host.encode(&tower, 3, &big_window), Ok(256));
    assert_eq!(host.encode(&tower, 3, &small_window), Ok(16));
    let alone = seat_rows(&tower, 3);
    host.adapter
        .drop_cross(&host.seat(&tower, 3))
        .expect("dropped");
    host.adapter
        .reserve_seat(&host.seat(&tower, 3), 0)
        .expect("given back");
    assert_eq!(seat_range(&tower, 3), None);

    // the host's order on seat 0: drop_cross, reserve_seat(rows), the windows in order
    let seat = host.seat(&tower, 0);
    host.adapter.drop_cross(&seat).expect("dropped");
    let granted = host.adapter.reserve_seat(&seat, 272).expect("reserved");
    assert_eq!(granted.granted, 1);
    let reserved = seat_range(&tower, 0).expect("the promise");
    assert_eq!(reserved.len, 272);
    assert_eq!(host.encode(&tower, 0, &big_window), Ok(256));
    assert_eq!(host.encode(&tower, 0, &small_window), Ok(16));
    assert_eq!(seat_range(&tower, 0), Some(reserved), "written in place");
    assert!(
        same_bits(&seat_rows(&tower, 0), &alone),
        "the reserved bits"
    );

    // a request the pool cannot hold now, and one it never can
    let other = host.seat(&tower, 1);
    let rest = pool_rows - 272;
    let short = host
        .adapter
        .reserve_seat(&other, rest as u64 + 1)
        .expect("answered");
    assert_eq!(
        (short.granted, short.blocks_wanted, short.blocks_available),
        (0, rest as u64 + 1, rest as u64)
    );
    assert_eq!(seat_range(&tower, 1), None);
    let never = host
        .adapter
        .reserve_seat(&other, pool_rows as u64 + 1)
        .expect("answered");
    assert_eq!(
        (never.granted, never.blocks_wanted, never.blocks_available),
        (0, pool_rows as u64 + 1, pool_rows as u64)
    );
    // seat 1 takes the rest; seat 2 has no room for a window: BUSY by name, nothing moved
    assert_eq!(
        host.adapter
            .reserve_seat(&other, rest as u64)
            .expect("reserved")
            .granted,
        1
    );
    let busy = host
        .adapter
        .encode_features(tower.executable, &host.seat(&tower, 2), &small_window)
        .expect_err("no room");
    assert_eq!(busy.status(), Status::BUSY);
    // the reason, below the ABI (which carries the status alone)
    let named = crate::vision_resident::encode_features(
        tower.executable,
        &host.seat(&tower, 2),
        &small_window,
    )
    .expect_err("no room");
    assert_eq!(named.status(), Status::BUSY);
    assert!(
        named.reason.starts_with("tower-region-exhausted"),
        "{}",
        named.reason
    );
    assert_eq!(
        (seat_range(&tower, 2), seat_rows(&tower, 2).len()),
        (None, 0)
    );
    // seat 0's rows read back, its range given back: the waiting request is granted
    host.adapter.drop_cross(&seat).expect("dropped");
    host.adapter.reserve_seat(&seat, 0).expect("given back");
    assert_eq!(
        host.adapter
            .reserve_seat(&host.seat(&tower, 2), 272)
            .expect("reserved")
            .granted,
        1
    );
    host.adapter.drop_cross(&other).expect("dropped");
    host.adapter.reserve_seat(&other, 0).expect("given back");
    host.adapter
        .drop_cross(&host.seat(&tower, 2))
        .expect("dropped");
    host.adapter
        .reserve_seat(&host.seat(&tower, 2), 0)
        .expect("given back");

    // two windows at once from two threads, on two seats, many times: each answers its own bits
    let executable = tower.executable;
    let seats = [host.seat(&tower, 0), host.seat(&tower, 1)];
    let model = tower.model;
    std::thread::scope(|scope| {
        for (index, seat) in seats.iter().enumerate() {
            let (big_window, small_window, alone) = (&big_window, &small_window, &alone);
            scope.spawn(move || {
                for _ in 0..4 {
                    crate::vision_resident::drop_cross(&mut executor::backend(), seat)
                        .expect("dropped");
                    let windows = if index == 0 {
                        [big_window, small_window]
                    } else {
                        [small_window, big_window]
                    };
                    for window in windows {
                        crate::vision_resident::encode_features(executable, seat, window)
                            .expect("encoded");
                    }
                    let rows = {
                        let backend = executor::backend();
                        let load = backend.residents().models[&model.0.raw];
                        let row = &backend.residents().loads[&load];
                        let pool = row
                            .vision_store
                            .as_ref()
                            .expect("the store")
                            .shared()
                            .read();
                        row.vision_seats[seat.slot as usize]
                            .as_ref()
                            .expect("home")
                            .held_rows(&pool, TINY.6 as usize)
                            .to_vec()
                    };
                    let width = TINY.6 as usize;
                    let (big_rows, small_rows) = alone.split_at(256 * width);
                    let want: Vec<f32> = if index == 0 {
                        alone.clone()
                    } else {
                        small_rows.iter().chain(big_rows).copied().collect()
                    };
                    assert!(same_bits(&rows, &want), "seat {index}'s bits");
                }
            });
        }
    });
    host.release(&tower);
    drop(host);
    host::reset();
}

// ---- the real Qwen 3.8 mmproj, by hand ----------------------------------------------------------

/// The Qwen 3.8 BF16 mmproj's path.
fn qwen38_mmproj() -> PathBuf {
    path(
        "TENTA_MMPROJ_BF16",
        tenta_test_models::path("mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf"),
    )
}

/// **The Qwen 3.8 vision tower through the CPU plugin's words**: the BF16 mmproj loaded and sealed
/// under its own profile over two seats working on windows of up to 4,096 patches; the region and
/// the ledger; the 128 x 96 reference image's 12 rows within cosine 0.9999 of libmtmd's and of the
/// reference tower's; the 150 x 110 image's 15 rows against libmtmd's tip rows; a second window
/// appended (9 rows) and the first alone on the other seat answering the same bits; every refusal by
/// name (a mel window, another patch vector, an odd grid, a window past the load's
/// working set, a non-finite value); `drop_cross` and a refill answering the first bits; a Whisper
/// model beside it refusing an image window; and the tower's time per image.
#[test]
#[ignore = "reads the 931 MB Qwen 3.8 BF16 mmproj and the Whisper base file (seconds in release)"]
fn the_qwen38_tower_answers_libmtmds_rows_through_group_32() {
    let _lock = host::plugin_lock();
    host::reset();
    let began = Instant::now();
    let mmproj = qwen38_mmproj();
    let (artifact, file) = tenta_serving::vision_artifact::vision_artifact_from_path(&mmproj)
        .expect("the mmproj artifact");
    let vision = artifact.vision().expect("the block").clone();
    let width = vision.projection as usize;
    println!(
        "vision-cpu artifact ms={:.0}",
        began.elapsed().as_secs_f64() * 1e3
    );
    let mut host = Host::open();
    let began = Instant::now();
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        4096,
        2,
        |write| artifact.for_each_chunk(&file, write),
    );
    println!(
        "vision-cpu load+seal ms={:.0}",
        began.elapsed().as_secs_f64() * 1e3
    );
    drop(file);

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
        (1, 768, 4096, 4096, 5120)
    );
    // f32 rows, the CPU text engines' activation type (ADR-0065 Amendment A): 80 MiB a seat
    assert_eq!(region.bytes, 4096 * 5120 * 4);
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
        "vision-cpu ledger weights={} cache={} working={} on_card_total={} consistent={}",
        ledger.weights, ledger.cache, ledger.working, ledger.on_card_total, ledger.consistent
    );
    assert_eq!(ledger.cache, 2 * region.bytes, "two seats' regions");
    assert!(
        ledger.weights > 900 << 20,
        "the BF16 planes and the copied constants"
    );
    assert_eq!(ledger.consistent, 1);

    // the reference window: 8 x 6 patches of the 128 x 96 image, 12 rows
    let patches = floats(&evidence("patches-128x96.f32"));
    let image = FeatureWindowInput::image(8, 6, 768, &patches);
    let began = Instant::now();
    assert_eq!(host.encode(&tower, 0, &image), Ok(12));
    println!(
        "vision-cpu encode grid=8x6 rows=12 ms={:.1}",
        began.elapsed().as_secs_f64() * 1e3
    );
    let first = seat_rows(&tower, 0);
    assert_eq!(first.len(), 12 * width);
    // one thread and sixteen answer the same bits
    {
        let model = tower_model(&tower);
        let isa = tenta_cpu_simd::Isa::configured();
        let began = Instant::now();
        let single = rows_with(&model, 4096, &image, 1, isa);
        println!(
            "vision-cpu encode grid=8x6 participants=1 ms={:.1}",
            began.elapsed().as_secs_f64() * 1e3
        );
        assert!(same_bits(&single, &first), "one thread moved a bit");
        assert!(
            same_bits(&rows_with(&model, 4096, &image, 16, isa), &first),
            "sixteen threads moved a bit"
        );
    }
    let libmtmd = floats(&evidence("emb-128x96.f32"));
    let cosine_mtmd = worst_cosine(&first, &libmtmd, width);
    // a second window appends: 6 x 6 patches, 9 more rows after the first window's
    let six = synthetic_patches(6, 6, 16);
    assert_eq!(
        host.encode(&tower, 0, &FeatureWindowInput::image(6, 6, 768, &six)),
        Ok(9)
    );
    let both = seat_rows(&tower, 0);
    assert_eq!(both.len(), 21 * width);
    assert_eq!(seat_windows(&tower, 0), vec![(8, 6), (6, 6)]);
    assert!(
        same_bits(&both[..12 * width], &first),
        "appending moved rows"
    );
    // the same window alone on the other seat answers the same bits
    assert_eq!(host.encode(&tower, 1, &image), Ok(12));
    assert!(
        same_bits(&seat_rows(&tower, 1), &first),
        "rows depend on the seat"
    );
    // the 150 x 110 image (10 x 6 patches after the tip's resize) against libmtmd's tip rows
    host.adapter
        .drop_cross(&host.seat(&tower, 1))
        .expect("dropped");
    let wide_patches = floats(&evidence("patches-150x110.f32"));
    assert_eq!(
        host.encode(
            &tower,
            1,
            &FeatureWindowInput::image(10, 6, 768, &wide_patches)
        ),
        Ok(15)
    );
    let cosine_tip = worst_cosine(
        &seat_rows(&tower, 1),
        &floats(&evidence("emb-150x110-tip.f32")),
        width,
    );

    // the rows against the reference tower
    let began = Instant::now();
    let oracle = tenta_vision_tower::VisionTower::load(&mmproj).expect("the oracle");
    let want_first = oracle.forward(8, 6, &patches).expect("the oracle's 8 x 6");
    let want_six = oracle.forward(6, 6, &six).expect("the oracle's 6 x 6");
    println!(
        "vision-cpu oracle ms={:.0}",
        began.elapsed().as_secs_f64() * 1e3
    );
    let cosine_first = worst_cosine(&both[..12 * width], &want_first, width);
    let cosine_six = worst_cosine(&both[12 * width..], &want_six, width);
    let oracle_mtmd = worst_cosine(&want_first, &libmtmd, width);
    println!(
        "vision-cpu worst-cosine 8x6: cpu-vs-libmtmd={cosine_mtmd:.6} cpu-vs-oracle={cosine_first:.7} \
         oracle-vs-libmtmd={oracle_mtmd:.6}; 6x6 cpu-vs-oracle={cosine_six:.7}; 10x6 \
         cpu-vs-libmtmd-tip={cosine_tip:.6}; relative error 8x6 vs oracle {:.2e}",
        relative_error(&both[..12 * width], &want_first)
    );
    assert!(cosine_mtmd >= 0.9999, "8x6 vs libmtmd: {cosine_mtmd}");
    assert!(cosine_tip >= 0.9999, "10x6 vs libmtmd tip: {cosine_tip}");
    assert!(cosine_first >= 0.9999, "8x6 vs oracle: {cosine_first}");
    assert!(cosine_six >= 0.9999, "6x6 vs oracle: {cosine_six}");
    drop(oracle);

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
    let largest = vec![0.0_f32; 128 * 128 * 768];
    assert_eq!(
        host.encode(
            &tower,
            0,
            &FeatureWindowInput::image(128, 128, 768, &largest)
        ),
        Err(Status::INVALID),
        "16,384 patches past this load's 4,096"
    );
    drop(largest);
    let mut poisoned = patches.clone();
    poisoned[100] = f32::INFINITY;
    assert_eq!(
        host.encode(&tower, 0, &FeatureWindowInput::image(8, 6, 768, &poisoned)),
        Err(Status::INVALID),
        "a non-finite value"
    );
    assert!(
        same_bits(&seat_rows(&tower, 0), &both),
        "the refusals moved nothing"
    );
    // after drop_cross a seat takes a window again and answers the first call's bits
    host.adapter
        .drop_cross(&host.seat(&tower, 0))
        .expect("dropped");
    assert!(
        seat_rows(&tower, 0).is_empty(),
        "drop_cross empties the seat"
    );
    assert_eq!(host.encode(&tower, 0, &image), Ok(12));
    assert!(same_bits(&seat_rows(&tower, 0), &first), "a refilled seat");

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
        1,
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
    assert_eq!(
        host.encode(&tower, 1, &FeatureWindowInput::image(6, 6, 768, &six)),
        Ok(9)
    );
    drop(host);
    host::reset();
}

/// **The tower's speed on this CPU** (diagnostic, by hand, in release): the 8 x 6 reference image
/// (12 rows) and a 32 x 32 synthetic one (256 rows), each three times after a warm-up, one seat;
/// then the 32 x 32 image on two seats at once. Rows per second count image rows as prompt tokens
/// (ADR-0065's speed note).
#[test]
#[ignore = "a timing over the 931 MB Qwen 3.8 BF16 mmproj, run by hand in release"]
fn price_the_qwen38_tower() {
    let _lock = host::plugin_lock();
    host::reset();
    let (artifact, file) =
        tenta_serving::vision_artifact::vision_artifact_from_path(&qwen38_mmproj())
            .expect("the mmproj artifact");
    let mut host = Host::open();
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        1024,
        2,
        |write| artifact.for_each_chunk(&file, write),
    );
    drop(file);
    let reference = floats(&evidence("patches-128x96.f32"));
    let large = synthetic_patches(32, 32, 16);
    for (label, w, h, patches) in [("8x6", 8_u16, 6_u16, &reference), ("32x32", 32, 32, &large)] {
        let rows = u64::from(w) * u64::from(h) / 4;
        let mut times = Vec::new();
        for round in 0..4 {
            host.adapter
                .drop_cross(&host.seat(&tower, 0))
                .expect("dropped");
            let began = Instant::now();
            assert_eq!(
                host.encode(&tower, 0, &FeatureWindowInput::image(w, h, 768, patches)),
                Ok(rows)
            );
            let ms = began.elapsed().as_secs_f64() * 1e3;
            if round > 0 {
                times.push(ms);
            }
        }
        let best = times.iter().copied().fold(f64::INFINITY, f64::min);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!(
            "vision-cpu speed grid={label} rows={rows} ms-best={best:.1} ms-mean={mean:.1} \
             rows/s={:.1} images/s={:.2}",
            rows as f64 / (best / 1e3),
            1e3 / best
        );
    }
    // two seats at once: each word claims its seat and runs without the backend's lock
    for slot in 0..2 {
        host.adapter
            .drop_cross(&host.seat(&tower, slot))
            .expect("dropped");
    }
    let seats: Vec<SeatContextRepr> = (0..2).map(|slot| host.seat(&tower, slot)).collect();
    let executable = tower.executable;
    let began = Instant::now();
    std::thread::scope(|scope| {
        let handles: Vec<_> = seats
            .iter()
            .map(|seat| {
                let large = &large;
                scope.spawn(move || {
                    let mut status = Status::INVALID;
                    let table = crate::plugin::speech_window_table();
                    let window = FeatureWindowInput::image(32, 32, 768, large).repr();
                    let mut out = 0_u64;
                    if let Some(encode) = table.encode_features {
                        status = encode(executable, seat, &window, &mut out);
                    }
                    (status, out)
                })
            })
            .collect();
        for handle in handles {
            assert_eq!(handle.join().expect("a client"), (Status::OK, 256));
        }
    });
    let ms = began.elapsed().as_secs_f64() * 1e3;
    println!(
        "vision-cpu speed grid=32x32 clients=2 rows=512 ms={ms:.1} rows/s={:.1}",
        512.0 / (ms / 1e3)
    );
    drop(host);
    host::reset();
}

/// The page-charged figures of the tower's load record: its constants span and coverage map (held, allocated), and its
/// model's reserved, backed and arena charges.
fn tower_record(resident: &Resident) -> (usize, usize, usize, u64, u64, u64) {
    let backend = executor::backend();
    let load = backend.residents().models[&resident.model.0.raw];
    let row = &backend.residents().loads[&load];
    (
        row.constants.len(),
        row.constants.capacity(),
        row.constant_written_capacity(),
        row.model_reserved,
        row.model_backed,
        row.arena_charge,
    )
}

/// **The Qwen 3.8 tower's rows and charge, for the constants held once** (`evidence/TF-P02-104/cpu-working-set-parts-20261116.md`,
/// "The encoders, the tower and the voice hold their constants once"): the BF16 mmproj loaded and sealed over two seats of up
/// to 4,096 patches; the load record's constants and charges and the placement ledger printed; the 128 x 96 reference
/// window's 12 rows on seat 0 as the SHA-256 of their `f32` little-endian bytes (the same before and after the change).
#[test]
#[ignore = "reads the 931 MB Qwen 3.8 BF16 mmproj (TENTA_MMPROJ_BF16), run by hand in release"]
fn the_qwen38_tower_holds_its_constants_once() {
    use sha2::Digest;
    let _lock = host::plugin_lock();
    host::reset();
    let (artifact, file) =
        tenta_serving::vision_artifact::vision_artifact_from_path(&qwen38_mmproj())
            .expect("the mmproj artifact");
    let mut host = Host::open();
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        4096,
        2,
        |write| artifact.for_each_chunk(&file, write),
    );
    drop(file);
    let (span, capacity, coverage, reserved, backed, arena) = tower_record(&tower);
    let copied = tower_model(&tower).copied_bytes();
    let ledger = host
        .adapter
        .get_placement_ledger(&host.seat(&tower, 0))
        .expect("the ledger");
    println!(
        "vision-cpu constants span={span} capacity={capacity} coverage={coverage} model_reserved={reserved} \
         model_backed={backed} arena_charge={arena} copied={copied} ledger_weights={} ledger_on_card_total={}",
        ledger.weights, ledger.on_card_total
    );
    let patches = floats(&evidence("patches-128x96.f32"));
    let image = FeatureWindowInput::image(8, 6, 768, &patches);
    assert_eq!(host.encode(&tower, 0, &image), Ok(12));
    let rows = seat_rows(&tower, 0);
    let bytes: Vec<u8> = rows.iter().flat_map(|value| value.to_le_bytes()).collect();
    println!(
        "vision-cpu rows={} sha256={}",
        rows.len(),
        sha2::Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    // the seal gave the constants span and its coverage map back (C5)
    {
        let backend = executor::backend();
        let load = backend.residents().models[&tower.model.0.raw];
        let page = crate::placement::page_bytes();
        crate::encoder_load::tests::assert_constants_held_once(
            &backend.residents().loads[&load],
            copied.div_ceil(page) * page,
            "Qwen 3.8 tower",
        );
    }
    host.release(&tower);
    drop(host);
    host::reset();
}

/// **The vision tower answers one set of bits at every kernel set** (permanent, owner decision of 2026-11-17): the tiny
/// tower over a 32 x 32 window (1,024 patches: the patch taps, every block's products, the attention and the merger, cut into
/// many tasks) at 16 participants, forced through every set of `Isa::kernel_sets`, held on aarch64 to one digest.
///
/// **What the sets can split:** on aarch64 nothing yet: the tower's product (`Tile`) and attention (`Attend`) have no NEON body,
/// so every aarch64 set runs the scalar body and the assertion holds that it stays so. On x86_64 the AVX2 and AVX-512 bodies of
/// `Tile` and `Attend` are what the sets would split once the assertion is turned on there. No mutation was run on this test.
#[test]
fn the_vision_tower_answers_one_digest_at_every_kernel_set() {
    let _lock = host::plugin_lock();
    host::reset();
    let path = std::env::temp_dir().join(format!(
        "tenta-cpu-vision-{}-kernel-sets.gguf",
        std::process::id()
    ));
    write_tiny_mmproj(&path);
    let artifact = tenta_serving::vision_artifact::vision_artifact_from_path(&path);
    let _ = std::fs::remove_file(&path);
    let (artifact, file) = artifact.expect("the tiny artifact");
    let patch = TINY.4 as usize;
    let values = 3 * patch * patch;
    let mut host = Host::open();
    let tower = host.load(
        &artifact.manifest,
        &artifact.load_snapshot().expect("the snapshot"),
        1024,
        1,
        |write| artifact.for_each_chunk(&file, write),
    );
    let model = tower_model(&tower);
    let patches = synthetic_patches(32, 32, patch);
    let window = FeatureWindowInput::image(32, 32, values as u32, &patches);
    crate::encoder_kernel_set_tests::one_answer_at_every_kernel_set(
        "vision-tower",
        crate::encoder_kernel_set_tests::VISION,
        || {
            rows_with(
                &model,
                1024,
                &window,
                16,
                crate::encoder_kernels::kernel_isa(),
            )
            .iter()
            .map(|value| value.to_bits())
            .collect()
        },
    );
    drop(model);
    host.release(&tower);
    drop(host);
    host::reset();
}

/// **The host's tower policy is admitted**: the host loads a tower beside its text model in a pool of image rows
/// (`POOL_POSITIONS`, two maximal images, `pool_value` in rows), which is the one pool this backend cuts, so the begin
/// reserves what a whole pool's does; any other count of rows is refused by name before anything is reserved.
///
/// **Mutation caught:** the begin refusing `POOL_POSITIONS` (the 2026-11-18 `--mmproj` start on the GB10), or admitting a
/// pool of another size than the one it cuts.
#[test]
fn the_hosts_pool_of_image_rows_is_the_towers_one_pool() {
    let path = std::env::temp_dir().join(format!(
        "tenta-cpu-vision-{}-tiny-pool.gguf",
        std::process::id()
    ));
    write_tiny_mmproj(&path);
    let artifact = tenta_serving::vision_artifact::vision_artifact_from_path(&path);
    let _ = std::fs::remove_file(&path);
    let (artifact, _file) = artifact.expect("the tiny artifact");
    let snapshot = artifact.load_snapshot().expect("the snapshot");
    let page = crate::placement::page_bytes();
    let policy = |pool_kind, pool_value| WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind,
        pool_reserved: 0,
        pool_value,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 2,
        seats_reserved: 0,
        selected_context: snapshot.shape.context,
        prefill_chunk_tokens: 64,
    };
    let begin = |policy: &WorkspacePolicyRepr| {
        crate::vision_resident::begin_workspace(
            &artifact.manifest,
            &snapshot,
            policy,
            0,
            u64::MAX,
            page,
        )
    };
    let whole = begin(&policy(WorkspacePolicyRepr::POOL_WHOLE, 0)).expect("a whole pool");
    let rows = 2 * (snapshot.shape.context / 4);
    assert_eq!(
        begin(&policy(WorkspacePolicyRepr::POOL_POSITIONS, rows)).expect("the host's pool"),
        whole
    );
    for kind in [
        WorkspacePolicyRepr::POOL_FIT_DEVICE,
        WorkspacePolicyRepr::POOL_ONE_BUDGET,
    ] {
        assert_eq!(
            begin(&policy(kind, u64::MAX)).expect("an admitted pool kind"),
            whole,
            "pool kind {kind}"
        );
    }
    for other in [rows - 1, rows + 1] {
        assert!(
            begin(&policy(WorkspacePolicyRepr::POOL_POSITIONS, other)).is_err(),
            "a pool of {other} rows"
        );
    }
}
