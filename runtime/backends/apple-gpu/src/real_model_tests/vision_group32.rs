// =============================================================================
// File: vision_group32.rs
// Description: The Qwen3-VL vision tower loaded through the one resident path as a sealed model and run through group 32 on Metal: the cross region it declares, image windows appended to a seat, the rows against the reference tower, the refusals.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu a_sealed_vision_tower -- --ignored --nocapture
// =============================================================================

//! **The `qwen3vl-vision-tower` profile on Metal, end to end.** The mmproj is made one resident
//! artifact (`tenta_serving::vision_artifact`), written through the model-load words chunk by
//! chunk, sealed, and then run: `encode_features` with image windows on a seat, the rows it leaves
//! read back and held to the CPU reference tower.

use super::*;
use tenta_device::plugin::repr::{
    CROSS_REGION_FLAG_EMBEDDING_ROWS, CROSS_REGION_FLAG_IMAGE_WINDOWS,
    CROSS_REGION_FLAG_MULTI_WINDOW, FeatureWindowInput,
};
use tenta_serving::vision_artifact::{VisionArtifact, vision_artifact_from_path};
use tenta_vision_tower::VisionTower;

fn mmproj() -> PathBuf {
    PathBuf::from(tenta_test_models::path(
        "bench/mmproj-Qwen3.8-27B-BF16.gguf",
    ))
}

fn reference_patches(name: &str) -> Vec<f32> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../evidence/TF-P02-104/qwen-vl-reference")
        .join(name);
    std::fs::read(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// **Writes the artifact through the model-load words**, chunk by chunk as the host produces them.
fn upload(
    adapter: &mut InProcessAdapter,
    load: tenta_device::plugin::repr::ModelLoadHandle,
    context: &ModelLoadContextRepr,
    artifact: &VisionArtifact,
    file: &[u8],
) {
    artifact
        .for_each_chunk(file, |component, offset, bytes, hash| {
            adapter
                .write_model_chunk(
                    load,
                    context,
                    component,
                    offset,
                    bytes,
                    ContentHashRepr::of(&hash).expect("a hash"),
                )
                .expect("a chunk written");
            Ok(())
        })
        .expect("the artifact's chunks");
}

impl Stepping {
    /// **Loads an mmproj as a resident vision tower over `seats` seats** and binds an executable to
    /// it, as the host will.
    /// `budget`: a `POOL_ONE_BUDGET` workspace of `seats` ids under that many bytes, its plan naming
    /// the one-budget accounting (ABI 50); `None` the whole pool.
    fn open_vision(
        artifact: &VisionArtifact,
        file: &[u8],
        seats: u32,
        budget: Option<u64>,
    ) -> Self {
        let snapshot = artifact.load_snapshot().expect("the snapshot");
        let manifest_bytes = artifact.manifest.encode().expect("encoded");
        let artifact_hash =
            ContentHashRepr::of(&artifact.manifest.content_address().expect("an address"))
                .expect("a hash");
        let admitted =
            hosting::register(&mut AdapterRegistry::new(), &plugin::tables()).expect("registered");
        let mut adapter = hosting::in_process_adapter(admitted.generation()).expect("an adapter");
        let backend = adapter
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: u32::try_from(adapter.generation()).expect("small"),
                security: LOAD_ENVELOPE,
            })
            .expect("created");
        let physical = hosting::default_physical_device().expect("a device");
        let device = adapter
            .open_device(backend, physical, LOAD_ENVELOPE)
            .expect("opened");
        static PARENT: u8 = 1;
        let endpoint = SourceParentEndpoint {
            struct_size: std::mem::size_of::<SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
            callback: Some(source_parent),
        };
        let installation = SourceOperationContext {
            row_id: 0,
            row_incarnation: 0,
            operation_nonce: 0,
            ..source_context(1)
        };
        let mut install_reply: Option<SourceParentInstallReply> = None;
        adapter
            .install_source_parent(device, &endpoint, &installation, &mut install_reply)
            .expect("installed");
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: if budget.is_some() {
                WorkspacePolicyRepr::POOL_ONE_BUDGET
            } else {
                WorkspacePolicyRepr::POOL_WHOLE
            },
            pool_reserved: 0,
            pool_value: budget.unwrap_or(0),
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats,
            seats_reserved: 0,
            selected_context: artifact.metadata.shape.context as u64,
            prefill_chunk_tokens: 64,
        };
        let context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: LOAD_ENVELOPE,
            device_incarnation: device.generation(),
            source_operation: source_context(4),
        };
        let mut reply: Option<SourceModelBeginReply> = None;
        let pair = adapter
            .begin_model_load(
                device,
                &context,
                &manifest_bytes,
                artifact_hash,
                &snapshot,
                &policy,
                &mut reply,
            )
            .expect("begun");
        if budget.is_some() {
            let plan = [tenta_device::plugin::repr::PrecisionRoleRepr::request(
                tenta_device::plugin::repr::precision_role::POOL_ACCOUNTING,
                tenta_device::plugin::repr::PrecisionRoleRepr::REQUIRED,
                tenta_device::plugin::repr::PrecisionRoleRepr::NATIVE,
                [1, 0, 0, 0],
            )];
            let mut answers = [tenta_device::plugin::repr::PrecisionRoleRepr::UNWRITTEN];
            adapter
                .set_precision_plan(pair.load, &context, &plan, &mut answers)
                .expect("the one-budget accounting");
        }
        upload(&mut adapter, pair.load, &context, artifact, file);
        let sealed = adapter
            .seal_model(pair.load, pair.workspace, &context)
            .expect("sealed");
        let executable = adapter
            .compile_region(device, &ArtifactRepr::NULL)
            .expect("a region from no artifact");
        let world = ConformanceWorld {
            security: LOAD_ENVELOPE,
            ..ConformanceWorld::fixed()
        };
        let row_bytes = artifact.metadata.shape.vocabulary * 4;
        // an id bound is no count of rows a pass writes: 64 rows, a call's most
        let seats = seats.min(64);
        let input = adapter
            .alloc(device, (STEP_PAYLOAD_SEAT_HEADER_BYTES + 4 * 1024) as u64)
            .expect("an input");
        let output = adapter
            .alloc(device, (row_bytes * seats as usize) as u64)
            .expect("an output");
        let windows = [ExecutionBufferRepr::new(
            output,
            0,
            (row_bytes * seats as usize) as u64,
            1,
            ExecutionBufferRepr::ACCESS_WRITE,
        )];
        adapter
            .bind(executable, &conformance::bind_info(&world), &windows)
            .expect("bound");
        let mut stepping = Self {
            adapter,
            backend,
            device,
            executable,
            world,
            input,
            output,
            row_bytes,
            shape: snapshot.shape,
            model: sealed,
            workspace: pair.workspace,
            load: pair.load,
            context,
            ledger: None,
            plan_answers: Vec::new(),
        };
        let seat = stepping.seat(0);
        stepping
            .adapter
            .bind_model(stepping.executable, &seat)
            .expect("the executable bound to the model");
        stepping
    }

    /// One image window appended to `slot`'s region.
    fn encode_image(&mut self, slot: u32, grid: (u16, u16), patches: &[f32]) -> PluginResult<u64> {
        let seat = self.seat(slot);
        self.adapter.encode_features(
            self.executable,
            &seat,
            &FeatureWindowInput::image(grid.0, grid.1, 768, patches),
        )
    }

    /// The half rows `slot` holds, widened.
    fn held_rows(&self, slot: u32) -> Vec<f32> {
        executor::backend()
            .tower_rows_for_test(&self.seat(slot))
            .expect("a tower seat")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| tenta_quant::fp16_to_f32(u16::from_le_bytes(*pair)))
            .collect()
    }
}

fn cosine(a: &[f32], b: &[f32], width: usize) -> f64 {
    let mut worst = 1.0_f64;
    for (x, y) in a.chunks(width).zip(b.chunks(width)) {
        let (mut dot, mut nx, mut ny) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (p, q) in x.iter().zip(y) {
            let (p, q) = (f64::from(*p), f64::from(*q));
            dot += p * q;
            nx += p * p;
            ny += q * q;
        }
        worst = worst.min(dot / (nx.sqrt() * ny.sqrt()));
    }
    worst
}

/// **A sealed vision tower leaves the reference tower's rows through group 32.** Two seats; a seat
/// takes several windows end to end; a mel window, a window past the region and a grid that does
/// not multiply are refused with the seat unchanged; `drop_cross` gives the region back.
///
/// **Mutation.** Write the second window at row 0 again: the held rows no longer follow the
/// reference. Skip the grid check: the odd grid runs.
#[test]
#[ignore = "reads the BF16 mmproj and the retained patches"]
fn a_sealed_vision_tower_leaves_the_rows_of_the_reference_through_group_32() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    executor::reset();
    let (artifact, file) = vision_artifact_from_path(&mmproj()).expect("the mmproj artifact");
    let tower = VisionTower::load(mmproj()).expect("the reference tower");
    let width = tower.shape().output_width;
    let mut stepping = Stepping::open_vision(&artifact, &file, 2, None);
    drop(file);

    let region = stepping
        .adapter
        .get_cross_region(&stepping.seat(0))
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
    assert_eq!(region.bytes, 4096 * 5120 * 2);
    assert_eq!(
        region.flags,
        CROSS_REGION_FLAG_EMBEDDING_ROWS
            | CROSS_REGION_FLAG_MULTI_WINDOW
            | CROSS_REGION_FLAG_IMAGE_WINDOWS
    );

    let small = reference_patches("patches-128x96.f32");
    let wide = reference_patches("patches-150x110.f32");
    // A mel window is refused by name; a grid that does not multiply is refused; nothing moved.
    let mel = vec![0.0_f32; 768 * 4];
    assert!(
        stepping
            .adapter
            .encode_features(
                stepping.executable,
                &stepping.seat(0),
                &FeatureWindowInput::mel(768, 4, &mel),
            )
            .is_err()
    );
    assert!(stepping.encode_image(0, (7, 6), &small).is_err());
    assert!(stepping.encode_image(0, (4, 6), &small).is_err());

    let started = std::time::Instant::now();
    assert_eq!(
        stepping.encode_image(0, (8, 6), &small).expect("encoded"),
        12
    );
    eprintln!("encode_features 8x6: {:?}", started.elapsed());
    assert_eq!(
        stepping.encode_image(0, (10, 6), &wide).expect("appended"),
        15
    );
    let want_small = tower.forward(8, 6, &small).expect("the reference");
    let want_wide = tower.forward(10, 6, &wide).expect("the reference");
    let held = stepping.held_rows(0);
    assert_eq!(held.len(), (12 + 15) * width);
    let (a, b) = held.split_at(12 * width);
    let (first, second) = (cosine(a, &want_small, width), cosine(b, &want_wide, width));
    eprintln!("window 1 cosine {first:.7}, window 2 cosine {second:.7}");
    assert!(first > 0.9999 && second > 0.9999);

    // The second seat is its own.
    assert_eq!(
        stepping.encode_image(1, (10, 6), &wide).expect("encoded"),
        15
    );
    assert_eq!(stepping.held_rows(1).len(), 15 * width);
    assert_eq!(stepping.held_rows(0).len(), (12 + 15) * width);

    // The release gives the region back; the seat takes a window again from row 0.
    stepping
        .adapter
        .drop_cross(&stepping.seat(0))
        .expect("released");
    assert_eq!(
        stepping.encode_image(0, (8, 6), &small).expect("encoded"),
        12
    );
    let again = stepping.held_rows(0);
    assert_eq!(again.len(), 12 * width);
    assert!(cosine(&again, &want_small, width) > 0.9999);
}

/// **The vision tower's seats are records of one budget** (ABI 50, `POOL_ONE_BUDGET`): 1,024 ids
/// under a budget of two and a half regions (4,096 rows of 5,120 halves). The records follow
/// `records_under_one_budget` (charged at the window that makes a seat's region, never at an acquire); a seat a word took implicitly is charged at its first window and
/// refused there, with nothing taken, while the budget is out; a window on a charged seat leaves the
/// reference tower's rows, and what the device allocated stays within what the budget charges.
///
/// **Mutation.** Charge the record at `acquire_seat`, keep it past `retire_seat`, let a window through
/// uncharged, or keep a refused window's record: a figure moves and this fails.
#[test]
#[ignore = "reads the BF16 mmproj and the retained patches"]
fn the_vision_towers_seats_are_records_of_one_budget() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    executor::reset();
    let (artifact, file) = vision_artifact_from_path(&mmproj()).expect("the mmproj artifact");
    let tower = VisionTower::load(mmproj()).expect("the reference tower");
    let width = tower.shape().output_width;
    let page = crate::platform::page_bytes().expect("a page");
    let record = (4096_u64 * 5120 * 2).next_multiple_of(page);
    let p = 2 * record + record / 2;
    let mut stepping = Stepping::open_vision(&artifact, &file, 1024, Some(p));
    drop(file);
    let small = reference_patches("patches-128x96.f32");
    records_under_one_budget(&mut stepping, record, p, &mut |stepping, seat| {
        stepping.encode_image(seat, (8, 6), &small).map(|_| ())
    });
    let model = stepping.seat(0).model.0.raw;
    let allocated = || {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.allocated_request_bytes())
            .expect("an engine")
    };
    // a window on seat 0 charges its record, and its region is exactly that record
    assert_eq!(
        stepping.encode_image(0, (8, 6), &small).expect("encoded"),
        12
    );
    assert_eq!(allocated(), record, "a seat's region is its record");
    let want = tower.forward(8, 6, &small).expect("the reference");
    let held = stepping.held_rows(0);
    assert!(cosine(&held, &want, width) > 0.9999);
    budget_within(model, "a window");
    assert_eq!(
        stepping.encode_image(1, (8, 6), &small).expect("encoded"),
        12
    );
    // seat 5, which no acquire took, is refused at its first window: a shortfall (`BUSY`)
    let refused = stepping
        .encode_image(5, (8, 6), &small)
        .expect_err("no room for a third record");
    assert!(
        matches!(
            refused,
            tenta_device::plugin::error::PluginRefusal::PluginRefused {
                status: tenta_device::plugin::status::Status::BUSY,
                ..
            }
        ),
        "{refused:?}"
    );
    assert_eq!(budget_within(model, "a refused window").records, 2 * record);
    assert_eq!(allocated(), 2 * record, "a refused window makes no region");
    // the host's road between requests: the region dropped gives its record back
    stepping
        .adapter
        .drop_cross(&stepping.seat(0))
        .expect("the region dropped");
    assert_eq!(budget_within(model, "a dropped region").records, record);
    assert_eq!(allocated(), record);
    // seat 5 is charged at its first window, and its record comes back with its region
    assert_eq!(
        stepping.encode_image(5, (8, 6), &small).expect("encoded"),
        12
    );
    assert_eq!(budget_within(model, "an implicit seat").records, 2 * record);
    stepping
        .adapter
        .drop_cross(&stepping.seat(5))
        .expect("the region dropped");
    assert_eq!(
        budget_within(model, "an implicit seat's dropped region").records,
        record
    );
    stepping
        .adapter
        .retire_seat(&stepping.seat(1))
        .expect("seat 1 retired");
    assert_eq!(budget_within(model, "everything given back").records, 0);
    assert_eq!(allocated(), 0);
}
