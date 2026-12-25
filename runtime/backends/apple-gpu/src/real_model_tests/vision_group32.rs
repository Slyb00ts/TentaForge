// =============================================================================
// File: vision_group32.rs
// Description: The Qwen3-VL and the NemoChonk Nano vision tower loaded through the one resident path as sealed models and run through group 32 on Metal: the cross region it declares, image windows appended to a seat, the rows against the reference tower, the refusals.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu a_sealed_vision_tower -- --ignored --nocapture
// =============================================================================

//! **The `qwen3vl-vision-tower` profile on Metal, end to end.** The mmproj is made one resident
//! artifact (`tenta_serving::vision_artifact`), written through the model-load words chunk by
//! chunk, sealed, and then run: `encode_features` with image windows on a seat, the rows it leaves
//! read back and held to the CPU reference tower.

use super::*;
use tenta_device::plugin::repr::{
    CROSS_REGION_FLAG_EMBEDDING_ROWS, CROSS_REGION_FLAG_IMAGE_WINDOWS,
    CROSS_REGION_FLAG_MULTI_WINDOW, FeatureWindowInput, TOWER_PASS_CUT, precision_role,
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
    /// the one-budget accounting (ABI 50); `None` the whole pool. `exact`: the plan `--prompt-precision exact` writes.
    fn open_vision(
        artifact: &VisionArtifact,
        file: &[u8],
        seats: u32,
        budget: Option<u64>,
        exact: bool,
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
        let asked = [
            (
                budget.is_some(),
                precision_role::POOL_ACCOUNTING,
                [1, 0, 0, 0],
            ),
            (exact, precision_role::PROMPT_ACTIVATION, [0; 4]),
        ];
        let plan: Vec<_> = asked
            .into_iter()
            .filter(|asked| asked.0)
            .map(|(_, role, words)| {
                let [required, native] = [PrecisionRoleRepr::REQUIRED, PrecisionRoleRepr::NATIVE];
                PrecisionRoleRepr::request(role, required, native, words)
            })
            .collect();
        if !plan.is_empty() {
            let mut answers = vec![PrecisionRoleRepr::UNWRITTEN; plan.len()];
            adapter
                .set_precision_plan(pair.load, &context, &plan, &mut answers)
                .expect("the plan");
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

    /// One image window of the Qwen3-VL tower's patches appended to `slot`'s region.
    fn encode_image(&mut self, slot: u32, grid: (u16, u16), patches: &[f32]) -> PluginResult<u64> {
        self.encode_patches(slot, grid, 768, patches)
    }

    /// The same of patches of `values`.
    fn encode_patches(
        &mut self,
        slot: u32,
        grid: (u16, u16),
        values: u32,
        patches: &[f32],
    ) -> PluginResult<u64> {
        let seat = self.seat(slot);
        self.adapter.encode_features(
            self.executable,
            &seat,
            &FeatureWindowInput::image(grid.0, grid.1, values, patches),
        )
    }

    /// **A window of `values` wide patches offered with a budget of `cut_ms` until it is over**, `between` run behind every
    /// stop: each one the ordinary `BUSY` of a stopped tower, the seat's rows what they were. Answers the rows and the
    /// segments.
    fn encode_in_segments(
        &mut self,
        (slot, grid): (u32, (u16, u16)),
        (values, patches): (u32, &[f32]),
        cut_ms: u16,
        mut between: impl FnMut(&mut Self),
    ) -> (u64, usize) {
        let window = FeatureWindowInput::image(grid.0, grid.1, values, patches).within(cut_ms);
        for segment in 1.. {
            let seat = self.seat(slot);
            match self
                .adapter
                .encode_features(self.executable, &seat, &window)
            {
                Ok(rows) => return (rows, segment),
                Err(tenta_device::plugin::PluginRefusal::PluginRefused { status, .. }) => {
                    assert_eq!(
                        (status, last_reason().as_str()),
                        (Status::BUSY, TOWER_PASS_CUT)
                    );
                }
                Err(refusal) => panic!("{refusal:?}"),
            }
            let held = executor::backend().tower_rows_for_test(&self.seat(slot));
            assert!(held.is_none(), "a stopped window left rows");
            between(self);
        }
        unreachable!("a window ends")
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

/// The least of [`cosines`].
fn cosine(a: &[f32], b: &[f32], width: usize) -> f64 {
    cosines(a, b, width).into_iter().fold(1.0, f64::min)
}

/// The cosine of each row of `width` values of `a` with `b`'s.
fn cosines(a: &[f32], b: &[f32], width: usize) -> Vec<f64> {
    let row = |(x, y): (&[f32], &[f32])| {
        let (mut dot, mut nx, mut ny) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (p, q) in x.iter().zip(y) {
            let (p, q) = (f64::from(*p), f64::from(*q));
            dot += p * q;
            nx += p * p;
            ny += q * q;
        }
        dot / (nx.sqrt() * ny.sqrt())
    };
    a.chunks(width).zip(b.chunks(width)).map(row).collect()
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
    let mut stepping = Stepping::open_vision(&artifact, &file, 2, None, false);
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

    // One request of two pictures of 146 x 110 patches, more rows than the largest picture leaves: promised together, both are
    // taken, the second with the bits of the first. Three are past the whole pool: answered with both figures and promised
    // nothing.
    let seat = stepping.seat(1);
    stepping.adapter.drop_cross(&seat).expect("released");
    let mut promise = |rows| {
        let answer = stepping.adapter.reserve_seat(&seat, rows);
        let answer = answer.expect("an answer");
        (
            answer.granted,
            answer.blocks_wanted,
            answer.blocks_available,
        )
    };
    assert_eq!(promise(12_045), (0, 12_045, 8192));
    assert_eq!(promise(8030).0, 1);
    let large: Vec<f32> = (0..146 * 110 * 768)
        .map(|at| (at as f32 * 0.37).sin())
        .collect();
    for _ in 0..2 {
        assert_eq!(
            stepping
                .encode_image(1, (146, 110), &large)
                .expect("encoded"),
            4015
        );
    }
    let both = stepping.held_rows(1);
    let (first, second) = both.split_at(4015 * width);
    assert_eq!(first.len(), second.len());
    assert!(
        first
            .iter()
            .zip(second)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert!(stepping.encode_image(1, (146, 110), &large).is_err());
    assert_eq!(stepping.held_rows(1).len(), 8030 * width);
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
    let mut stepping = Stepping::open_vision(&artifact, &file, 1024, Some(p), false);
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

/// **A window stopped at its blocks' ends leaves the bits of one run whole** (ABI 91), for both towers through the sealed
/// words: stopped behind every block and behind several, another seat's region dropped between two segments. A window
/// another one came before, or whose seat was dropped, begins again and leaves the same bits.
///
/// **Mutation.** Write a segment's inputs over the buffers of its walk, begin a segment one block late, or keep the walk
/// of a dropped seat: the bits or the count of segments differ.
#[test]
#[ignore = "reads the BF16 mmproj of Qwen3.8 and the Q8_0 mmproj of NemoChonk Nano"]
fn a_window_stopped_at_a_blocks_end_leaves_the_bits_of_a_whole_one() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    let nano = PathBuf::from(tenta_test_models::path(
        "whole/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
    ));
    let bits = |rows: &[f32]| rows.iter().map(|row| row.to_bits()).collect::<Vec<_>>();
    for (path, side, grids) in [
        (mmproj(), 16_u32, [(64, 48), (12, 20)]),
        (nano, 14, [(50, 42), (12, 20)]),
    ] {
        executor::reset();
        let (artifact, file) = vision_artifact_from_path(&path).expect("the mmproj artifact");
        let mut stepping = Stepping::open_vision(&artifact, &file, 2, None, false);
        drop(file);
        let values = 3 * side * side;
        let made = |(across, down): (u16, u16)| {
            let count = usize::from(across) * usize::from(down) * values as usize;
            let wave = |at: usize| ((at % 977) as f32 * 0.013).sin() + (at as f32 * 7e-5).cos();
            (0..count).map(wave).collect::<Vec<f32>>()
        };
        let pictures = grids.map(made);
        let drop_of = |own: &mut Stepping, slot: u32| {
            let seat = own.seat(slot);
            own.adapter
                .drop_cross(&seat)
                .expect("the region given back");
        };
        let whole = [0, 1].map(|at| {
            let answer = stepping.encode_patches(0, grids[at], values, &pictures[at]);
            let rows = bits(&stepping.held_rows(0));
            drop_of(&mut stepping, 0);
            (answer.expect("a window run whole"), rows)
        });
        // the segments of the first window at `cut_ms`, `once` run behind the first stop and `each` behind every one
        let mut run = |cut_ms: u16, once: &dyn Fn(&mut Stepping), each: &dyn Fn(&mut Stepping)| {
            let own = (values, pictures[0].as_slice());
            let mut stops = 0;
            let (rows, segments) = stepping.encode_in_segments((0, grids[0]), own, cut_ms, |own| {
                if stops == 0 {
                    once(own);
                }
                each(own);
                stops += 1;
            });
            eprintln!("{side} pixels a patch, {cut_ms} ms: {segments} segments");
            assert!(
                (rows, bits(&stepping.held_rows(0))) == whole[0],
                "a stop moved a bit at {cut_ms} ms"
            );
            drop_of(&mut stepping, 0);
            segments
        };
        let nothing = |_: &mut Stepping| ();
        let every = run(1, &nothing, &|own| drop_of(own, 1));
        assert!(every >= 20, "{every} segments of a millisecond");
        run(30, &nothing, &nothing);
        run(u16::MAX, &nothing, &nothing);
        let other = |own: &mut Stepping| {
            let answer = own.encode_patches(1, grids[1], values, &pictures[1]);
            let rows = bits(&own.held_rows(1));
            assert!(
                (answer.expect("the other window"), rows) == whole[1],
                "a window run over a stopped one lost its bits"
            );
        };
        assert_eq!(
            run(1, &other, &nothing),
            every + 1,
            "a given up window went on"
        );
        let again = run(1, &|own| drop_of(own, 0), &nothing);
        assert_eq!(again, every + 1, "a dropped seat's window went on");
        drop(stepping);
        executor::reset();
    }
}

/// The patches of a made-up picture of `across` x `down` patches of 14 pixels: slow waves of colour with a dark frame
/// across them, normalised as a picture's are.
fn painted(across: u16, down: u16, phase: f32) -> Vec<f32> {
    const SIDE: usize = 14;
    let value = |x: usize, y: usize, channel: usize| {
        if x % 97 < 6 || y % 61 < 4 {
            return -1.7;
        }
        let (x, y) = (x as f32, y as f32);
        let wave = (x * 0.021 + phase + channel as f32).sin() * (y * 0.034 - phase).cos();
        1.6 * wave + 0.2 * ((x * 1.3).sin() + (y * 0.9).cos())
    };
    let cells =
        (0..usize::from(down)).flat_map(|row| (0..usize::from(across)).map(move |at| (at, row)));
    cells
        .flat_map(|(at, row)| {
            (0..3 * SIDE * SIDE).map(move |own| {
                let (channel, y, x) = (own / (SIDE * SIDE), own / SIDE % SIDE, own % SIDE);
                value(at * SIDE + x, row * SIDE + y, channel)
            })
        })
        .collect()
}

/// **NemoChonk Nano's sealed tower leaves the CPU oracle's rows through group 32**, break rows among them. The tower
/// of a plan with `--prompt-precision exact` (every product in `f32`) answers the oracle's rows; the default, whose
/// matrix units read a row as two of `FP16`, stands by the exact tower: the median row of every window at cosine 0.99999
/// or better, none under 0.95 and at most 1 % of a window's under 0.999. The limits of ADR-0016's amendment of
/// 2026-12-23 are read on real pictures, which the repository does not hold.
///
/// Windows run one behind another on one seat. A window's bits are its own on another seat and behind other windows, a
/// seat gives its region back, and a window of another patch or grid is refused with the seat as it was. This is the
/// run `model_load::RUN_PROFILES` names for the profile.
///
/// **Mutation.** Turn by the column where the row belongs, merge the four patches one behind another, leave out the
/// break row or read a slice's attention rows from the window's start: a cosine falls or a length is another. Write
/// zeros for the second part of a row: the least row of 50 x 42 falls to 0.909.
#[test]
#[ignore = "reads the Q8_0 mmproj"]
fn nemochonk_nanos_tower_leaves_the_oracles_rows_through_group_32() {
    const VALUES: u32 = 588;
    const WIDTH: usize = 3_072;
    /// Patches across and down, the rows they leave and whether the oracle reads the window too (the others take it
    /// minutes).
    const WINDOWS: [((u16, u16), u64, bool); 5] = [
        ((6, 2), 3, true),
        ((10, 6), 17, true),
        ((20, 20), 109, true),
        ((40, 30), 314, false),
        ((50, 42), 545, false),
    ];
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    executor::reset();
    let path = PathBuf::from(tenta_test_models::path(
        "whole/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
    ));
    let (artifact, file) = vision_artifact_from_path(&path).expect("the mmproj artifact");
    let pictures = WINDOWS.map(|((across, down), ..)| painted(across, down, f32::from(across)));

    let mut stepping = Stepping::open_vision(&artifact, &file, 2, None, true);
    let exact: Vec<Vec<f32>> = WINDOWS
        .iter()
        .zip(&pictures)
        .map(|((grid, rows, _), picture)| {
            let made = stepping.encode_patches(1, *grid, VALUES, picture);
            assert_eq!(made.expect("a window"), *rows);
            let own = stepping.held_rows(1);
            let dropped = stepping.adapter.drop_cross(&stepping.seat(1));
            dropped.expect("the region given back");
            own
        })
        .collect();
    drop(stepping);
    executor::reset();
    let read = WINDOWS.iter().zip(&pictures).filter(|(window, _)| window.2);
    let read: Vec<_> = read
        .map(|(((across, down), ..), own)| {
            (usize::from(*across), usize::from(*down), own.as_slice())
        })
        .collect();
    let oracle = tenta_vision_tower::nemochonk_rows(&path, &read).expect("the oracle");
    for ((own, wanted), (across, down, _)) in exact.iter().zip(&oracle).zip(&read) {
        let near = cosine(own, wanted, WIDTH);
        eprintln!("{across} x {down}: the exact tower's least cosine with the oracle {near:.8}");
        assert!(
            own.len() == wanted.len() && near > 0.999_99,
            "{across} x {down}: {near}"
        );
    }

    let mut stepping = Stepping::open_vision(&artifact, &file, 2, None, false);
    drop(file);
    let region = stepping.adapter.get_cross_region(&stepping.seat(0));
    let region = region.expect("the region");
    let told = [
        region.needs_cross,
        region.bins,
        region.frames,
        region.cross_positions,
        region.row_width,
    ];
    assert_eq!(told, [1, VALUES, 12_100, 3_079, WIDTH as u32]);
    // refused, and the seat holds nothing
    assert!(stepping.encode_image(0, (8, 6), &[0.; 48 * 768]).is_err());
    for (grid, count) in [((7, 6), 42), ((112, 2), 224), ((6, 2), 10)] {
        let patches = vec![0.; count * VALUES as usize];
        assert!(stepping.encode_patches(0, grid, VALUES, &patches).is_err());
    }

    let mut first = 0;
    for ((window, picture), wanted) in WINDOWS.iter().zip(&pictures).zip(&exact) {
        let (grid, rows, _) = window;
        for (slot, place) in [(1, "alone"), (0, "behind others")] {
            let started = std::time::Instant::now();
            let made = stepping.encode_patches(slot, *grid, VALUES, picture);
            assert_eq!(made.expect(place), *rows);
            eprintln!("{grid:?} {place}: {:?}", started.elapsed());
        }
        let (alone, held) = (stepping.held_rows(1), stepping.held_rows(0));
        assert_eq!(alone.len(), *rows as usize * WIDTH);
        assert_eq!(wanted.len(), alone.len());
        let behind = &held[first..];
        assert_eq!(behind.len(), alone.len());
        assert!(
            alone
                .iter()
                .zip(behind)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "a window's rows depend on its seat"
        );
        first = held.len();
        let mut near = cosines(&alone, wanted, WIDTH);
        near.sort_by(f64::total_cmp);
        let under = near.partition_point(|near| *near < 0.999);
        let (least, median) = (near[0], near[near.len() / 2]);
        eprintln!("{grid:?}: least {least:.7}, median {median:.8}, {under} of {rows} under 0.999");
        assert!(
            least >= 0.95 && median >= 0.999_99,
            "{grid:?}: {least} {median}"
        );
        assert!(
            under * 100 <= near.len(),
            "{grid:?}: {under} rows under 0.999"
        );
        let dropped = stepping.adapter.drop_cross(&stepping.seat(1));
        dropped.expect("the region given back");
        let left = executor::backend().tower_rows_for_test(&stepping.seat(1));
        assert!(left.is_none(), "the region is still held");
    }
}
