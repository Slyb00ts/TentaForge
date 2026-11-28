//! **A lost device ends only the models on it** (TF-P02-121): the adapter's fence rule for a step
//! word's `DEVICE_LOST`, over the conforming fixture with one model's `step_rows` answering it.
//!
//! Narrowed only where the host proves the attribution from its own records (one model, whole on
//! one device, another device still serving, a registered adapter); everything else fences the
//! adapter exactly as before.

use super::*;

/// The adapter a core hosts: registered, so a proven one-device loss is contained.
fn registered_adapter() -> InProcessAdapter {
    InProcessAdapter::registered(fixture::conforming_tables(), 1, LifecycleHandle::active())
        .expect("conforming tables are admitted")
}

/// One sealed fixture model with a bound executable and one reserved seat.
struct Stepped {
    executable: ExecutableHandle,
    seat: SeatContextRepr,
    device: DeviceHandle,
}

impl Stepped {
    fn on_its_own_device(adapter: &mut dyn WorkerTransport) -> Self {
        let (model, workspace, context, device) = seal_a_fixture_model(adapter);
        let (seat, _) = seat_and_prefix(model, workspace, &context, 0, 1, 16);
        let executable = bound_step_executable(adapter, device, &context, &seat);
        assert_eq!(
            adapter.reserve_seat(&seat, 32).map(|answer| answer.granted),
            Ok(1)
        );
        Self {
            executable,
            seat,
            device,
        }
    }

    /// One `step_rows` of `token` at `position`, answered as the row's bit patterns.
    fn step(
        &self,
        adapter: &mut dyn WorkerTransport,
        token: u32,
        position: u64,
    ) -> Result<Vec<u32>, PluginRefusal> {
        let step = BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot: 0,
            token,
            position,
        };
        let mut row = vec![0.0_f32; FIXTURE_ROW_WORDS];
        let mut presence = [0_u8; 1];
        let mut one: [&mut [f32]; 1] = [&mut row];
        adapter.step_rows(
            self.executable,
            &self.seat,
            &[step],
            &mut one,
            &mut presence,
        )?;
        Ok(row.iter().map(|word| word.to_bits()).collect())
    }
}

/// The fixture with the model sealed `ordinal`-th answering `status` to every `step_rows` after
/// its first `after`.
fn losing(ordinal: u32, status: Status, after: usize) -> Behaviour {
    Behaviour {
        refuse_function: Some(GroupFunction::StepRows),
        refuse_status: Some(status),
        refuse_after: after,
        refuse_only_ordinal: Some(ordinal),
        ..Behaviour::conforming()
    }
}

/// A step's answer, as the row's bit patterns.
type StepAnswer = Result<Vec<u32>, PluginRefusal>;

/// `a`'s rows for four steps, with `b` stepped between them, under `behaviour`.
fn two_models_stepping(
    adapter: &mut InProcessAdapter,
    behaviour: Behaviour,
) -> (Vec<Vec<u32>>, Vec<StepAnswer>, Stepped, Stepped) {
    fixture::configure(behaviour);
    let a = Stepped::on_its_own_device(adapter);
    let b = Stepped::on_its_own_device(adapter);
    let mut rows = Vec::new();
    let mut answers = Vec::new();
    for position in 0..4_u64 {
        rows.push(
            a.step(adapter, 7 + position as u32, position)
                .expect("the healthy model steps"),
        );
        answers.push(b.step(adapter, 9, position));
    }
    (rows, answers, a, b)
}

/// **Model B's card is lost; model A keeps stepping, bit for bit as with no fault.** B's step
/// answers `DeviceFenced` (status `DEVICE_LOST`), the adapter is not fenced, every later word on B
/// is refused before the backend, and A's seat words go on.
///
/// **Mutation.** Drop the narrowing in `settle_loss` (fence on every `DEVICE_LOST`): A's next step
/// answers `WorkerLost` and the first `expect` fails.
#[test]
fn a_lost_device_fences_only_the_model_on_it() {
    let _lock = fixture::behaviour_lock();
    let mut control = registered_adapter();
    let (expected, healthy, _, _) = two_models_stepping(&mut control, Behaviour::conforming());
    assert!(healthy.iter().all(Result::is_ok));

    let mut adapter = registered_adapter();
    let (rows, answers, a, b) =
        two_models_stepping(&mut adapter, losing(1, Status::DEVICE_LOST, 1));
    assert_eq!(
        rows, expected,
        "the healthy model's rows changed under the fault"
    );
    assert!(answers[0].is_ok(), "{:?}", answers[0]);
    for answer in &answers[1..] {
        assert_eq!(
            answer,
            &Err(PluginRefusal::DeviceFenced {
                function: GroupFunction::StepRows
            })
        );
    }
    assert!(answers[1..].iter().all(|answer| {
        answer
            .as_ref()
            .is_err_and(|refusal| refusal.status() == Status::DEVICE_LOST)
    }));
    assert!(!adapter.terminally_fenced(), "the whole adapter was fenced");
    // Every later word naming B is refused by the host, cleanup included.
    for refusal in [
        adapter.reserve_seat(&b.seat, 8).map(|_| ()).unwrap_err(),
        adapter.truncate_seat(&b.seat, 0).map(|_| ()).unwrap_err(),
        adapter.release_seat(&b.seat).unwrap_err(),
    ] {
        assert!(
            matches!(refusal, PluginRefusal::DeviceFenced { .. }),
            "{refusal:?}"
        );
    }
    // Every device word naming B's card is refused before the backend too.
    for refusal in [
        adapter.capabilities(b.device).map(|_| ()).unwrap_err(),
        adapter.health(b.device).map(|_| ()).unwrap_err(),
        adapter.alloc(b.device, 4096).map(|_| ()).unwrap_err(),
        adapter
            .compile_region(b.device, &ArtifactRepr::from_hash(ContentHashRepr::ZERO))
            .map(|_| ())
            .unwrap_err(),
        adapter.create_queue(b.device, 0).map(|_| ()).unwrap_err(),
        adapter.unload_region(b.executable).unwrap_err(),
        adapter.close_device(b.device).unwrap_err(),
    ] {
        assert!(
            matches!(refusal, PluginRefusal::DeviceFenced { .. }),
            "{refusal:?}"
        );
    }
    // A's device words, seat words and steps go on.
    assert!(adapter.capabilities(a.device).is_ok());
    assert!(adapter.truncate_seat(&a.seat, 0).is_ok());
    assert_eq!(
        adapter
            .reserve_seat(&a.seat, 32)
            .map(|answer| answer.granted),
        Ok(1)
    );
    assert_eq!(a.step(&mut adapter, 7, 0).as_ref(), Ok(&expected[0]));
    fixture::configure(Behaviour::conforming());
}

/// **The last device's loss fences the adapter, exactly as before**: one model on one device.
#[test]
fn the_only_device_lost_fences_everything_as_before() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(losing(0, Status::DEVICE_LOST, 0));
    let mut adapter = registered_adapter();
    let only = Stepped::on_its_own_device(&mut adapter);
    assert_eq!(
        only.step(&mut adapter, 7, 0),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::StepRows,
            status: Status::DEVICE_LOST
        })
    );
    assert!(adapter.terminally_fenced());
    fixture::configure(Behaviour::conforming());
}

/// **One model's card lost beside an idle open card fences everything, as a lone card did**: an
/// opened device that holds no model does not count as one that still serves.
#[test]
fn a_lost_device_beside_an_idle_one_fences_everything() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(losing(0, Status::DEVICE_LOST, 0));
    let mut adapter = registered_adapter();
    let only = Stepped::on_its_own_device(&mut adapter);
    let world = ConformanceWorld::fixed();
    let backend = adapter.create(world.create_info(1)).expect("created");
    let _idle = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("an idle device");
    assert_eq!(
        only.step(&mut adapter, 7, 0),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::StepRows,
            status: Status::DEVICE_LOST
        })
    );
    assert!(adapter.terminally_fenced());
    fixture::configure(Behaviour::conforming());
}

/// **Once both devices are lost the adapter is fenced**: the first loss is contained, the second
/// is the last device's and fences everything.
#[test]
fn the_second_of_two_lost_devices_fences_everything() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(losing(1, Status::DEVICE_LOST, 0));
    let mut adapter = registered_adapter();
    let a = Stepped::on_its_own_device(&mut adapter);
    let b = Stepped::on_its_own_device(&mut adapter);
    assert!(matches!(
        b.step(&mut adapter, 9, 0),
        Err(PluginRefusal::DeviceFenced { .. })
    ));
    assert!(!adapter.terminally_fenced());
    // Model A's card goes too (the fixture's refusal moves to it, the configuration kept).
    fixture::refuse_model_with(GroupFunction::StepRows, Status::DEVICE_LOST, Some(0));
    assert_eq!(
        a.step(&mut adapter, 7, 0),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::StepRows,
            status: Status::DEVICE_LOST
        })
    );
    assert!(adapter.terminally_fenced());
    fixture::configure(Behaviour::conforming());
}

/// **An uncertain outcome that is not `DEVICE_LOST` fences everything, another device or not**: a
/// panic status, and a status this build does not define.
#[test]
fn a_panic_or_an_unknown_status_still_fences_everything() {
    let _lock = fixture::behaviour_lock();
    for status in [Status::PANIC, Status(0xdead)] {
        let mut adapter = registered_adapter();
        fixture::configure(losing(1, status, 0));
        let a = Stepped::on_its_own_device(&mut adapter);
        let b = Stepped::on_its_own_device(&mut adapter);
        let answer = b.step(&mut adapter, 9, 0);
        assert!(
            !matches!(answer, Err(PluginRefusal::DeviceFenced { .. })),
            "{status:?}: {answer:?}"
        );
        assert!(adapter.terminally_fenced(), "{status:?}");
        assert!(a.step(&mut adapter, 7, 0).is_err(), "{status:?}");
    }
    fixture::configure(Behaviour::conforming());
}

/// **A seat word's `DEVICE_LOST` fences everything, another device serving or not**: only a step
/// word proves its one device ([`crate::plugin::overlap::LossScope`]); `release_seat` answering
/// `DEVICE_LOST` (a backend whose cut tore under the release: its table and its card no longer
/// agree, `tenta-pool-runtime`'s `DeviceErrors::torn`) is an uncertain outcome, so the adapter is
/// fenced and no later word runs, on that model or on the one beside it. The backend keeps no
/// fence of its own for this (NVIDIA's card test of the torn release asserts the status alone).
///
/// **Mutation.** Answer `release_seat`'s refusal without `fenced_if_uncertain`: the adapter is
/// not fenced (the first assertion after the release fails; the other model's step would then
/// answer its row, which is the one later assertion only the fence can turn into an error).
#[test]
fn a_seat_words_device_lost_fences_everything() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let mut adapter = registered_adapter();
    let a = Stepped::on_its_own_device(&mut adapter);
    let b = Stepped::on_its_own_device(&mut adapter);
    assert!(a.step(&mut adapter, 7, 0).is_ok());
    assert!(b.step(&mut adapter, 9, 0).is_ok());
    fixture::refuse_only_with(GroupFunction::ReleaseSeat, Status::DEVICE_LOST);
    assert_eq!(
        adapter.release_seat(&b.seat),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::ReleaseSeat,
            status: Status::DEVICE_LOST
        })
    );
    assert!(adapter.terminally_fenced());
    // no later word reaches the backend, on either model (the fixture would answer them all)
    fixture::refuse_only(None);
    assert!(a.step(&mut adapter, 8, 1).is_err());
    assert!(adapter.reserve_seat(&a.seat, 8).is_err());
    assert!(adapter.release_seat(&b.seat).is_err());
    fixture::configure(Behaviour::conforming());
}

/// **A model that spans two devices never has its loss narrowed**: a two-stage model (ABI 21)
/// whose step answers `DEVICE_LOST` fences the adapter although a third device serves.
#[test]
fn a_spanned_model_s_loss_fences_everything() {
    use conformance::DeviceSpanSubject;
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let mut adapter = registered_adapter();
    let healthy = Stepped::on_its_own_device(&mut adapter);
    let mut subject = FixtureSpanSubject::open(&mut adapter);
    let (context, pair) = subject.begin(&mut adapter).expect("began");
    let stages = [
        super::super::repr::DeviceStageRepr::new(subject.loading, 1),
        super::super::repr::DeviceStageRepr::new(subject.other, 3),
    ];
    assert_eq!(adapter.span_model(pair.load, &context, &stages), Ok(()));
    subject
        .write(&mut adapter, pair.load, &context)
        .expect("written");
    let model = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .expect("sealed");
    let (seat, _) = seat_and_prefix(model, pair.workspace, &context, 0, 1, 16);
    let executable = bound_step_executable(&mut adapter, subject.loading, &context, &seat);
    assert_eq!(
        adapter.reserve_seat(&seat, 32).map(|answer| answer.granted),
        Ok(1)
    );
    let spanned = Stepped {
        executable,
        seat,
        device: subject.loading,
    };
    // The spanned model was sealed second.
    fixture::refuse_model_with(GroupFunction::StepRows, Status::DEVICE_LOST, Some(1));
    assert_eq!(
        spanned.step(&mut adapter, 9, 0),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::StepRows,
            status: Status::DEVICE_LOST
        })
    );
    assert!(adapter.terminally_fenced());
    assert!(healthy.step(&mut adapter, 7, 0).is_err());
    fixture::configure(Behaviour::conforming());
}

/// **A target whose drafter is on another device never has its loss narrowed**, whatever the
/// backend answered the attach.
#[test]
fn a_target_with_a_drafter_on_another_device_fences_everything() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let mut adapter = registered_adapter();
    let target = Stepped::on_its_own_device(&mut adapter);
    let drafter = Stepped::on_its_own_device(&mut adapter);
    let _answered = adapter.attach_drafter(&target.seat, &drafter.seat);
    assert!(!adapter.terminally_fenced());
    fixture::refuse_model_with(GroupFunction::StepRows, Status::DEVICE_LOST, Some(0));
    assert_eq!(
        target.step(&mut adapter, 7, 0),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::StepRows,
            status: Status::DEVICE_LOST
        })
    );
    assert!(adapter.terminally_fenced());
    fixture::configure(Behaviour::conforming());
}

/// **The worker-side adapter keeps the old rule** (its bridge client reads every `DEVICE_LOST` as
/// a lost worker): two models, one lost, everything fenced.
#[test]
fn the_unregistered_adapter_keeps_the_old_rule() {
    let _lock = fixture::behaviour_lock();
    let mut adapter = fresh_adapter(1);
    fixture::configure(losing(1, Status::DEVICE_LOST, 0));
    let a = Stepped::on_its_own_device(&mut adapter);
    let b = Stepped::on_its_own_device(&mut adapter);
    assert_eq!(
        b.step(&mut adapter, 9, 0),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::StepRows,
            status: Status::DEVICE_LOST
        })
    );
    assert!(adapter.terminally_fenced());
    assert!(a.step(&mut adapter, 7, 0).is_err());
    fixture::configure(Behaviour::conforming());
}
