// =============================================================================
// File: graph_plan_arena.rs
// Description: The host's graph account charges the arena a load's compute-precision plan answers (ABI 69, ADR-0013
//              amendment of 2026-12-02 on the graph arena after the plan), not the begin's, and the release refunds it.
// Example: cargo test -p tenta-serving --test graph_plan_arena
// =============================================================================

//! The conforming plugin fixture, hosted in this process, stores a graph's activations in half under the storage word
//! (`Behaviour::graph_stores_half`): its begin answers the `f32` arena and its plan's answer half of it. YuNet is loaded
//! through `GraphSession` under the two activation roles in `FP16`, once with the storage word `0` and once with `1`.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use tenta_core_types::encoding_code::PLAN_FP16;
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::fixture::{self, Behaviour, FIXTURE_HALF_STORING_GRAPH_ARENA_BYTES};
use tenta_device::plugin::hosting::InProcessAdapter;
use tenta_device::plugin::repr::{
    PrecisionRoleRepr as Role, SecurityEnvelope, precision_role as role,
};
use tenta_device::plugin::session::{
    BackendFront, DeviceFront, EventRetentionPolicy, ExecutionFront, ModelPort,
    TrustedExecutionHost,
};
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_device::plugin::{
    OriginalSourceParent, OriginalSourceParentConstruction, StartupConstruction,
};
use tenta_serving::graph::GraphSession;
use tenta_serving::graph_charges::GraphCharges;

/// A host tier no test load reaches.
const AMPLE: u64 = 1 << 40;
/// The seats each load asks.
const LOADED_SEATS: u32 = 2;
const ENVELOPE: SecurityEnvelope = SecurityEnvelope {
    security_context: 11,
    tenant: 23,
};

/// The fixture plugin in this process, one device opened and published.
struct Hosted {
    execution: ExecutionFront,
    port: ModelPort,
    device: DeviceFront,
    parent: OriginalSourceParent<()>,
    backend: BackendFront,
    owner: TrustedExecutionHost,
}

impl Hosted {
    fn open() -> Self {
        let adapter = InProcessAdapter::new(fixture::conforming_tables(), 1)
            .expect("the conforming tables are admitted");
        let policy = EventRetentionPolicy::new(NonZeroUsize::new(4096).expect("nonzero retention"));
        let owner =
            TrustedExecutionHost::from_owned(Box::new(adapter), 1, policy).expect("the session");
        let execution = owner.execution();
        let port = owner.model_port();
        let mut startup = StartupConstruction::holding();
        startup.acquire_process_entry_channel();
        let parent = OriginalSourceParentConstruction::holding(startup, vec![()])
            .complete_unenforced(&port)
            .unwrap_or_else(|cause| panic!("the source parent: {:?}", cause.cause()));
        let backend = execution
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: 1,
                security: ENVELOPE,
            })
            .expect("created");
        let device = execution
            .open_device(&backend, 0, ENVELOPE)
            .expect("opened");
        parent
            .install_device(&port, &device)
            .expect("the device installation");
        parent.publish(&port, &[&device]).expect("published");
        parent
            .admit_row(0, &port, &device, ENVELOPE)
            .expect("the device row");
        Self {
            execution,
            port,
            device,
            parent,
            backend,
            owner,
        }
    }

    fn close(self) {
        self.parent.retire_row(0).expect("the row retires");
        self.execution
            .close_device(&self.device)
            .expect("the device closes");
        self.execution
            .destroy(&self.backend)
            .expect("the backend closes");
        self.owner.shutdown().expect("the session closes");
    }
}

fn yunet() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../model-runtime/tests/fixtures/models/face_detection_yunet_2023mar.onnx");
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The two activation roles preferred in `FP16` with the storage word `storage`.
fn plan(storage: u64) -> Vec<Role> {
    [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]
        .map(|which| Role::request(which, Role::PREFERRED, PLAN_FP16, [0, storage, 0, 0]))
        .to_vec()
}

/// What one load under `storage` left on a fresh account: the account before the load, the arena a seat the load answered,
/// the account while it was loaded, and the account after its release.
fn load_and_release(hosted: &Hosted, file: &[u8], storage: u64) -> [u64; 4] {
    let loan = hosted.parent.issue(0).expect("the source loan");
    let source = loan.current().expect("the operation");
    let account = Arc::new(GraphCharges::new(AMPLE));
    let mut session = GraphSession::open(
        &hosted.execution,
        &hosted.port,
        &hosted.device,
        ENVELOPE,
        "cpu",
        Arc::clone(&account),
    )
    .expect("a graph session");
    session.set_precision_plan(plan(storage));
    let before = account.charged();
    let graph = session
        .load_onnx(&source, file, Vec::new(), LOADED_SEATS, 1)
        .unwrap_or_else(|failure| panic!("the load: {:?}", failure.cause));
    assert!(
        graph
            .precision()
            .iter()
            .all(|answer| answer.honoured() && answer.parameters[1] == storage),
        "the storage word is answered as asked"
    );
    let arena = graph.arena_bytes_per_seat();
    let loaded = account.charged();
    assert_eq!(
        loaded,
        graph.charged(),
        "the account holds the load's charge"
    );
    session
        .release(&source, graph)
        .map_err(|(_, refusal)| refusal)
        .expect("released");
    drop(session);
    assert!(loan.settle().is_ok());
    [before, arena, loaded, account.charged()]
}

/// **A graph's account is charged the arena its plan answered, and its release refunds it**: under the storage word `1` the
/// fixture's plan answers half the begin's arena, the load charges the account its seats at that arena (the `f32`-stored load's
/// charge less the half of each seat), and the release takes the account back to zero, as it does for the `f32`-stored load.
///
/// **Mutation.** Charge the begin's arena where a plan answered one, or drop the arena from the plan's answer on its way to the
/// session: the half load's arena and charge equal the `f32` load's and a row below fails.
#[test]
fn a_graph_account_charges_the_arena_its_plan_answered_and_refunds_it() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour {
        graph_stores_half: true,
        ..Behaviour::conforming()
    });
    let file = yunet();
    let hosted = Hosted::open();
    let wide = FIXTURE_HALF_STORING_GRAPH_ARENA_BYTES;
    let [before, f32_arena, f32_loaded, f32_after] = load_and_release(&hosted, &file, 0);
    let [half_before, half_arena, half_loaded, half_after] = load_and_release(&hosted, &file, 1);
    hosted.close();
    fixture::configure(Behaviour::conforming());
    assert_eq!(
        (before, half_before),
        (0, 0),
        "a fresh account holds nothing"
    );
    assert_eq!(
        f32_arena, wide,
        "the f32-stored plan answers the begin's arena"
    );
    assert_eq!(
        half_arena,
        wide / 2,
        "the half-stored plan answers half of it"
    );
    assert!(f32_loaded > 0);
    assert_eq!(
        f32_loaded - half_loaded,
        u64::from(LOADED_SEATS) * (wide - wide / 2),
        "the half load is charged its seats at the half arena"
    );
    assert_eq!(
        (f32_after, half_after),
        (0, 0),
        "each release refunds its charge"
    );
}
