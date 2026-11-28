// =============================================================================
// File: pricing_tests.rs
// Description: Host tests of the shared working-set pricing (ADR-0069 step 7): AMD's own vector for its counting priced the same (allocations, the page-rounded bytes, the granule-charged budget, code with the tables and the pass's scratch), every part in its own field adding to the budget, the figures outside the budget carried as given, an engine's buffers less its tables only where each table is its own allocation, a seat's records with and without its verify, a figure past sixty-four bits refused, and the trait's working set the parts priced.
// Example: cargo test -p tenta-pool-runtime pricing
// =============================================================================

use crate::pricing::*;

/// AMD's charge: a 4 KiB page, a 2 MiB granule.
const AMD: AllocationCharge = AllocationCharge {
    page: 4_096,
    granule: 2 << 20,
};

/// **AMD's own vector for its counting** (`placement::the_reported_charge_is_the_charge_the_fits_read`: a runner of 3
/// MiB, an engine of 1, 4,096, 4,097 and 2 MiB bytes whose 4,097 is its table) prices to the same answer: five
/// allocations, each page-rounded in `bytes`, each granule-charged in `budgeted`, the runner and the table code, the rest
/// the pass's scratch.
///
/// **Mutation (run).** Price the tables as scratch, or sum `bytes` at the granule: a figure moves.
#[test]
fn amds_counting_vector_prices_the_same() {
    let engine = [1, 4_096, 4_097, 2 << 20];
    let parts = WorkingParts {
        code: vec![3 << 20],
        tables: vec![4_097],
        pass_scratch: without(&engine, &[4_097]).expect("the table is the engine's"),
        ..WorkingParts::default()
    };
    let working = price(&parts, AMD).expect("priced");
    assert_eq!(working.allocations, 5);
    assert_eq!(working.bytes, (3 << 20) + 4_096 + 4_096 + 8_192 + (2 << 20));
    assert_eq!(working.budgeted, 4 * (2 << 20) + (4 << 20));
    assert_eq!(
        (working.code_bytes, working.pass_scratch_bytes),
        ((4 << 20) + (2 << 20), 3 * (2 << 20)),
    );
    assert_eq!(working.attributed_bytes(), working.budgeted);
}

/// **Every part is its own field and the parts are the budget**: graphs and exchange charged into their own fields,
/// the figures outside the budget carried as given.
///
/// **Mutation (by reading).** Leave the exchange out of `budgeted`: the attribution fails.
#[test]
fn every_part_is_its_own_field_and_the_parts_are_the_budget() {
    let parts = WorkingParts {
        code: vec![1],
        graphs: vec![3 << 20],
        exchange: vec![5_000],
        weights_prepared: 7,
        host_held: 11,
        host_resident_weights: 13,
        device_weights: 17,
        ..WorkingParts::default()
    };
    let working = price(&parts, AMD).expect("priced");
    assert_eq!(working.graph_bytes, 4 << 20);
    assert_eq!(working.exchange_bytes, 2 << 20);
    assert_eq!(working.code_bytes, 2 << 20);
    assert_eq!(working.budgeted, 8 << 20);
    assert_eq!(working.attributed_bytes(), working.budgeted);
    assert_eq!(working.bytes, 4_096 + (3 << 20) + 8_192);
    assert_eq!(
        (
            working.weights_prepared_bytes,
            working.host_held_bytes,
            working.host_resident_weight_bytes,
            working.device_weight_bytes,
        ),
        (7, 11, 13, 17)
    );
    assert_eq!(
        price(&WorkingParts::default(), AMD)
            .expect("empty")
            .budgeted,
        0
    );
}

/// **An engine's buffers less its tables only where each table is its own allocation** (the coordinator's condition
/// of 2026-11-22: a charged difference and two lists agree only then): a table taken once per entry, a table that is no
/// allocation of the list refused.
#[test]
fn tables_leave_the_engine_list_only_as_its_own_allocations() {
    assert_eq!(without(&[5, 7, 5, 9], &[5, 9]), Some(vec![7, 5]));
    assert_eq!(without(&[5, 7], &[5, 5]), None, "a table counted twice");
    assert_eq!(
        without(&[5, 7], &[6]),
        None,
        "a share of another allocation"
    );
    assert_eq!(without(&[5], &[]), Some(vec![5]));
}

/// **A seat's records with and without its verify.**
#[test]
fn a_seats_records_are_its_state_and_its_verify_where_it_verifies() {
    let records = SeatRecords {
        state: 157_286_400,
        verify: 157_286_400,
    };
    assert_eq!(records.of(false), 157_286_400);
    assert_eq!(records.of(true), 2 * 157_286_400);
}

/// **A figure past sixty-four bits is refused**, never wrapped.
#[test]
fn a_working_set_past_sixty_four_bits_is_refused() {
    let parts = WorkingParts {
        pass_scratch: vec![u64::MAX - 1],
        ..WorkingParts::default()
    };
    assert_eq!(price(&parts, AMD), Err(PricedPastSixtyFourBits));
    let parts = WorkingParts {
        code: vec![u64::MAX / 2],
        tables: vec![u64::MAX / 2],
        ..WorkingParts::default()
    };
    assert_eq!(price(&parts, AMD), Err(PricedPastSixtyFourBits));
}

/// A backend of one allocation a seat.
struct Scripted;

#[derive(Debug, PartialEq, Eq)]
enum Refused {
    Past,
    Shape,
}

impl From<PricedPastSixtyFourBits> for Refused {
    fn from(_: PricedPastSixtyFourBits) -> Self {
        Self::Past
    }
}

impl Pricing for Scripted {
    type Shape = u64;
    type Query = u64;
    type Error = Refused;

    fn charge(&self) -> AllocationCharge {
        AMD
    }

    fn parts(&self, shape: &u64, seats: &u64) -> Result<WorkingParts, Refused> {
        if *shape == 0 {
            return Err(Refused::Shape);
        }
        Ok(WorkingParts {
            code: vec![*shape],
            pass_scratch: vec![*shape; *seats as usize],
            ..WorkingParts::default()
        })
    }

    fn seat_records(&self, shape: &u64) -> Option<SeatRecords> {
        Some(SeatRecords {
            state: *shape,
            verify: 0,
        })
    }
}

/// **The trait's working set is its parts priced under its charge**, a refused shape the backend's own refusal.
#[test]
fn the_traits_working_set_is_its_parts_priced() {
    let working = Scripted.working_set(&1, &3).expect("priced");
    assert_eq!(working.allocations, 4);
    assert_eq!(working.budgeted, 4 * (2 << 20));
    assert_eq!(Scripted.working_set(&0, &3), Err(Refused::Shape));
    assert_eq!(
        Scripted.seat_records(&5).map(|records| records.of(true)),
        Some(5)
    );
}

/// **A backend's unattributed allocations and its stated count** (the CPU's, the coordinator's ruling of 2026-11-22):
/// the unattributed entries counted in `bytes` and `budgeted` and in no part, the stated count answered in place of
/// the entries'.
///
/// **Mutation (by reading).** Leave the unattributed out of `budgeted`, or answer the entries' count: a figure moves.
#[test]
fn unattributed_allocations_and_a_stated_count_are_the_backends() {
    let one = AllocationCharge {
        page: 1,
        granule: 1,
    };
    let parts = WorkingParts {
        pass_scratch: vec![10; 3],
        unattributed: vec![7; 3],
        allocations: Some(36),
        ..WorkingParts::default()
    };
    let working = price(&parts, one).expect("priced");
    assert_eq!(working.allocations, 36);
    assert_eq!((working.bytes, working.budgeted), (51, 51));
    assert_eq!(working.pass_scratch_bytes, 30);
    assert_eq!(
        working.attributed_bytes(),
        30,
        "the states stand in no part"
    );
    let counted = price(
        &WorkingParts {
            allocations: None,
            ..parts
        },
        one,
    )
    .expect("priced");
    assert_eq!(counted.allocations, 6, "one an entry");
}
