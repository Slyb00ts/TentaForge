// =============================================================================
// File: device_ledger_check.rs
// Description: Card check of the card's one byte budget over several workspaces (the memory plan's A12): two growable
//              buffers charged to two accounts of the card's ledger share one P, the busy one takes the idle one's
//              unmapped room, the budget (not the card) refuses past P, and an unmap gives the bytes to the other.
// Example: cargo run --release -p tenta-backend-nvidia --example device_ledger_check
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;
    use tenta_backend_nvidia::driver::Driver;

    let driver = Driver::load()?;
    let card = driver.open(0)?;
    // one extent a unit (16 granules): a map makes one allocation a run and an unmap gives back the runs wholly inside its
    // range
    let granule = card.growable_granule()? * 16;
    let p = 8 * granule as u64;
    let ledger = card.ledger();
    let idle_account = Arc::new(ledger.account(p, granule as u64)?);
    let busy_account = Arc::new(ledger.account(p, granule as u64)?);
    let mut failures = 0;
    let mut check = |name: &str, ok: bool| {
        println!("{} {name}", if ok { "ok  " } else { "FAIL" });
        if !ok {
            failures += 1;
        }
    };
    check(
        "another P on the card's ledger is refused by name",
        ledger
            .account(p - granule as u64, granule as u64)
            .is_err_and(|mismatch| mismatch.to_string().contains("one P a device")),
    );
    let mut idle = card.reserve_growable(64 * granule, granule)?;
    let mut busy = card.reserve_growable(64 * granule, granule)?;
    idle.attach_account(Arc::clone(&idle_account))?;
    busy.attach_account(Arc::clone(&busy_account))?;
    idle.map(0, 2 * granule)?;
    check(
        "the idle workspace holds 2 granules",
        idle_account.own_mapped() == 2 * granule as u64,
    );
    check(
        "the busy workspace may reach everything the idle one has not mapped",
        busy_account.reach() == 6 * granule as u64,
    );
    busy.map(0, 6 * granule)?;
    check(
        "the busy workspace maps the idle one's room (6 granules)",
        busy.mapped_bytes() == 6 * granule && busy_account.device_mapped() == p,
    );
    let refused = busy.map(6 * granule, granule);
    check(
        "the budget, not the card, refuses past P, nothing mapped",
        refused.is_err_and(|error| error.is_budget_short()) && busy.mapped_bytes() == 6 * granule,
    );
    let freed = busy.unmap(0, 4 * granule)?;
    check(
        "an unmap gives the bytes back to the device's budget",
        freed == 4 * granule && idle_account.reach() == 2 * granule as u64 + 4 * granule as u64,
    );
    idle.map(2 * granule, 4 * granule)?;
    check(
        "the idle workspace takes them when it wakes",
        idle.mapped_bytes() == 6 * granule && idle_account.device_mapped() == p,
    );
    drop(busy);
    drop(busy_account);
    check(
        "the ledger gives back what a dropped account held",
        idle_account.device_mapped() == 6 * granule as u64,
    );
    drop(idle);
    drop(idle_account);
    // a map's rollback gives back exactly the runs it made, one starting in the granule below an unaligned range included
    let mut rolled = card.reserve_growable(8 * granule, granule)?;
    rolled.map(0, granule)?;
    let before = rolled.mapped_bytes();
    rolled.map(granule + granule / 2 + 1, granule)?;
    let grown = rolled.mapped_bytes() > before;
    let freed = rolled.undo_last_map()?;
    check(
        "a map's rollback gives back the runs it made and nothing else",
        grown && freed > 0 && rolled.mapped_bytes() == before && rolled.undo_last_map()? == 0,
    );
    drop(rolled);
    if failures > 0 {
        return Err(format!("{failures} checks failed").into());
    }
    println!("device ledger check passed");
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {
    println!("the device ledger check needs a CUDA card on Linux or Windows");
}
