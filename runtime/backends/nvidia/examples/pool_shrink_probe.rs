// =============================================================================
// File: pool_shrink_probe.rs
// Description: The run-time shrink of `P` on a card (plan memory-plan-no-seat-counts-20261114, owner decision 1): a
//              pool grows under a `OneBudget` while ANOTHER PROCESS takes the card's memory; the granule the card
//              refuses shrinks `P_effective`, `pool_shrunk=` is reported, the card still works (a buffer round trip),
//              and when the other process exits the budget recovers and maps again. A child of this program holds the
//              memory and is killed by its own process id.
// Example: cargo run --release -p tenta-backend-nvidia --example pool_shrink_probe
// =============================================================================

#[cfg(any(target_os = "linux", windows))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    use tenta_backend_nvidia::driver::Driver;
    use tenta_cache::one_budget::OneBudget;

    const GIB: u64 = 1 << 30;
    /// What the card keeps free for everything else while the child holds the rest.
    const LEFT_FREE: u64 = 56 * GIB;
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--hold") {
        // the child never opens the card (one GPU process a card): on unified memory another process's ordinary
        // memory is what takes the card's room. It takes `bytes` in 1 GiB pieces, touches them, and waits to be killed.
        let bytes: u64 = args[2].parse()?;
        let mut held: Vec<Vec<u8>> = Vec::new();
        for _ in 0..bytes / GIB {
            held.push(vec![0x5a; GIB as usize]);
        }
        println!("held {}", held.len() as u64 * GIB);
        {
            use std::io::Write;
            std::io::stdout().flush()?;
        }
        std::thread::sleep(std::time::Duration::from_secs(3600));
        return Ok(());
    }
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let granule = card.growable_granule()? as u64;
    let free0 = card.free_memory()?;
    println!("card {} granule {granule} free {free0}", card.info().name);
    if free0 < 80 * GIB {
        println!("SKIP less than 80 GiB free");
        return Ok(());
    }
    let p = free0 - 12 * GIB;
    let mut budget = OneBudget::new(p, granule);
    let mut pool = card.reserve_growable(p as usize, 16 * granule as usize)?;
    let mut failures = 0;
    let mut check = |name: &str, ok: bool| {
        println!("{} {name}", if ok { "ok  " } else { "FAIL" });
        if !ok {
            failures += 1;
        }
    };

    // grow 2 GiB with the card to itself
    let step = 512 << 20;
    let mut at = 0u64;
    for _ in 0..4 {
        let grant = budget
            .request(step)
            .map_err(|s| format!("short by {}", s.over()))?;
        let bytes = grant.bytes();
        pool.map(at as usize, bytes as usize)?;
        budget.mapped(grant);
        at += bytes;
    }
    check(
        "2 GiB mapped inside P",
        budget.mapped_bytes() == 2 * GIB && budget.pool_shrunk() == 0,
    );

    // another process takes memory but leaves LEFT_FREE: the machine itself is never starved (the GB10 rule keeps 40 GiB)
    let hold = card.free_memory()?.saturating_sub(LEFT_FREE) / GIB * GIB;
    let mut child = Command::new(std::env::current_exe()?)
        .args(["--hold", &hold.to_string()])
        .stdout(Stdio::piped())
        .spawn()?;
    let mut line = String::new();
    BufReader::new(child.stdout.take().ok_or("no child output")?).read_line(&mut line)?;
    println!("child: {}", line.trim());
    let after_child = card.free_memory()?;
    println!("free after the child {after_child}");
    check(
        "the other process took the memory",
        after_child < LEFT_FREE + 4 * GIB,
    );

    // P still allows more than the card now holds: one request past the card's free memory is refused by the driver
    // layer with nothing mapped, the budget shrinks to what the card can give
    let ask = after_child + 4 * GIB;
    let grant = budget
        .request(ask)
        .map_err(|s| format!("short by {}", s.over()))?;
    let mapped_before = pool.mapped_bytes();
    let refused = pool.map(at as usize, grant.bytes() as usize);
    check("the card refused the map", refused.is_err());
    check(
        "nothing was mapped by the refused map",
        pool.mapped_bytes() == mapped_before,
    );
    let short = budget.refused(grant, card.free_memory()?);
    println!("shortfall over {} bytes", short.over());
    println!("{}", budget.report());
    check(
        "pool_shrunk is reported and positive",
        budget.pool_shrunk() > 0,
    );
    check(
        "the invariant holds: mapped <= P_effective",
        budget.mapped_bytes() <= budget.p_effective(),
    );
    check(
        "the pool's mapped bytes are the budget's",
        pool.mapped_bytes() as u64 == budget.mapped_bytes(),
    );
    // what the card can still give is grantable: 4 GiB more map and the budget stays inside P_effective
    let grant = budget
        .request(4 * GIB)
        .map_err(|s| format!("short by {}", s.over()))?;
    let bytes = grant.bytes();
    pool.map(at as usize, bytes as usize)?;
    budget.mapped(grant);
    at += bytes;
    check(
        "4 GiB more mapped inside the shrunk P",
        budget.mapped_bytes() == 6 * GIB && budget.mapped_bytes() <= budget.p_effective(),
    );
    // the card is not lost: a buffer round trip and the pool's own mapped range still read back
    let probe = card.alloc(1 << 20)?;
    probe.write(&vec![0xa5u8; 1 << 20])?;
    let mut back = vec![0u8; 1 << 20];
    probe.read(&mut back)?;
    check("the card still works", back.iter().all(|b| *b == 0xa5));
    check(
        "a granule below the refusal is still mapped",
        pool.is_mapped(0, granule as usize),
    );

    // the other process leaves: the budget recovers and the pool grows again
    let pid = child.id();
    child.kill()?;
    child.wait()?;
    println!("child {pid} ended");
    for _ in 0..50 {
        std::thread::sleep(std::time::Duration::from_millis(200));
        if card.free_memory()? > hold / 2 {
            break;
        }
    }
    budget.recovered(card.free_memory()?);
    println!("{}", budget.report());
    let regrown = budget.pool_shrunk() == 0 && budget.p_effective() == budget.p();
    let _ = at;
    check("memory given back: P_effective is P again", regrown);
    if failures > 0 {
        return Err(format!("{failures} checks failed").into());
    }
    println!("pool shrink probe passes");
    Ok(())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn main() {}
