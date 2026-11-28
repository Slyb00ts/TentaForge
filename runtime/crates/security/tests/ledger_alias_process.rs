// =============================================================================
// File: ledger_alias_process.rs
// Description: The cross-process authority ledger owner check, in its own test binary.
// Example: cargo test -p tenta-security --test ledger_alias_process
// =============================================================================

//! This test re-executes its own binary. Spawning a process copies the parent's descriptor table
//! until `exec`, so a child spawned from the library test binary briefly shared the `flock` of
//! whatever ledger a parallel test had just dropped, and that test's reopen was refused as
//! "already owned" (3 of 30 runs). A separate binary has no parallel ledger tests to leak.

#![cfg(unix)]

use std::path::PathBuf;
use tenta_security::authority::AuthorizationStateMachine;
use tenta_security::journal::FileAuthorityLedger;

#[test]
fn ledger_aliases_are_refused_while_the_original_owner_is_live() {
    let path = std::env::var_os("TENTA_AUTHORITY_ALIAS_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!(
                "tenta-security-alias-owner-{}.journal",
                std::process::id()
            ))
        });
    let symlink = path.with_extension("symlink");
    let hardlink = path.with_extension("hardlink");
    if std::env::var_os("TENTA_AUTHORITY_ALIAS_CHILD").is_some() {
        assert!(
            AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path))).is_err()
        );
        return;
    }
    let owner = AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&path)))
        .expect("the original owner");
    let status = std::process::Command::new(std::env::current_exe().expect("the test binary"))
        .arg("--exact")
        .arg("ledger_aliases_are_refused_while_the_original_owner_is_live")
        .arg("--nocapture")
        .env("TENTA_AUTHORITY_ALIAS_CHILD", "1")
        .env("TENTA_AUTHORITY_ALIAS_PATH", &path)
        .status()
        .expect("the cross-process owner check");
    assert!(
        status.success(),
        "a second process acquired the live ledger"
    );
    std::os::unix::fs::symlink(&path, &symlink).expect("a symlink alias");
    assert!(
        AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&symlink))).is_err(),
        "a symlink alias acquired the live ledger"
    );
    std::fs::hard_link(&path, &hardlink).expect("a hard-link alias");
    assert!(
        AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&hardlink))).is_err(),
        "a hard-link alias acquired the live ledger"
    );
    drop(owner);
    let _ignored = std::fs::remove_file(&path);
    let _ignored = std::fs::remove_file(&symlink);
    let _ignored = std::fs::remove_file(&hardlink);
    let header = path.with_file_name(format!(
        "{}.authority-header",
        path.file_name()
            .expect("a ledger filename")
            .to_string_lossy()
    ));
    let _ignored = std::fs::remove_file(header);
}
