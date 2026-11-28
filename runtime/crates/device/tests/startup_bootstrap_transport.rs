// =============================================================================
// File: startup_bootstrap_transport.rs
// Description: Runs isolated kernel bootstrap custody controls without financial issuer fixtures.
// Example: cargo test -p tenta-device --test startup_bootstrap_transport -- --test-threads=1.
// =============================================================================

#![cfg(all(feature = "fixture", target_os = "linux", target_arch = "x86_64"))]

use tenta_device::plugin::fixture::bootstrap_transport;

#[test]
fn complete_seqpacket_retains_original_bytes() {
    bootstrap_transport::complete_packet();
}

#[test]
fn empty_seqpacket_retains_actual_eagain() {
    bootstrap_transport::empty_socket_keeps_actual_io();
}

#[test]
fn truncated_seqpacket_retains_actual_prefix() {
    bootstrap_transport::truncated_packet_keeps_initialized_prefix();
}

#[test]
fn three_scm_rights_retain_resource_identity() {
    bootstrap_transport::three_rights_keep_actual_resource_identity();
}

#[test]
fn fourth_scm_right_survives_refusal_until_owner_drop() {
    bootstrap_transport::fourth_right_survives_refusal_until_whole_reply_drop();
}

#[test]
fn hello_grammar_refuses_mutants_and_keeps_received_owners() {
    bootstrap_transport::hello_observations_keep_raw_owners_without_granting_authority();
}

#[test]
fn namespace_type_is_observed_from_actual_retained_kernel_handle() {
    bootstrap_transport::namespace_kind_observation_uses_actual_kernel_handles();
}
