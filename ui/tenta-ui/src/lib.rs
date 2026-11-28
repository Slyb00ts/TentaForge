//! Standalone web UI for the TentaForge engine. The engine is reached over HTTP only; this crate
//! never links it and the engine never knows the UI exists.

#[cfg(target_os = "macos")]
pub mod apple;
pub mod artifacts;
pub mod downloads;
pub mod engine;
pub mod gguf;
pub mod gpu;
pub mod http;
pub mod metrics;
pub mod models;
pub mod server;
pub mod store;
pub mod supervisor;
pub mod tools;
