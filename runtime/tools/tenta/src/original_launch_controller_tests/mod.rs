// =============================================================================
// File: mod.rs
// Description: The original launch manager's component tests, run inside the binary that holds the module.
// Example: cargo test -p tenta original_launch_controller_tests
// =============================================================================

mod census_interpretation;
mod installation_observations;
// These two read real kernel directories through the x86_64 launch profile's census, which other targets refuse by
// name (TF-P02-105).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod kernel_census_association;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod nested_executable_observations;
mod partition_controls;

/// One test's input directory under the temporary directory, removed with everything in it when
/// the test drops it.
pub(super) struct TestDirectory(std::path::PathBuf);

impl TestDirectory {
    pub(super) fn create(label: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tenta-manager-{label}-{}-{next}",
            std::process::id()
        ));
        std::fs::create_dir(&path).expect("create the test's input directory");
        Self(path)
    }
}

impl std::ops::Deref for TestDirectory {
    type Target = std::path::Path;

    fn deref(&self) -> &std::path::Path {
        &self.0
    }
}

impl AsRef<std::path::Path> for TestDirectory {
    fn as_ref(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Gives a file a test created to an ordinary owner when the test runs as root, so the premise
/// "these inputs are not root-installed" holds on every host, including a root container.
pub(super) fn ordinary_owner(path: &std::path::Path) {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(path).expect("the created test input");
    if metadata.uid() == 0 || metadata.gid() == 0 {
        std::os::unix::fs::chown(path, Some(65534), Some(65534))
            .expect("give the test input an ordinary owner");
    }
}
