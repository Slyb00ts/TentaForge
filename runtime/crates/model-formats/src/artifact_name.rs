// =============================================================================
// File: artifact_name.rs
// Description: Validates relative artifact names shared by container readers.
// Example: validate_artifact_name("weights/part.npy")
// =============================================================================

pub(crate) fn validate_artifact_name(name: &str) -> Result<(), ()> {
    if name.is_empty()
        || name
            .bytes()
            .any(|byte| byte.is_ascii_control() || matches!(byte, b'\\' | b':'))
        || name
            .split('/')
            .any(|part| part.is_empty() || matches!(part, "." | ".."))
    {
        return Err(());
    }
    Ok(())
}
