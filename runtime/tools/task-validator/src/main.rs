// =============================================================================
// File: main.rs
// Description: Entry point for the project-documentation consistency validator.
// Example: task-validator --root .
// =============================================================================

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    match parse_root().and_then(|root| task_validator::validate_repository(&root)) {
        Ok(errors) if errors.is_empty() => {
            println!("Documentation is consistent.");
            ExitCode::SUCCESS
        }
        Ok(errors) => {
            for error in &errors {
                println!("{error}");
            }
            println!("Found {} errors.", errors.len());
            ExitCode::from(1)
        }
        Err(error) => {
            eprintln!("Startup error: {error}");
            ExitCode::from(2)
        }
    }
}

fn parse_root() -> Result<PathBuf, task_validator::ValidatorError> {
    let mut arguments = env::args().skip(1);
    let mut root = None;

    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--root" => {
                let value = arguments.next().ok_or_else(|| {
                    task_validator::ValidatorError::Usage("--root requires a path".to_string())
                })?;
                root = Some(PathBuf::from(value));
            }
            "--help" | "-h" => {
                return Err(task_validator::ValidatorError::Usage(
                    "usage: task-validator [--root PATH]".to_string(),
                ));
            }
            _ => {
                return Err(task_validator::ValidatorError::Usage(format!(
                    "unknown argument: {argument}"
                )));
            }
        }
    }

    env::current_dir()
        .map(|current| root.unwrap_or(current))
        .map_err(task_validator::ValidatorError::Io)
}
