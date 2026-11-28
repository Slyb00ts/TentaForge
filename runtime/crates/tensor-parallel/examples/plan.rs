// =============================================================================
// File: plan.rs
// Description: The planner as a dry run (ADR-0049 slice S24-11): reads one or more description
//              files (a topology, a model, a context target, optionally a declared composition),
//              concatenated, and prints the plan's lines or the refusal. Nothing is loaded.
// Example: cargo run -p tenta-tensor-parallel --example plan -- \
//              examples/topologies/four-by-eight.topology examples/models/qwen38-27b.model
// =============================================================================

use std::process::ExitCode;
use tenta_tensor_parallel::description::{parse_description, read_description};
use tenta_tensor_parallel::planner::{PlanInputs, plan, plan_declared};

fn main() -> ExitCode {
    let mut text = String::new();
    for path in std::env::args().skip(1) {
        match std::fs::File::open(&path).and_then(read_description) {
            Ok(read) => {
                text.push_str(&read);
                text.push('\n');
            }
            Err(error) => {
                eprintln!("plan: {path}: {error}");
                return ExitCode::FAILURE;
            }
        }
    }
    let described = match parse_description(&text) {
        Ok(described) => described,
        Err(error) => {
            eprintln!("plan: {error}");
            return ExitCode::FAILURE;
        }
    };
    let (Some(model), Some(context)) = (described.model, described.context) else {
        eprintln!("plan: a dry run needs a `model` line and a `context` line");
        return ExitCode::FAILURE;
    };
    let inputs = PlanInputs {
        topology: described.topology.topology,
        model,
        context,
        measured_passes: described.topology.measured_passes,
    };
    let planned = match &described.declared {
        Some(declared) => plan_declared(&inputs, declared),
        None => plan(&inputs),
    };
    match planned {
        Ok(planned) => {
            for line in planned.lines {
                println!("tenta plan {line}");
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("plan: refused: {error}");
            ExitCode::FAILURE
        }
    }
}
