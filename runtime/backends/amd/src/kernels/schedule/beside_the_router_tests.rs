//! The order `beside_the_router` gives the shared expert's chain and the routed block. A file of its own: the
//! builders test reads `schedule.rs` for the programs it dispatches, and a test's plan is not a dispatch.

use super::{Dispatch, Program, beside_the_router};

fn step(program: Program, barrier: bool) -> Dispatch {
    Dispatch {
        program,
        barrier,
        workgroups: 1,
        arguments: Vec::new(),
    }
}

/// **The shared gate waits for the route on both shapes the router plans**: with the sort and without it (a one-row
/// pass's route writes its sort). The gate reads the shared logit the route writes, so a plan with the route after
/// it would gate with the last layer's logit; the routed block's step past the opening rides beside the gate and the
/// step after it waits.
///
/// Several rows' activation is converted into the down product's tile after it (`PrefillHalf`): the conversion waits
/// for the activation, takes nothing beside it, and every other step keeps its partner.
#[test]
fn the_shared_gate_follows_the_route_with_and_without_the_sort() {
    for (sorts, converts) in [(true, false), (false, false), (true, true), (false, true)] {
        let mut shared = vec![
            step(Program::Q8GemmF16T1, true),
            step(Program::Q8GemmF16T1, false),
            step(Program::StreamOps, true),
            step(Program::Q8GemmF16T1, true),
            step(Program::SiluHalf, true),
        ];
        if converts {
            shared.insert(3, step(Program::PrefillHalf, true));
        }
        let mut routed = vec![
            step(Program::MoeRoutePartialsE256, true),
            step(Program::MoeRouteE256Shared, true),
        ];
        if sorts {
            routed.push(step(Program::MoeGroupE256, true));
        }
        routed.push(step(Program::Q4GemmF16ExpertsGluT1, true));
        routed.push(step(Program::Q4GemmF16ExpertsT1, true));
        let plan = beside_the_router(shared, routed);
        let programs: Vec<Program> = plan.iter().map(|dispatch| dispatch.program).collect();
        let at = |program: Program| {
            programs
                .iter()
                .position(|p| *p == program)
                .expect("in the plan")
        };
        let gate = at(Program::SiluHalf);
        assert!(at(Program::MoeRouteE256Shared) < gate, "{programs:?}");
        assert!(plan[gate].barrier, "{programs:?}");
        assert_eq!(
            plan[gate + 1].program,
            Program::Q4GemmF16ExpertsGluT1,
            "{programs:?}"
        );
        assert!(!plan[gate + 1].barrier, "{programs:?}");
        assert!(plan[gate + 2].barrier, "{programs:?}");
        if converts {
            let conversion = at(Program::PrefillHalf);
            assert_eq!(
                plan[conversion - 1].program,
                Program::MoeRouteE256Shared,
                "{programs:?}"
            );
            assert!(
                plan[conversion].barrier && plan[conversion + 1].barrier,
                "{programs:?}"
            );
            if sorts {
                assert_eq!(
                    plan[conversion + 2].program,
                    Program::MoeGroupE256,
                    "{programs:?}"
                );
            }
        }
        assert_eq!(
            plan.len(),
            if sorts { 10 } else { 9 } + usize::from(converts)
        );
    }
}
