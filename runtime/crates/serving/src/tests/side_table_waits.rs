// =============================================================================
// File: tests/side_table_waits.rs
// Description: A long prompt whose model's side table is on its way into memory is put off before it is seated, holds
//              no seat and no block beside the short calls served meanwhile, and answers as ever once the table came.
// Example: cargo test -p tenta-serving side_table_waits
// =============================================================================

use super::{ConcurrentWorld, SCRIPT_END_OF_SEQUENCE, ScriptedSteps, credential, long_generation};
use crate::error::ServingRefusal;
use crate::fixture::MODEL;
use crate::ports::PromptTurn;
use crate::request::ServingRequest;

/// **A long prompt waits for its model's side table in the queue, a short call passes it**: put off it holds no block and
/// no seat, the short call is served whole, and once the table came the long one is seated and answers what it answers
/// without a table on its way. Only where the caller said that its queue asks again.
///
/// **Mutation.** The question asked behind the promise: the blocks the put-off prompt took are still held. The caller's
/// word not asked for: the first prompt is refused to a caller that cannot wait.
#[test]
fn a_long_prompt_waits_for_the_side_table_and_a_short_call_passes_it() {
    let script = vec![1, 2, 3, 4, SCRIPT_END_OF_SEQUENCE];
    let world = || {
        let steps = ScriptedSteps::new(Vec::new())
            .holding(vec![script.clone(); 2])
            .sharing_blocks();
        ConcurrentWorld::over(steps).expect("a world")
    };
    let answer = |world: &mut ConcurrentWorld| {
        for _ in 0..1_000 {
            world.advance().expect("a turn");
            if let Some(answer) = world.serving.take_answers().pop() {
                return answer;
            }
        }
        panic!("no answer");
    };
    let mut plain = world();
    plain.steps.borrow_mut().table_coming_past = Some(100);
    // (a one-shot command's caller, which has no queue to wait in, writes the prompt)
    plain.seat(&long_generation()).expect("seated");
    let expected = answer(&mut plain);

    let mut world = world();
    world.steps.borrow_mut().table_coming_past = Some(100);
    world.runtime.put_prompts_off_for_the_side_table();
    let refused = world.seat(&long_generation());
    let Err(refusal @ ServingRefusal::SideTableComing { positions }) = refused else {
        panic!("it waits: {refused:?}");
    };
    assert_eq!(positions, expected.prompt_tokens());
    assert_eq!(refusal.retry_after_seconds(), Some(1));
    assert_eq!(
        world.serving.in_flight() + world.steps.borrow().pool_used(),
        0,
        "it holds nothing"
    );
    let short =
        ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", "Witaj")]);
    world.seat(&short).expect("a short call passes it");
    answer(&mut world);
    assert!(world.runtime.side_table_coming());
    world.steps.borrow_mut().table_coming_past = None;
    assert!(!world.runtime.side_table_coming());
    world.seat(&long_generation()).expect("the table came");
    let answered = answer(&mut world);
    assert_eq!(answered.text(), expected.text());
}
