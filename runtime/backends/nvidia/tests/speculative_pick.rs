// =============================================================================
// File: speculative_pick.rs
// Description: The speculative pick kernel on a card (ABI 46, group 42): `speculative_pick_f32` against the one
//              definition, `SpeculativePickRepr::of_row`, bit for bit, and a row's pick the same alone and beside others.
//              Ignored by default (a GPU process); run with `--ignored`, one test at a time, on one card.
// Example: CUDA_VISIBLE_DEVICES=<card> cargo test -p tenta-backend-nvidia --test speculative_pick -- --ignored --test-threads=1
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

#[path = "support/pick_rows.rs"]
mod pick_rows;

use pick_rows::{Xorshift, parameter_sets, rows_of};
use tenta_backend_nvidia::driver::{Arg, Driver};
use tenta_backend_nvidia::emitter::kernels::sampled_pick::{
    PARAMS_BYTES, SAMPLED_RECORD_BYTES, launch_config, params_record, sampled_pick_f32,
};
use tenta_backend_nvidia::emitter::kernels::speculative_pick::{
    PROPOSAL_BYTES, proposal_record, speculative_pick_f32,
};
use tenta_backend_nvidia::kernel::Target;
use tenta_device::plugin::repr::{
    DraftProposalRepr, SPECULATIVE_KEPT, SPECULATIVE_RESIDUAL, SamplingParamsRepr,
    SpeculativePickRepr,
};

type Job = (u32, SamplingParamsRepr, DraftProposalRepr);

/// Proposals for `row`: a drafter near the target (its sixteen best, moved a little), one equal to it on them, and point masses on
/// the best, the second and a token far down.
fn proposals(
    row: &[f32],
    params: &SamplingParamsRepr,
    rng: &mut Xorshift,
) -> Vec<DraftProposalRepr> {
    let mut order: Vec<usize> = (0..row.len()).filter(|i| row[*i].is_finite()).collect();
    order.sort_by(|a, b| row[*b].total_cmp(&row[*a]).then(a.cmp(b)));
    let top: Vec<u32> = order.iter().take(16).map(|i| *i as u32).collect();
    let Some(best) = top.first() else {
        return vec![DraftProposalRepr::point(0)];
    };
    let exact: Vec<f32> = top.iter().map(|i| row[*i as usize]).collect();
    let moved: Vec<f32> = exact
        .iter()
        .map(|value| value + rng.unit() * 2.0 - 1.0)
        .collect();
    let mut list: Vec<DraftProposalRepr> = [&moved, &exact]
        .into_iter()
        .flat_map(|scores| (0..2).map(move |counter| (scores, counter)))
        .filter_map(|(scores, counter)| {
            DraftProposalRepr::drawn(&top, scores, &params.at_row(7 * counter))
        })
        .collect();
    let far = order[order.len() * 2 / 3] as u32;
    list.extend([*best, top[top.len() / 2], far].map(DraftProposalRepr::point));
    list
}

#[test]
#[ignore = "opens card 0 of CUDA_VISIBLE_DEVICES"]
fn the_speculative_pick_kernel_answers_of_row() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let target = match card.info().compute_capability {
        (12, 1) => Target::Sm121a,
        (8, 9) => Target::Sm89,
        _ => Target::Sm86,
    };
    let kernel = speculative_pick_f32(target).expect("kernel");
    let module = card.load_ptx(kernel.image.text()).expect("module loads");
    let pick = module.function(&kernel.descriptor.name).expect("entry");
    let plain = sampled_pick_f32(target).expect("kernel");
    let plain_module = card.load_ptx(plain.image.text()).expect("module loads");
    let drawn = plain_module
        .function(&plain.descriptor.name)
        .expect("entry");
    let mut rng = Xorshift(0x5eed_0bad_cafe_f00d);
    let (mut kept, mut residual, mut none) = (0, 0, 0);
    for width in [
        17_usize, 255, 256, 257, 1_000, 4_099, 65_537, 202_752, 262_144,
    ] {
        let rows = rows_of(width, &mut rng);
        let sets = parameter_sets(&mut rng);
        let flat: Vec<u8> = rows
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let logits = card.alloc(flat.len()).unwrap();
        logits.write(&flat).unwrap();
        let mut jobs: Vec<Job> = Vec::new();
        for (at, row) in rows.iter().enumerate() {
            for params in &sets {
                for proposal in proposals(row, params, &mut rng) {
                    if proposal_record(&proposal, params, width).is_some() {
                        jobs.push((at as u32, *params, proposal));
                    }
                }
            }
        }
        let launch = |jobs: &[Job], judged: bool| -> Vec<SpeculativePickRepr> {
            let params = card.alloc(jobs.len() * PARAMS_BYTES).unwrap();
            let records: Vec<u8> = jobs
                .iter()
                .flat_map(|job| params_record(&job.1, job.0))
                .collect();
            params.write(&records).unwrap();
            let proposals = card.alloc(jobs.len() * PROPOSAL_BYTES).unwrap();
            let records: Vec<u8> = jobs
                .iter()
                .flat_map(|job| proposal_record(&job.2, &job.1, width).expect("a judged proposal"))
                .collect();
            proposals.write(&records).unwrap();
            let out = card.alloc(jobs.len() * SAMPLED_RECORD_BYTES).unwrap();
            out.fill(0xee).unwrap();
            let config = launch_config(jobs.len() as u32).unwrap();
            let mut args = vec![Arg::Ptr(&logits), Arg::Ptr(&params)];
            args.extend(judged.then_some(Arg::Ptr(&proposals)));
            args.extend([Arg::Ptr(&out), Arg::U32(width as u32)]);
            let function = if judged { &pick } else { &drawn };
            function
                .launch(config.grid, config.block, 0, &args, None)
                .expect("launch");
            card.synchronize().expect("synchronize");
            let mut bytes = vec![0_u8; jobs.len() * SAMPLED_RECORD_BYTES];
            out.read(&mut bytes).unwrap();
            let words: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect();
            words
                .as_chunks::<4>()
                .0
                .iter()
                .map(
                    |[token, verdict, candidates, reserved]| SpeculativePickRepr {
                        token: *token,
                        verdict: *verdict,
                        candidates: *candidates,
                        reserved: *reserved,
                    },
                )
                .collect()
        };
        let got = launch(&jobs, true);
        for ((row, params, proposal), record) in jobs.iter().zip(&got) {
            let want = SpeculativePickRepr::of_row(&rows[*row as usize], params, Some(proposal));
            assert_eq!(
                *record, want,
                "width {width} row {row} under {params:?} judging {proposal:?}"
            );
            match want.verdict {
                SPECULATIVE_KEPT => kept += 1,
                SPECULATIVE_RESIDUAL => residual += 1,
                _ => none += 1,
            }
        }
        // a row's record alone is its record beside others
        for at in (0..jobs.len()).step_by(jobs.len() / 7 + 1) {
            assert_eq!(launch(&jobs[at..=at], true)[0], got[at], "job {at} alone");
        }
        // what a judged row costs beside a drawn one: eight rows of a model's shape a launch
        let eight: Vec<Job> = jobs
            .iter()
            .filter(|job| job.0 == 0)
            .copied()
            .take(8)
            .collect();
        let millis = |judged: bool| {
            let mut best = f64::MAX;
            for _ in 0..9 {
                let started = std::time::Instant::now();
                let _ = launch(&eight, judged);
                best = best.min(started.elapsed().as_secs_f64() * 1e3);
            }
            best
        };
        println!(
            "width {width}: {} picks equal; eight rows judged {:.2} ms, drawn {:.2} ms",
            jobs.len(),
            millis(true),
            millis(false)
        );
    }
    println!("{kept} kept, {residual} from the residual, {none} no token");
    assert!(
        kept > 100 && residual > 100 && none > 0,
        "{kept} {residual} {none}"
    );
}
