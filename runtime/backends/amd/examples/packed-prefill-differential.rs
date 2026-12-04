// =============================================================================
// File: packed-prefill-differential.rs
// Description: Holds the mixed engine's packed prompt pass (TF-P02-100, ADR-0058) to its chunks'
//              own passes, on one card and on the tensor-parallel pair: prompts of several lengths
//              are prefilled chunk by chunk alone, then again with the narrower chunks of each
//              round packed into one pass, and every deciding row and every row of a greedy
//              continuation after it is compared bit for bit. Each round is priced both ways.
// Example: PP_MODE=single \
//              cargo run --release -p tenta-backend-amd --features amd,conformance \
//              --example packed-prefill-differential -- MODEL.gguf PROMPT.txt
// =============================================================================

//! A development example; no production path reaches it. `PP_LENGTHS` (default
//! `17,40,64,100,128,200,255,300,400,513,620,700`) are the prompts' token counts, `PP_FOLLOW`
//! (default 8) the teacher-forced steps after each prompt, `PP_MODE` `single` (default), `tensor` or
//! `both`. The packing rule is the backend's own (`plugin::resident::packed_groups_of`'s, copied
//! here as the example cannot reach a crate-private function): the chunks of two to fewer than one
//! pass of tokens, first fit into passes by their own widths. Exit status 1 on any differing bit.

use std::error::Error;
use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::Instant;
use tenta_backend_amd::discovery::Device;
use tenta_backend_amd::kernels::chunk::{
    CacheExtent, KvPoolSize, NativePrefillEngine, Seat, TensorMeeting, TensorPeer, WeightsOnCard,
};
use tenta_backend_amd::kernels::plan;
use tenta_backend_amd::kernels::schedule::ScheduleEngine;
use tenta_backend_amd::submit::NativeContext;
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ResidentMetadata, ResidentMetadataContext,
    lookup_resident_profile, write_resident_tensor,
};
use tenta_serving::model::AdmittedModel;
use tenta_serving::ports::{PromptEncoder, PromptText};
use tenta_serving::producer::ManifestProducer;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The two engines this example holds to the lone road (the dense one on one card only).
enum Engine {
    Mixed(Box<ScheduleEngine>),
    Dense(Box<NativePrefillEngine>),
}

impl Engine {
    fn mixed(&mut self) -> Result<&mut ScheduleEngine> {
        match self {
            Self::Mixed(engine) => Ok(engine),
            Self::Dense(_) => Err("a tensor pair of the dense engine is not run here".into()),
        }
    }
    fn chunk(&self) -> usize {
        match self {
            Self::Mixed(engine) => engine.model_precision().pass,
            Self::Dense(_) => 256,
        }
    }
    fn pass(&self) -> usize {
        match self {
            Self::Mixed(engine) => engine.packed_rows(),
            Self::Dense(_) => 256,
        }
    }
    fn split(&self) -> Option<usize> {
        match self {
            Self::Mixed(engine) => engine.packing_split(),
            Self::Dense(_) => None,
        }
    }
    fn floor(&self) -> usize {
        match self {
            Self::Mixed(_) => 16,
            Self::Dense(_) => 128,
        }
    }
    fn packs(&self) -> bool {
        match self {
            Self::Mixed(engine) => engine.packs_prompts(),
            Self::Dense(engine) => engine.packs_prompts(),
        }
    }
    fn why(&self) -> &'static str {
        match self {
            Self::Mixed(engine) => engine.prompt_packing_refusal().unwrap_or("-"),
            Self::Dense(_) => "-",
        }
    }
    fn vocabulary(&self) -> usize {
        match self {
            Self::Mixed(engine) => engine.vocabulary(),
            Self::Dense(engine) => engine.vocabulary(),
        }
    }
    fn reset(&mut self, seat: Seat, context: usize) -> Result<()> {
        let short = match self {
            Self::Mixed(engine) => {
                engine.truncate_sequence(seat, 0)?;
                engine.reserve_sequence(seat, context)?
            }
            Self::Dense(engine) => {
                engine.truncate_sequence(seat, 0)?;
                engine.reserve_sequence(seat, context)?
            }
        };
        if short.is_some() {
            return Err("a seat could not be reserved".into());
        }
        Ok(())
    }
    fn packed(
        &mut self,
        planned: &[(Seat, &[u32], usize, bool)],
        rows: &mut [&mut [f32]],
    ) -> Result<()> {
        match self {
            Self::Mixed(engine) => engine.prefill_packed(planned, rows)?,
            Self::Dense(engine) => engine.prefill_packed(planned, rows)?,
        };
        Ok(())
    }
    fn alone(
        &mut self,
        seat: Seat,
        tokens: &[u32],
        base: usize,
        decides: bool,
    ) -> Result<Option<Vec<f32>>> {
        Ok(match self {
            Self::Mixed(engine) => {
                engine.select_seat(seat)?;
                engine.prefill_span(tokens, base, decides)?.0
            }
            Self::Dense(engine) => {
                engine.set_sequence(seat)?;
                engine.prefill_span(tokens, base, decides)?.0
            }
        })
    }
    fn step(&mut self, seat: Seat, token: u32, position: usize, into: &mut [f32]) -> Result<()> {
        match self {
            Self::Mixed(engine) => {
                engine.select_seat(seat)?;
                engine.decode_logits_into(token, position, into)?;
            }
            Self::Dense(engine) => {
                engine.set_sequence(seat)?;
                engine.decode_step_logits_into(token, u32::try_from(position)?, into)?;
            }
        }
        Ok(())
    }
}

fn open_on(
    path: &std::path::Path,
    seats: usize,
    context: usize,
    pair: Option<(NativeContext, usize)>,
) -> Result<(std::rc::Rc<AdmittedModel>, Engine)> {
    let mut original = tenta_serving::producer::OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Declared,
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::AMD_REALIZATION_ID,
            tenta_serving::producer::WeightBridges::NONE,
        ),
    );
    if !AdmittedModel::admit(original.admission_mut(), path) {
        return Err(original
            .refusal()
            .map_or_else(
                || "admission did not complete".to_owned(),
                |c| c.to_string(),
            )
            .into());
    }
    let model = std::rc::Rc::clone(original.model().ok_or("the admitted model is absent")?);
    let snapshot = model.snapshot()?;
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").map_err(|r| format!("{r:?}"))?,
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .map_err(|r| format!("{r:?}"))?;
    let produced = ManifestProducer::produce(&model, &schema)?;
    let profile = lookup_resident_profile(&produced.manifest().profile)?;
    let metadata = ResidentMetadata::decode(
        produced.metadata(),
        &ResidentMetadataContext {
            profile,
            manifest: Some(produced.manifest()),
            admitted_source: &AdmittedSourceDescriptor {
                identity: snapshot.source().clone(),
                length: snapshot.source_length(),
            },
            expected_model_snapshot: snapshot.hash(),
            expected_binding_schema: &BindingSchemaExpectation {
                id: produced.manifest().binding_schema_id.clone(),
                version: produced.manifest().binding_schema_version,
                hash: produced.manifest().binding_schema_hash.clone(),
            },
        },
    )?;
    let read = |source: &tenta_execution_artifact::ResidentMetadataSource| -> Result<Vec<u8>> {
        let tensor = model.tensor(&source.name)?;
        Ok(tensor.read(0, usize::try_from(source.source_byte_length)?)?)
    };
    let mut end = 0_u64;
    for source in &metadata.sources {
        if source.destination_span == 1 {
            end = end.max(source.destination_offset + source.destination_length);
        }
    }
    let mut constants = vec![0_u8; usize::try_from(end)?];
    for source in &metadata.sources {
        if source.destination_span == 1 {
            let bytes = read(source)?;
            let at = usize::try_from(source.destination_offset)?;
            let length = usize::try_from(source.destination_length)?;
            let written = write_resident_tensor(source, &bytes, &mut constants[at..at + length])?;
            if written != length {
                return Err("a constant transcode was short".into());
            }
        }
    }
    let mut fill = |index: u32, _offset: u64, target: &mut [u8]| -> std::io::Result<usize> {
        let source = metadata
            .sources
            .get(index as usize)
            .ok_or_else(|| std::io::Error::other("a source index left the manifest"))?;
        let bytes = read(source).map_err(|e| std::io::Error::other(e.to_string()))?;
        write_resident_tensor(source, &bytes, target)
            .map_err(|refusal| std::io::Error::other(refusal.to_string()))
    };
    if metadata.schedule_class == 0 {
        if pair.is_some() {
            return Err("the dense engine runs on one card here".into());
        }
        let direct_plan = plan::dense_plan(&metadata, &constants)?;
        let engine = plan::resident_dense_engine(
            &direct_plan,
            CacheExtent {
                regions: seats,
                positions: context,
                pool: KvPoolSize::Whole,
            },
            WeightsOnCard::Whole,
            0,
            &mut fill,
        )?;
        return Ok((model, Engine::Dense(Box::new(engine))));
    }
    let direct_plan = plan::mixed_plan(&metadata, &constants)?;
    let engine = Box::new(match pair {
        Some((card, rank)) => plan::resident_mixed_rank_engine(
            &direct_plan,
            seats,
            context,
            KvPoolSize::Whole,
            WeightsOnCard::Fit,
            0,
            card,
            rank,
            2,
            &mut fill,
        )?,
        None => plan::resident_mixed_engine(
            &direct_plan,
            seats,
            context,
            KvPoolSize::Whole,
            WeightsOnCard::Fit,
            0,
            &mut fill,
        )?,
    });
    Ok((model, Engine::Mixed(engine)))
}

/// The backend's packing rule (`plugin::resident::packed_groups_of`), restated: chunks of two to
/// fewer than `chunk` tokens, first fit into passes of `pass` rows by their own widths, groups of
/// two or more.
fn packed_groups(
    lengths: &[usize],
    chunk: usize,
    pass: usize,
    floor: usize,
    split: Option<usize>,
) -> Vec<Vec<usize>> {
    let mut open: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for (index, length) in lengths.iter().copied().enumerate() {
        if length < 2 || length >= chunk || length > pass {
            continue;
        }
        let width = length.max(floor).next_power_of_two();
        let capacity = match split {
            Some(split) if width < split => split / 2,
            _ => pass,
        };
        if width > capacity {
            continue;
        }
        // the backend's rule (`PADDED_PASS_ROWS`): past 256 rows a group stays a power of two
        let takes = |used: usize| {
            let rows = used + width;
            rows <= capacity && (rows <= 256 || rows.is_power_of_two())
        };
        match open
            .iter_mut()
            .find(|(used, room, _)| *room == capacity && takes(*used))
        {
            Some((used, _, members)) => {
                *used += width;
                members.push(index);
            }
            None => open.push((width, capacity, vec![index])),
        }
    }
    open.into_iter()
        .map(|(_, _, members)| members)
        .filter(|members| members.len() > 1)
        .collect()
}

/// FNV-1a over a row's bits.
fn digest(row: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in row {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (index, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = index;
        }
    }
    best as u32
}

/// What one run of every prompt answered: each prompt's deciding row's digest, then each greedy
/// step's row digest and token; and the milliseconds of each round.
struct Answers {
    rows: Vec<Vec<(u64, u32)>>,
    rounds_ms: Vec<f64>,
}

/// **Every prompt, chunk by chunk, round by round** — each round every unfinished prompt's next
/// chunk — `packed` or each chunk alone; then `follow` greedy steps a prompt, alone.
fn run(
    engine: &mut Engine,
    prompts: &[Vec<u32>],
    follow: usize,
    context: usize,
    packed: bool,
    answers: bool,
) -> Result<Answers> {
    let chunk = engine.chunk();
    let pass = engine.pass();
    let floor = engine.floor();
    let split = engine.split();
    let vocabulary = engine.vocabulary();
    for seat in 0..prompts.len() {
        engine.reset(Seat::admitted(seat), context)?;
    }
    let mut done = vec![0usize; prompts.len()];
    let mut finals: Vec<Option<Vec<f32>>> = vec![None; prompts.len()];
    let mut rounds_ms = Vec::new();
    loop {
        // every unfinished prompt's next chunk this round
        let pending: Vec<(usize, usize, usize)> = prompts
            .iter()
            .enumerate()
            .filter(|(index, prompt)| done[*index] < prompt.len())
            .map(|(index, prompt)| {
                let from = done[index];
                (index, from, (from + chunk).min(prompt.len()))
            })
            .collect();
        if pending.is_empty() {
            break;
        }
        let lengths: Vec<usize> = pending.iter().map(|(_, from, to)| to - from).collect();
        let groups = if packed {
            packed_groups(&lengths, chunk, pass, floor, split)
        } else {
            Vec::new()
        };
        let started = Instant::now();
        let mut in_group = vec![false; pending.len()];
        for group in &groups {
            let planned: Vec<(Seat, &[u32], usize, bool)> = group
                .iter()
                .map(|at| {
                    let (index, from, to) = pending[*at];
                    (
                        Seat::admitted(index),
                        &prompts[index][from..to],
                        from,
                        to == prompts[index].len(),
                    )
                })
                .collect();
            let deciding: Vec<usize> = group
                .iter()
                .filter(|at| pending[**at].2 == prompts[pending[**at].0].len())
                .copied()
                .collect();
            let mut rows =
                vec![vec![0.0_f32; vocabulary]; if answers { deciding.len() } else { 0 }];
            {
                let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
                engine.packed(&planned, &mut views)?;
            }
            if answers {
                for (at, row) in deciding.iter().zip(rows) {
                    finals[pending[*at].0] = Some(row);
                }
            }
            for at in group {
                in_group[*at] = true;
            }
        }
        for (at, (index, from, to)) in pending.iter().enumerate() {
            if in_group[at] {
                continue;
            }
            let seat = Seat::admitted(*index);
            let decides = *to == prompts[*index].len();
            let row = engine.alone(seat, &prompts[*index][*from..*to], *from, decides)?;
            if decides && answers {
                finals[*index] = row;
            }
        }
        rounds_ms.push(started.elapsed().as_secs_f64() * 1e3);
        for (index, _, to) in &pending {
            done[*index] = *to;
        }
    }
    let mut rows = Vec::with_capacity(prompts.len());
    for (index, prompt) in prompts.iter().enumerate() {
        let seat = Seat::admitted(index);
        let mut answered = Vec::with_capacity(follow + 1);
        let mut row = finals[index]
            .take()
            .unwrap_or_else(|| vec![0.0; vocabulary]);
        let mut row_storage = vec![0.0_f32; vocabulary];
        for step in 0..=follow {
            answered.push((digest(&row), argmax(&row)));
            if step == follow {
                break;
            }
            // **Teacher-forced**, so every card of a pair feeds the same token whatever rows the
            // card that does not answer them holds: the prompt's own tokens, a stride apart.
            let token = prompt[(step * 7 + 3) % prompt.len()];
            engine.step(seat, token, prompt.len() + step, &mut row_storage)?;
            std::mem::swap(&mut row, &mut row_storage);
        }
        rows.push(answered);
    }
    Ok(Answers { rows, rounds_ms })
}

/// Runs both ways on one engine and reports; answers whether every row agreed.
fn compare(
    label: &str,
    engine: &mut Engine,
    prompts: &[Vec<u32>],
    follow: usize,
    context: usize,
    answers: bool,
) -> Result<bool> {
    println!(
        "{label} packs={} why={} chunk={} pass_rows={}",
        engine.packs(),
        engine.why(),
        engine.chunk(),
        engine.pass()
    );
    // a warm-up of each road, then the measured pair
    run(engine, prompts, 0, context, false, answers)?;
    run(engine, prompts, 0, context, true, answers)?;
    let alone = run(engine, prompts, follow, context, false, answers)?;
    let packed = run(engine, prompts, follow, context, true, answers)?;
    let mut same = true;
    if answers {
        for (index, (a, b)) in alone.rows.iter().zip(&packed.rows).enumerate() {
            let agree = a == b;
            same &= agree;
            println!(
                "{label} prompt={index} tokens={} identical={agree} first_row={:016x}/{:016x} tokens_alone={:?} tokens_packed={:?}",
                prompts[index].len(),
                a[0].0,
                b[0].0,
                a.iter().map(|(_, t)| *t).collect::<Vec<_>>(),
                b.iter().map(|(_, t)| *t).collect::<Vec<_>>()
            );
        }
    }
    let total = |rounds: &[f64]| rounds.iter().sum::<f64>();
    println!(
        "{label} rounds_alone_ms={:?} rounds_packed_ms={:?} prefill_alone_ms={:.1} prefill_packed_ms={:.1}",
        alone
            .rounds_ms
            .iter()
            .map(|ms| (ms * 10.0).round() / 10.0)
            .collect::<Vec<_>>(),
        packed
            .rounds_ms
            .iter()
            .map(|ms| (ms * 10.0).round() / 10.0)
            .collect::<Vec<_>>(),
        total(&alone.rounds_ms),
        total(&packed.rounds_ms)
    );
    Ok(same)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().ok_or("usage: MODEL.gguf PROMPT.txt")?);
    let text = std::fs::read_to_string(args.next().ok_or("usage: MODEL.gguf PROMPT.txt")?)?;
    let lengths: Vec<usize> = std::env::var("PP_LENGTHS")
        .unwrap_or_else(|_| "17,40,64,100,128,200,255,300,400,513,620,700".to_owned())
        .split(',')
        .filter_map(|word| word.trim().parse().ok())
        .collect();
    let follow: usize = std::env::var("PP_FOLLOW")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let mode = std::env::var("PP_MODE").unwrap_or_else(|_| "single".to_owned());
    let longest = lengths.iter().copied().max().unwrap_or(1);
    let context = (longest + follow + 64).next_multiple_of(256);
    let seats = lengths.len();
    let card = if mode == "single" {
        Device::selected()
    } else {
        Device::First
    };
    let encoded = NativeContext::with_card(card, || -> Result<Vec<u32>> {
        let mut original = tenta_serving::producer::OriginalModelProduction::prepare(
            tenta_serving::moe_artifact::RoutedEngine::Declared,
            tenta_serving::products::ProductTable::of_backend(
                tenta_serving::graph::AMD_REALIZATION_ID,
                tenta_serving::producer::WeightBridges::NONE,
            ),
        );
        if !AdmittedModel::admit(original.admission_mut(), &path) {
            return Err("admission did not complete".into());
        }
        let model = original.model().ok_or("the admitted model is absent")?;
        Ok(model
            .encoder_without_framing()?
            .encode(&PromptText::markup(&text))?)
    })?;
    // each prompt a different window of the text, so no two share a prefix
    let prompts: Vec<Vec<u32>> = lengths
        .iter()
        .enumerate()
        .map(|(index, length)| {
            encoded
                .iter()
                .copied()
                .cycle()
                .skip(index * 97)
                .take(*length)
                .collect()
        })
        .collect();
    let mut all_same = true;
    if mode != "tensor" {
        let card = Device::selected();
        all_same &= NativeContext::with_card(card, || -> Result<bool> {
            let (_model, mut engine) = open_on(&path, seats, context, None)?;
            compare("single", &mut engine, &prompts, follow, context, true)
        })?;
    }
    if mode != "single" {
        let meeting = TensorMeeting::new(2);
        let (to_second, from_first) = mpsc::channel::<TensorPeer>();
        let (to_first, from_second) = mpsc::channel::<TensorPeer>();
        let outcomes: Vec<std::result::Result<bool, String>> = std::thread::scope(|scope| {
            let spawn = |rank: usize,
                         device: Device,
                         other: Device,
                         send: mpsc::Sender<TensorPeer>,
                         receive: mpsc::Receiver<TensorPeer>,
                         meeting: Arc<TensorMeeting>| {
                let path = path.clone();
                let prompts = prompts.clone();
                scope.spawn(move || {
                    NativeContext::with_card(device, || -> Result<bool> {
                        let (_model, mut engine) = open_on(
                            &path,
                            seats,
                            context,
                            Some((NativeContext::open(device)?, rank)),
                        )?;
                        let (own, peer) =
                            (NativeContext::open(device)?, NativeContext::open(other)?);
                        let cards = if rank == 0 {
                            [&own, &peer]
                        } else {
                            [&peer, &own]
                        };
                        let mixed = engine.mixed()?;
                        let mine = mixed.tensor_prepare(rank, &cards)?;
                        send.send(mine.clone()).map_err(|e| e.to_string())?;
                        let theirs = receive.recv().map_err(|e| e.to_string())?;
                        let answers = if rank == 0 {
                            [mine, theirs]
                        } else {
                            [theirs, mine]
                        };
                        mixed.tensor_connect(&answers, meeting)?;
                        compare(
                            &format!("tensor rank={rank}"),
                            &mut engine,
                            &prompts,
                            follow,
                            context,
                            rank == 0,
                        )
                    })
                    .map_err(|error| error.to_string())
                })
            };
            let first = spawn(
                0,
                Device::First,
                Device::Second,
                to_second,
                from_second,
                Arc::clone(&meeting),
            );
            let second = spawn(
                1,
                Device::Second,
                Device::First,
                to_first,
                from_first,
                Arc::clone(&meeting),
            );
            vec![
                first
                    .join()
                    .unwrap_or_else(|_| Err("rank 0 panicked".into())),
                second
                    .join()
                    .unwrap_or_else(|_| Err("rank 1 panicked".into())),
            ]
        });
        for (rank, outcome) in outcomes.into_iter().enumerate() {
            match outcome {
                Ok(same) => all_same &= same,
                Err(error) => return Err(format!("rank {rank} failed: {error}").into()),
            }
        }
    }
    println!("packed-prefill-differential identical={all_same}");
    if !all_same {
        std::process::exit(1);
    }
    Ok(())
}
