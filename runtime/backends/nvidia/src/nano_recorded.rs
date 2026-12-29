// =============================================================================
// File: nano_recorded.rs
// Description: The launches of a Nano decode row between its attentions, recorded once and replayed for every row.
// Example: for part in &parts { part.run(&mut ops, &sparse)?; }
// =============================================================================

use super::super::residual;
use super::{NanoOperators, NanoTurn, SparseContext};
use crate::driver::StreamKind;
use crate::driver::ffi::CapturedGraph;
use crate::engine::EngineError;
use std::ops::Range;
use std::sync::Mutex;

/// Card memory that the recorded parts of a target on one card are priced at. On the GB10 the nine graphs took 3,866,624
/// bytes for the 557 launches of an MXFP4 row and 4,128,768 for the 661 of `UD-IQ2_XXS`, whose matrices of a layer have more
/// encodings and so share fewer launches. The means of the index queries are eight more.
pub(super) const WORK: usize = (4 << 20) + (128 << 10);

/// One part of a decode row. Its launches, their arguments and their order are the same for every token and position, so
/// a card that chooses its own experts replays them as one graph. What moves with the position is the attention behind it.
pub(super) struct RowPart {
    pass: NanoTurn,
    turns: Range<usize>,
    /// The layer whose attention follows.
    pub(super) attention: Option<usize>,
    /// One replay at a time, as the driver asks of a graph.
    graph: Option<Mutex<CapturedGraph>>,
}

impl RowPart {
    /// Every part of a row over some of the layers, recorded where one card holds every expert of them. A part whose
    /// recording was skipped is queued launch by launch, for the same bits, and so is every part under the kernel timer,
    /// which sees launches alone.
    pub(super) fn all(
        ops: &mut NanoOperators,
        cache: &SparseContext,
        layers: &Range<usize>,
        pass: NanoTurn,
    ) -> Result<Vec<Self>, EngineError> {
        let parts = residual::parts(layers.clone())
            .ok_or("invalid Nano parts")?
            .into_iter();
        let mut parts: Vec<_> = parts
            .map(|(turns, attention)| Self {
                pass,
                turns,
                attention,
                graph: None,
            })
            .collect();
        if ops.experts.chooses() && !crate::diagnostics::kernel_profile_on() {
            let card = ops.weights.buffers[0].card().clone();
            let stream = card.create_stream(StreamKind::blocking())?;
            for part in &mut parts {
                let recorded = stream.record(|| part.queue(ops, cache))?;
                part.graph = recorded
                    .map(|graph| graph.instantiate().map(Mutex::new))
                    .transpose()?;
            }
            // Nothing of it ran.
            ops.failed = false;
        }
        Ok(parts)
    }

    /// Queue the part on the default stream.
    pub(super) fn run(
        &self,
        ops: &mut NanoOperators,
        cache: &SparseContext,
    ) -> Result<(), EngineError> {
        match &self.graph {
            Some(graph) => {
                let graph = graph.lock().map_err(|_| "poisoned Nano graph")?;
                Ok(graph.replay()?)
            }
            None => self.queue(ops, cache),
        }
    }

    fn queue(&self, ops: &mut NanoOperators, cache: &SparseContext) -> Result<(), EngineError> {
        ops.queue_part(&self.turns, self.pass)?;
        let project = |id| cache.project(ops, id, self.pass);
        self.attention.map_or(Ok(()), project)
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod tests {
    use super::super::super::MODEL;
    use crate::driver::{Arg, DeviceBuffer, Driver, ModuleMap, StreamKind};
    use crate::emitter::{KernelBuilder, RegClass};
    use crate::engine::{EngineError, target_of};
    use crate::kernel::{ArgKind, LaunchConfig};
    use crate::nano_arena::{
        HeadInput, NanoSeatPlan, NanoSession, NanoSpan, NanoTargetUpload, RowToken, SeatRows,
    };
    use crate::nano_attention::POSITIONS;
    use crate::nano_seats::NanoSeatPlaces;
    use tenta_device::plugin::repr::SamplingParamsRepr;
    use tenta_execution_artifact::{
        AdmittedSourceDescriptor, BindingSchemaExpectation, COMPONENT_METADATA,
        ResidentMetadataContext, lookup_resident_profile,
    };
    use tenta_serving::ServingRefusal;
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::producer::ManifestProducer;

    /// What a thread records of the default stream, with work beside it that both wait for, is what the stream runs, at
    /// every replay. The steps do not commute, so any other order shows.
    #[test]
    #[ignore = "opens card 0"]
    fn recorded_work_is_what_the_default_stream_runs() {
        let card = Driver::load().unwrap().open(0).unwrap();
        let mut k = KernelBuilder::new(target_of(&card).unwrap(), "nano_chain").unwrap();
        for (name, kind) in [
            ("to", ArgKind::Ptr),
            ("from", ArgKind::Ptr),
            ("by", ArgKind::U32),
        ] {
            k.param(name, kind).unwrap();
        }
        let [to, from, by] = ["to", "from", "by"].map(|name| k.ld_param(name).unwrap());
        let [a, b] = std::array::from_fn(|_| k.reg(RegClass::B32));
        k.line(format!("ld.global.u32 {a}, [{to}];"));
        k.line(format!("ld.global.u32 {b}, [{from}];"));
        k.line(format!("mad.lo.u32 {a}, {a}, {by}, {b};"));
        k.line(format!("st.global.u32 [{to}], {a};"));
        k.line("ret;");
        let kernel = k.finish().unwrap();
        let modules = ModuleMap::new();
        let chain = modules
            .load(&card, &kernel.descriptor, &kernel.image)
            .unwrap();
        let grid = LaunchConfig {
            grid: [1; 3],
            block: [1; 3],
            dynamic_shared_bytes: 0,
        };
        let words = card.alloc(8).unwrap();
        let [x, y] = [0, 4].map(|at| words.view(at, 4).unwrap());
        let beside = card.create_stream(StreamKind::blocking()).unwrap();
        let [ready, done] = std::array::from_fn(|_| card.create_event().unwrap());
        let work = || -> Result<(), EngineError> {
            let step = |to, from, by, stream| {
                let args = [Arg::View(to), Arg::View(from), Arg::U32(by)];
                let queued = chain.launch(&grid, &args, stream);
                queued.map_err(|e| EngineError(e.to_string()))
            };
            step(&x, &y, 3, None)?;
            ready.record(None)?;
            beside.wait_event(&ready)?;
            step(&y, &y, 5, Some(&beside))?;
            step(&y, &y, 11, Some(&beside))?;
            done.record(Some(&beside))?;
            step(&x, &x, 7, None)?;
            done.hold_default()?;
            step(&x, &y, 13, None)
        };
        let run = |replays: usize, work: &dyn Fn() -> Result<(), EngineError>| {
            words.write(&[1, 0, 0, 0, 2, 0, 0, 0]).unwrap();
            for _ in 0..replays {
                work().unwrap();
            }
            let mut found = [0; 8];
            words.read(&mut found).unwrap();
            found
        };
        let expected = run(5, &work);
        let stream = card.create_stream(StreamKind::blocking()).unwrap();
        words.write(&[9; 8]).unwrap();
        let recorded = stream.record(work).unwrap().unwrap();
        let mut untouched = [0; 8];
        words.read(&mut untouched).unwrap();
        assert_eq!((untouched, recorded.nodes()), ([9; 8], 5));
        let recorded = recorded.instantiate().unwrap();
        assert_eq!(run(5, &|| Ok(recorded.replay()?)), expected);
        // The default stream is itself again.
        assert_eq!(run(5, &work), expected);
    }

    /// The file whose steps the launches one by one and the shared passes are held to.
    const MXFP4: &str = "MXFP4";

    /// The blocks of a seat, whose neighbours belong to the other seats.
    fn blocks(seat: usize, seats: usize, positions: usize) -> Vec<u32> {
        let window = positions.div_ceil(POSITIONS);
        (0..window)
            .map(|block| (block * seats + seat) as u32)
            .collect()
    }

    /// How much of the model a test opens, and on which cards.
    #[derive(Clone, Copy, PartialEq)]
    enum Opens {
        /// All of it on card 0.
        Whole,
        /// All of it, over every card of the machine where card 0 does not hold it.
        Spanned,
        /// The first layers on card 0. They have no head, so their rows end as streams.
        Layers(usize),
    }

    /// The model behind the host's own reading of its `file`, or nothing where the file or the memory for it is not here.
    /// Each of its seats has its blocks for every position.
    fn session(
        file: &str,
        opens: Opens,
        [seats, positions]: [usize; 2],
        coded_turns: bool,
    ) -> Option<NanoSpan> {
        let path = format!("whole/NemoChonk-Nano-95B-A7B-Preview-{file}.gguf");
        let path = std::path::PathBuf::from(tenta_test_models::path(&path));
        let driver = Driver::load().unwrap();
        let present = driver.device_count().unwrap();
        let cards: Vec<_> = (0..present).map(|n| driver.open(n).unwrap()).collect();
        let limits: Vec<_> = cards.iter().map(|c| c.free_memory().unwrap()).collect();
        // the file, and 12 GiB for the caches, the workspace and the prediction head
        let whole = path.metadata().map_or(0, |file| file.len() >> 30) + 12;
        let layers = MODEL.layers;
        let least = if matches!(opens, Opens::Layers(_)) {
            20
        } else {
            whole
        };
        let stages = match opens {
            Opens::Spanned if limits[0] >> 30 < whole => cards.len(),
            _ => 1,
        };
        let ends = match opens {
            Opens::Layers(layers) => Some(vec![layers]),
            _ => (stages > 1).then(|| {
                (1..=stages)
                    .map(|n| (n * layers).div_ceil(stages))
                    .collect()
            }),
        };
        let (cards, limits) = (&cards[..stages], &limits[..stages]);
        let free = limits.iter().sum::<u64>() >> 30;
        if !path.exists() {
            skipped!(
                "nothing was compared, the model file {} is not on this machine",
                path.display()
            );
            return None;
        }
        assert!(
            matches!(opens, Opens::Layers(_)) || !tenta_test_models::has_holes(&path),
            "{} is a part of the model with the length of all of it",
            path.display()
        );
        if free < least {
            skipped!(
                "nothing was compared, {stages} cards have {free} GiB free and the test takes {least}"
            );
            return None;
        }
        let mut admission = ModelAdmissionBody::prepare();
        assert!(AdmittedModel::admit(&mut admission, &path));
        let model = admission.model().unwrap();
        let schema = ManifestProducer::decoder_binding_schema().unwrap();
        let produced = ManifestProducer::produce(model, &schema).unwrap();
        let (manifest, resident) = (produced.manifest(), produced.resident_metadata());
        let source = resident.nemochonk.as_ref().unwrap().identity().unwrap();
        let context = ResidentMetadataContext {
            profile: lookup_resident_profile(&manifest.profile).unwrap(),
            manifest: Some(manifest),
            admitted_source: &AdmittedSourceDescriptor {
                identity: source.identity,
                length: source.length,
            },
            expected_model_snapshot: &resident.model_snapshot_hash,
            expected_binding_schema: &BindingSchemaExpectation {
                id: manifest.binding_schema_id.clone(),
                version: manifest.binding_schema_version,
                hash: manifest.binding_schema_hash.clone(),
            },
        };
        let window = positions.div_ceil(POSITIONS);
        let plan = NanoSeatPlan {
            places: NanoSeatPlaces {
                seats,
                window,
                blocks: seats * window,
                copies: 4,
                grows: false,
            },
            coded_prompt: true,
            coded_turns,
            copies: crate::nano_arena::NanoCopies {
                turned: crate::nano_arena::turns_downs(
                    crate::engine::target_of(&cards[0]).unwrap(),
                    coded_turns,
                ),
                spans: false,
            },
            tries: true,
            ends,
            slices: 1,
        };
        let address = produced.content_address();
        let metadata = produced.metadata();
        let upload =
            NanoTargetUpload::open(&context, address, metadata, cards, limits, 8 << 30, plan);
        let mut upload = upload.unwrap();
        let sent = produced.upload::<ServingRefusal>(model, |c| {
            if c.component != COMPONENT_METADATA {
                upload.put(c.component, c.offset, c.bytes, &c.hash).unwrap();
            }
            Ok(())
        });
        sent.unwrap();
        let mut session = upload.finish(manifest).unwrap();
        for seat in 0..seats {
            session.take(seat).unwrap();
            let blocks = blocks(seat, seats, positions);
            session.place_seat(seat, &blocks).unwrap();
        }
        Some(session)
    }

    fn ids(tokens: impl IntoIterator<Item = u32>) -> Vec<RowToken> {
        tokens.into_iter().map(RowToken::Id).collect()
    }

    fn prompt(seat: usize, count: usize) -> Vec<RowToken> {
        ids((0..count).map(|i| (1000 + (i + 977 * seat) * 7919 % 90_000) as u32))
    }

    /// Queue a pass of `(seat, tokens)` runs.
    fn pass(session: &mut NanoSpan, runs: &[(usize, Vec<RowToken>)]) {
        let runs = runs.to_vec();
        let pass = move |session: &mut NanoSession| {
            let rows = runs.iter().map(|(seat, tokens)| SeatRows {
                seat: *seat,
                tokens,
            });
            session.step_pass(
                &rows.collect::<Vec<_>>(),
                super::super::super::Answers::Scores,
            )
        };
        session.ask(pass).unwrap();
    }

    fn load(session: &mut NanoSpan, seat: usize, tokens: &[RowToken]) {
        let tokens = tokens.to_vec();
        let load = move |session: &mut NanoSession| {
            session.reset(seat)?;
            session.prompt_block(
                SeatRows {
                    seat,
                    tokens: &tokens,
                },
                true,
            )
        };
        session.ask(load).unwrap();
    }

    /// The words at `at` of what the last pass left, which is healthy.
    fn left(session: &mut NanoSpan, scores: bool, at: std::ops::Range<usize>) -> Vec<u32> {
        let left = move |session: &mut NanoSession| {
            let words = |buffer: &DeviceBuffer| {
                let mut bytes = vec![0; buffer.len()];
                buffer.read(&mut bytes)?;
                let words = bytes.as_chunks::<4>().0.iter();
                Ok::<_, EngineError>(
                    words
                        .map(|word| u32::from_le_bytes(*word))
                        .collect::<Vec<_>>(),
                )
            };
            let end = session.pass_end()?;
            assert!(words(&end.faults)?.iter().all(|word| *word == 0));
            let buffer = if scores { end.scores } else { end.picks }.unwrap();
            let end = at.end.min(buffer.len() / 4);
            words(&buffer.alias(4 * at.start, 4 * (end - at.start))?)
        };
        session.ask(left).unwrap().remove(0)
    }

    fn picks(session: &mut NanoSpan) -> Vec<u32> {
        let words = left(session, false, 0..usize::MAX);
        words
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pick| pick[0])
            .collect()
    }

    fn bits(session: &mut NanoSpan, row: usize) -> Vec<u32> {
        left(
            session,
            true,
            row * MODEL.vocabulary..(row + 1) * MODEL.vocabulary,
        )
    }

    /// The rows of a pass have the scores of steps, whether they belong to one seat or each to its own, on both sides of the
    /// position from which the index selects.
    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn a_pass_has_the_scores_of_its_rows_one_by_one() {
        const SEATS: usize = 32;
        const STEPS: usize = 8;
        let Some(mut session) = session(MXFP4, Opens::Whole, [SEATS, 4096], true) else {
            return;
        };
        // Every fourth prompt of the second round is longer than the positions before the index selects.
        let counts = [0, 1].map(|round| {
            let count = move |seat: usize| match (round, seat % 4) {
                (1, 1) => 2049 + 13 * seat,
                _ => 39 + 17 * seat,
            };
            std::array::from_fn::<usize, SEATS, _>(count)
        });
        for counts in counts {
            // Each seat's tokens and scores, one step at a time in the first seat.
            let mut alone = Vec::new();
            for (seat, &count) in counts.iter().enumerate() {
                load(&mut session, 0, &prompt(seat, count));
                let step = |_| {
                    let token = picks(&mut session)[0];
                    pass(&mut session, &[(0, ids([token]))]);
                    (token, bits(&mut session, 0))
                };
                alone.push((0..STEPS).map(step).collect::<Vec<(u32, Vec<u32>)>>());
            }
            let same = |session: &mut NanoSpan, row: usize, expected: &[u32], case: &str| {
                let found = bits(session, row);
                let other = found.iter().zip(expected).filter(|(a, b)| a != b).count();
                assert_eq!(other, 0, "scores with other bits, {case}");
            };
            // One row of each of the first seats.
            for rows in [1, 2, 3, 4, 8, 13, 32] {
                (0..rows).for_each(|seat| load(&mut session, seat, &prompt(seat, counts[seat])));
                for step in 0..STEPS {
                    let expected = alone[..rows].iter().map(|steps| &steps[step]);
                    let runs = expected.clone().enumerate();
                    let runs: Vec<_> = runs.map(|(seat, step)| (seat, ids([step.0]))).collect();
                    pass(&mut session, &runs);
                    for (row, (_, expected)) in expected.enumerate() {
                        let case = format!("seat {row} of {rows}, step {step}");
                        same(&mut session, row, expected, &case);
                    }
                }
            }
            // Consecutive rows of one seat, and of several.
            let cuts = [
                vec![2],
                vec![3],
                vec![4],
                vec![8],
                vec![4, 4],
                vec![1, 3],
                vec![2, 1, 5],
                vec![4; 8],
            ];
            for cut in cuts {
                (0..cut.len())
                    .for_each(|seat| load(&mut session, seat, &prompt(seat, counts[seat])));
                let steps = |seat: usize| &alone[seat][..cut[seat]];
                let runs: Vec<_> = (0..cut.len())
                    .map(|seat| (seat, ids(steps(seat).iter().map(|step| step.0))))
                    .collect();
                pass(&mut session, &runs);
                let expected = (0..cut.len()).flat_map(steps);
                for (row, (_, expected)) in expected.enumerate() {
                    let case = format!("row {row} of the runs {cut:?}");
                    same(&mut session, row, expected, &case);
                }
            }
        }
    }

    /// Writes the text that a tensor group is held to: the words behind a prompt as the span over all cards picks them, one row
    /// a pass. The prompt's words stand in `whole/nano-group-prompt.txt`; the first number of what is written says where the own
    /// words begin.
    #[test]
    #[ignore = "opens every card, loads the whole model (53 GB) and writes a text"]
    fn a_text_for_the_group_is_written() {
        use crate::nano_arena::{SpanRow, SpanToken};
        const WORDS: usize = 256;
        let known = |name: &str| std::path::PathBuf::from(tenta_test_models::path(name));
        let prompt = std::fs::read_to_string(known("whole/nano-group-prompt.txt")).unwrap();
        let mut words: Vec<u32> = prompt
            .split_whitespace()
            .map(|word| word.parse().unwrap())
            .collect();
        let begins = words.len();
        let Some(mut span) = session(MXFP4, Opens::Spanned, [1, 2048], true) else {
            return;
        };
        span.reset(0).unwrap();
        let mut began = std::time::Instant::now();
        for position in 0..begins + WORDS - 1 {
            if position == begins {
                began = std::time::Instant::now();
            }
            let row = SpanRow {
                seat: 0,
                position,
                token: SpanToken::Id(words[position]),
            };
            let pick = span.step(&[row]).unwrap()[0][0];
            if position + 1 >= begins {
                words.push(pick);
            }
        }
        let each = began.elapsed().as_secs_f64() * 1e3 / (WORDS - 1) as f64;
        let line: Vec<_> = words.iter().map(u32::to_string).collect();
        let line = format!("{begins} {}\n", line.join(" "));
        std::fs::write(known("whole/nano-group-words.txt"), line).unwrap();
        println!("the span's own rows: {each:.3} ms a pass");
    }

    /// The rows of a decode round have the picks and scores of rounds of their own, whatever the size of the round, which
    /// seats stand in it and in which order, while seats leave their memory and join again between the rounds. The seats stand
    /// on both sides of the position from which the index selects. So it is over the 16-bit codes and in the exact decode.
    fn rounds_keep_the_bits_of_their_rows(file: &str, coded: bool) {
        use crate::nano_arena::{SpanRow, SpanToken};
        use std::hash::{DefaultHasher, Hash, Hasher};
        const SEATS: usize = 32;
        const STEPS: usize = 5;
        const WINDOW: usize = 4096;
        let Some(mut span) = session(file, Opens::Spanned, [SEATS, WINDOW], coded) else {
            return;
        };
        let count = |seat: usize| match seat % 4 {
            1 => 2049 + 13 * seat,
            _ => 39 + 17 * seat,
        };
        // The pick behind the prompt of each seat. Prompts that wait together share their passes.
        let join = |span: &mut NanoSpan, seats: &[usize]| -> Vec<u32> {
            for &seat in seats {
                span.take(seat).unwrap();
                let blocks = blocks(seat, SEATS, WINDOW);
                span.place_seat(seat, &blocks).unwrap();
                span.reset(seat).unwrap();
            }
            let tokens: Vec<_> = seats.iter().map(|&s| prompt(s, count(s))).collect();
            let chunks = seats.iter().zip(&tokens);
            let chunks: Vec<_> = chunks
                .map(|(&seat, tokens)| SeatRows { seat, tokens })
                .collect();
            let scored: Vec<_> = (0..seats.len()).collect();
            assert!(!span.prompt(&chunks, &scored, None).unwrap());
            let picks = span.prompt_picks().unwrap();
            picks.iter().map(|pick| pick[0]).collect()
        };
        // The pick of each row and the hash of its scores.
        let round = |span: &mut NanoSpan, rows: &[(usize, u32)]| -> Vec<(u32, u64)> {
            let row = |&(seat, token): &(usize, u32)| SpanRow {
                seat,
                position: span.position(seat),
                token: SpanToken::Id(token),
            };
            let rows: Vec<_> = rows.iter().map(row).collect();
            let picks = span.step(&rows).unwrap();
            let of = |(row, pick): (usize, &[u32; 4])| {
                let scores = span.scores(row).unwrap();
                let (seat, position) = (rows[row].seat, rows[row].position);
                assert!(
                    scores.iter().all(|score| !score.is_nan()),
                    "{file}: seat {seat} at {position}, row {row} of {}, has no number",
                    rows.len()
                );
                let mut hash = DefaultHasher::new();
                scores
                    .iter()
                    .for_each(|score| score.to_bits().hash(&mut hash));
                (pick[0], hash.finish())
            };
            picks.iter().enumerate().map(of).collect()
        };
        let every: Vec<_> = (0..SEATS).collect();
        let first = join(&mut span, &every);
        let mut alone = Vec::new();
        for seat in every {
            let mut token = first[seat];
            let step = |_| {
                let row = round(&mut span, &[(seat, token)])[0];
                token = row.0;
                row
            };
            alone.push((0..STEPS).map(step).collect::<Vec<_>>());
            span.give_back(seat).unwrap();
        }
        // Three of the first eight seats, then rounds of every size over seats that lie apart and out of order.
        let holes = [[1, 4, 6], [7, 0, 5], [2, 6, 3], [4, 0, 7]].map(|seats| seats.to_vec());
        let sizes = [2, 3, 5, 8, 1, 16, 31, 32, 3, 5, 31, 2, 16, 8, 32, 1];
        let apart = |(turn, rows): (usize, usize)| -> Vec<usize> {
            (0..rows).map(|row| (5 * turn + 11 * row) % SEATS).collect()
        };
        let rounds = holes
            .into_iter()
            .chain(sizes.into_iter().enumerate().map(apart));
        // The step that a seat takes next, or none where it has left.
        let mut stands = [None; SEATS];
        for (turn, seats) in rounds.enumerate() {
            let away = |seat: &usize| stands[*seat].is_none();
            let joining: Vec<_> = seats.iter().copied().filter(away).collect();
            if !joining.is_empty() {
                let picks = join(&mut span, &joining);
                for (&seat, pick) in joining.iter().zip(picks) {
                    assert_eq!(pick, first[seat], "{file}: the prompt of seat {seat}");
                    stands[seat] = Some(0);
                }
            }
            let token = |&seat: &usize| match stands[seat] {
                Some(step) if step > 0 => (seat, alone[seat][step - 1].0),
                _ => (seat, first[seat]),
            };
            let rows: Vec<_> = seats.iter().map(token).collect();
            // Every other round leaves its picks alone, and the prompts that join behind it have scores again.
            let scored = turn % 2 == 0;
            let found: Vec<_> = if scored {
                round(&mut span, &rows)
                    .into_iter()
                    .map(|(pick, scores)| (pick, Some(scores)))
                    .collect()
            } else {
                let row = |&(seat, token): &(usize, u32)| SpanRow {
                    seat,
                    position: span.position(seat),
                    token: SpanToken::Id(token),
                };
                let rows: Vec<_> = rows.iter().map(row).collect();
                span.submit(&rows, &[], 0).unwrap();
                span.collect(0)
                    .unwrap()
                    .iter()
                    .map(|pick| (pick[0], None))
                    .collect()
            };
            let steps: Vec<usize> = seats.iter().map(|&s| stands[s].unwrap_or(0)).collect();
            let expected = seats.iter().zip(&steps);
            let expected: Vec<_> = expected.map(|(&seat, &step)| alone[seat][step]).collect();
            let wrong = seats.iter().zip(found.iter().zip(&expected));
            let other = |(found, own): (&(u32, Option<u64>), &(u32, u64))| {
                found.0 != own.0 || found.1.is_some_and(|scores| scores != own.1)
            };
            let wrong: Vec<_> = wrong
                .filter(|&(_, (a, b))| other((a, b)))
                .map(|(s, _)| s)
                .collect();
            assert!(
                wrong.is_empty(),
                "{file}: seats {wrong:?} of the round {seats:?} have other bits than alone"
            );
            for (row, &seat) in seats.iter().enumerate() {
                stands[seat] = Some(steps[row] + 1).filter(|&next| next < STEPS);
                // Every third row's client goes away.
                if (row + turn) % 3 == 0 || stands[seat].is_none() {
                    stands[seat] = None;
                    span.give_back(seat).unwrap();
                }
            }
        }
    }

    /// Write the prompt of each seat, which ends in front of the position from which the index selects or behind it. The first
    /// short seat crosses it in its rounds.
    fn begin(span: &mut NanoSpan, seats: &[(usize, bool)]) {
        for &(seat, _) in seats {
            span.reset(seat).unwrap();
        }
        let tokens = |&(seat, long): &(usize, bool)| {
            let count = match (long, seat) {
                (true, _) => 2049 + 13 * seat,
                (false, 0) => 2046,
                (false, _) => 39 + 17 * seat,
            };
            prompt(seat, count)
        };
        let tokens: Vec<_> = seats.iter().map(tokens).collect();
        let chunks = seats.iter().zip(&tokens);
        let chunks: Vec<_> = chunks
            .map(|(&(seat, _), tokens)| SeatRows { seat, tokens })
            .collect();
        assert!(!span.prompt(&chunks, &[], None).unwrap());
    }

    /// The streams that each row of a round leaves behind the first layers.
    fn round(span: &mut NanoSpan, seats: &[(usize, bool)]) -> Vec<Vec<u8>> {
        use crate::nano_arena::{SpanRow, SpanToken};
        const STREAMS: usize = 3 * 4 * 3072;
        let row = |&(seat, _): &(usize, bool)| {
            let position = span.position(seat);
            let token = SpanToken::Id((1000 + (position + 977 * seat) * 7919 % 90_000) as u32);
            SpanRow {
                seat,
                position,
                token,
            }
        };
        let rows: Vec<_> = seats.iter().map(row).collect();
        span.step(&rows).unwrap();
        let count = rows.len();
        let streams = span.ask(move |session| {
            let streams = session.streams(NanoSession::decode_pass(count))?;
            let mut bytes = vec![0; count * STREAMS];
            streams.view(0, count * STREAMS)?.read(&mut bytes)?;
            Ok(bytes)
        });
        let streams = streams.unwrap().remove(0);
        let streams = streams.as_chunks::<STREAMS>().0.iter();
        streams.map(|row| row.to_vec()).collect()
    }

    /// No order between the two streams of a card hangs on the pace of either. Where the one beside the default stream comes a
    /// millisecond late at every fork, and where the default one does, every row has the bits that it has without: alone and
    /// in rounds of several rows, behind prompts that ran so too. Five steps, because a history that a late copy spoiled is
    /// read up to three tokens later.
    #[test]
    #[ignore = "opens card 0 and loads eight layers of the model (10 GB), six times"]
    fn a_late_stream_changes_no_bits() {
        use crate::nano_arena::side::late::{self, Side};
        const SEATS: usize = 32;
        const STEPS: usize = 5;
        const ROWS: [usize; 6] = [1, 2, 3, 4, 8, SEATS];
        for coded in [true, false] {
            // The streams of every row, by the rows of the round and the step.
            let run = |side: Side| -> Option<Vec<Vec<Vec<Vec<u8>>>>> {
                let shape = [SEATS, 4096];
                let open = || session(MXFP4, Opens::Layers(8), shape, coded);
                let mut span = late::with(side, open)?;
                let rounds = ROWS.map(|rows| {
                    let seats: Vec<_> = (0..rows).map(|row| (row, row % 3 == 1)).collect();
                    begin(&mut span, &seats);
                    (0..STEPS).map(|_| round(&mut span, &seats)).collect()
                });
                Some(rounds.into())
            };
            let Some(expected) = run(Side::Neither) else {
                return;
            };
            let mut wrong = Vec::new();
            for side in [Side::Beside, Side::Default] {
                let found = run(side).unwrap();
                for (rows, (found, expected)) in ROWS.iter().zip(found.iter().zip(&expected)) {
                    for (step, (found, expected)) in found.iter().zip(expected).enumerate() {
                        let other = (0..*rows).filter(|&row| found[row] != expected[row]);
                        let other: Vec<_> = other.collect();
                        if !other.is_empty() {
                            wrong.push(format!(
                                "{side:?} late, {rows} rows, step {step}: {other:?}"
                            ));
                        }
                    }
                }
            }
            assert!(
                wrong.is_empty(),
                "coded {coded}: rows with other bits: {wrong:#?}"
            );
        }
    }

    /// A round mixes seats on both sides of the position from which the index selects, and what its products write for the
    /// rows that select leaves the other rows alone. The rows that select are few or most of the round, its first ones, its
    /// last ones or apart, and one seat crosses that position between two rounds. Eight layers have both kinds of attention.
    #[test]
    #[ignore = "opens card 0 and loads eight layers of the model (10 GB)"]
    fn rounds_of_short_and_long_seats_keep_the_bits_of_their_rows() {
        const SEATS: usize = 32;
        const STEPS: usize = 4;
        const WINDOW: usize = 4096;
        // The longer rows of a round and all of them.
        const ROUNDS: [[usize; 2]; 9] = [
            [1, 8],
            [3, 8],
            [7, 8],
            [1, 7],
            [1, 13],
            [2, 16],
            [5, 31],
            [1, 32],
            [20, 32],
        ];
        for coded in [true, false] {
            let opened = session(MXFP4, Opens::Layers(8), [SEATS, WINDOW], coded);
            let Some(mut span) = opened else {
                return;
            };
            let alone = [false, true].map(|long| {
                let steps = |seat: usize| {
                    begin(&mut span, &[(seat, long)]);
                    let steps: Vec<_> = (0..STEPS)
                        .map(|_| round(&mut span, &[(seat, long)]).remove(0))
                        .collect();
                    let finite = |b: &[u8; 4]| f32::from_le_bytes(*b).is_finite();
                    let mut values = steps.iter().flat_map(|step| step.as_chunks::<4>().0);
                    assert!(values.all(finite), "seat {seat} alone, long {long}");
                    steps
                };
                (0..SEATS).map(steps).collect::<Vec<_>>()
            });
            let mut wrong = Vec::new();
            for [long, rows] in ROUNDS {
                let first = |row: usize| row < long;
                let last = |row: usize| row >= rows - long;
                let apart = |row: usize| (row + 1) * long / rows > row * long / rows;
                let places: [(&str, &dyn Fn(usize) -> bool); 3] =
                    [("first", &first), ("last", &last), ("apart", &apart)];
                for (place, is_long) in places {
                    let seats: Vec<_> = (0..rows).map(|row| (row, is_long(row))).collect();
                    begin(&mut span, &seats);
                    let steps: Vec<_> = (0..STEPS).map(|_| round(&mut span, &seats)).collect();
                    for (step, found) in steps.iter().enumerate() {
                        let other = |&(row, long): &(usize, bool)| {
                            found[row] != alone[usize::from(long)][row][step]
                        };
                        let other: Vec<_> = seats.iter().filter(|row| other(row)).collect();
                        if !other.is_empty() {
                            wrong.push(format!(
                                "{long} long rows of {rows}, {place}, step {step}: {other:?}"
                            ));
                        }
                    }
                }
            }
            assert!(
                wrong.is_empty(),
                "coded {coded}: rows with other bits than alone (row, long): {wrong:#?}"
            );
        }
    }

    /// Tokens that may be taken back have the picks and scores of steps one by one, and what a seat keeps of them leaves it
    /// where the steps would. The seats keep other numbers of rows in every call, from all to none, some of them take plain
    /// steps between their calls, two calls wait at once, and one seat crosses the position from which the index selects.
    fn tried_rows_keep_the_bits_of_steps(file: &str, coded: bool) {
        use crate::nano_arena::side::late::{self, Side};
        use crate::nano_arena::{SpanRow, SpanRun, SpanToken};
        const SEATS: usize = 12;
        const STEPS: usize = 14;
        const WINDOW: usize = 4096;
        let Some(mut span) = session(file, Opens::Spanned, [SEATS, WINDOW], coded) else {
            return;
        };
        span.tries(true).unwrap();
        let count = |seat: usize| match seat % 4 {
            1 => 2049 + 13 * seat,
            2 => 2040 + seat / 4,
            _ => 39 + 17 * seat,
        };
        let begin = |span: &mut NanoSpan, seat: usize| {
            span.reset(seat).unwrap();
            let tokens = prompt(seat, count(seat));
            let chunk = SeatRows {
                seat,
                tokens: &tokens,
            };
            assert!(!span.prompt(&[chunk], &[0], None).unwrap());
            span.prompt_picks().unwrap()[0][0]
        };
        let step = |span: &mut NanoSpan, seat: usize, token: u32| {
            let row = SpanRow {
                seat,
                position: span.position(seat),
                token: SpanToken::Id(token),
            };
            let pick = span.step(&[row]).unwrap()[0];
            let scores = span.scores(0).unwrap();
            (pick, scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        };
        // What each seat answers alone: its tokens, and the pick and the scores behind each of them.
        let mut alone = Vec::new();
        for seat in 0..SEATS {
            let mut token = begin(&mut span, seat);
            let mut steps = Vec::new();
            for _ in 0..STEPS {
                let (pick, scores) = step(&mut span, seat, token);
                steps.push((token, pick, scores));
                token = pick[0];
            }
            alone.push(steps);
        }
        // the kept rows go into the states beside what comes next: with either of the two streams late at every such fork too
        for side in [Side::Neither, Side::Beside, Side::Default] {
            span.tries(false).unwrap();
            late::with(side, || span.tries(true)).unwrap();
            for (seat, steps) in alone.iter().enumerate() {
                assert_eq!(begin(&mut span, seat), steps[0].0);
            }
            let mut done = [0; SEATS];
            for turn in 0_usize.. {
                let left: Vec<_> = (0..SEATS).filter(|&seat| done[seat] < STEPS).collect();
                if left.is_empty() {
                    break;
                }
                let mut keeps = Vec::new();
                // the seats of a turn stand in two calls that wait together
                for part in [0, 1] {
                    let depth = |seat: usize| 1 + (turn + seat) % 4;
                    let runs: Vec<(usize, Vec<u32>, usize)> = left
                        .iter()
                        .filter(|&&seat| seat % 2 == part && (turn + seat) % 5 != 4)
                        .map(|&seat| {
                            let ahead = &alone[seat][done[seat]..];
                            let rows = depth(seat).min(ahead.len());
                            let right = (turn * 7 + seat * 3) % (rows + 1);
                            // the tokens behind the right ones are others than the seat's
                            let tokens = ahead[..rows].iter().enumerate().map(|(row, own)| {
                                if row <= right {
                                    own.0
                                } else {
                                    (own.0 + 1 + row as u32) % MODEL.vocabulary as u32
                                }
                            });
                            (seat, tokens.collect(), rows.min(right + 1))
                        })
                        .collect();
                    if runs.is_empty() {
                        continue;
                    }
                    let calls: Vec<_> = runs
                        .iter()
                        .map(|(seat, tokens, _)| SpanRun {
                            seat: *seat,
                            position: span.position(*seat),
                            tokens,
                        })
                        .collect();
                    let picks = span.verify(&calls).unwrap();
                    let mut row = 0;
                    for (seat, tokens, right) in &runs {
                        for behind in 0..tokens.len() {
                            let (_, pick, scores) = &alone[*seat][done[*seat] + behind];
                            if behind < *right {
                                let case =
                                    format!("coded {coded} turn {turn} seat {seat} row {behind}");
                                assert_eq!(&picks[row], pick, "{case}");
                                if turn % 2 == 0 {
                                    let found = span.scores(row).unwrap();
                                    let same = found
                                        .iter()
                                        .map(|v| v.to_bits())
                                        .eq(scores.iter().copied());
                                    assert!(same, "scores with other bits, {case}");
                                }
                            }
                            row += 1;
                        }
                        // a client may go before any of its rows is kept
                        let kept = if (turn + seat) % 7 == 6 { 0 } else { *right };
                        keeps.push((*seat, kept));
                    }
                }
                // they are kept in another order than they came, some by themselves
                keeps.reverse();
                let (first, others) = keeps.split_at(keeps.len().min(1));
                for keeps in [first, others] {
                    if !keeps.is_empty() {
                        span.keep(keeps).unwrap();
                    }
                }
                for (seat, kept) in keeps {
                    done[seat] += kept;
                }
                for seat in left.into_iter().filter(|seat| (turn + seat) % 5 == 4) {
                    let (token, pick, scores) = &alone[seat][done[seat]];
                    let found = step(&mut span, seat, *token);
                    assert_eq!(
                        &found.0, pick,
                        "coded {coded} turn {turn} seat {seat} steps"
                    );
                    assert!(found.1 == *scores, "scores, turn {turn} seat {seat} steps");
                    done[seat] += 1;
                }
            }
        }
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (50 GB)"]
    fn tried_rows_keep_the_bits_of_steps_in_q3() {
        for coded in [true, false] {
            tried_rows_keep_the_bits_of_steps("UD-Q3_K_XL", coded);
        }
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (27 GB)"]
    fn tried_rows_keep_the_bits_of_steps_in_iq2() {
        for coded in [true, false] {
            tried_rows_keep_the_bits_of_steps("UD-IQ2_XXS", coded);
        }
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn tried_rows_keep_the_bits_of_steps_in_mxfp4() {
        for coded in [true, false] {
            tried_rows_keep_the_bits_of_steps(MXFP4, coded);
        }
    }

    /// The model's prediction head, or nothing where its sidecar is not here.
    fn head_image() -> Option<tenta_serving::mtp::NanoMtpImage> {
        use tenta_serving::dflash::{CATALOGUE, SERVING_NEMOCHONK_MTP, drafter_by_id};
        let entry = drafter_by_id(CATALOGUE, SERVING_NEMOCHONK_MTP).unwrap();
        let place = format!("drafters/{SERVING_NEMOCHONK_MTP}");
        let directory = std::path::Path::new(tenta_test_models::cached(&place));
        if !directory.exists() {
            skipped!(
                "nothing was compared, the model's head {} is not on this machine",
                directory.display()
            );
            return None;
        }
        Some(tenta_serving::mtp::NanoMtpImage::load_pinned(entry, directory).unwrap())
    }

    /// The head proposes the three tokens of its control, which computed them in `f64` over another engine's readouts, and its
    /// own readouts have the control's direction. So it does alone and beside other seats, whose rows are of other counts.
    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn the_head_proposes_what_its_control_does() {
        use tenta_device::plugin::repr::GreedyPickRepr;
        const SEATS: usize = 6;
        const NEAR: f64 = 0.999;
        let (hidden, vocabulary) = (MODEL.hidden, MODEL.vocabulary);
        let [target, control] = ["whole/mxfp4.bin", "whole/mxfp4-mtp.bin"]
            .map(|name| std::fs::read(tenta_test_models::path(name)));
        let (Ok(target), Ok(control)) = (target, control) else {
            skipped!("nothing was compared, the control is not on this machine");
            return;
        };
        let words = target.as_chunks::<4>().0.iter();
        let target: Vec<_> = words.map(|word| f32::from_le_bytes(*word)).collect();
        let row = |at: usize| target[at * (vocabulary + hidden)..].split_at(vocabulary);
        let words = control.as_chunks::<8>().0.iter();
        let control: Vec<_> = words.map(|word| f64::from_le_bytes(*word)).collect();
        for coded in [false, true] {
            let Some(image) = head_image() else { return };
            let opened = session(MXFP4, Opens::Spanned, [SEATS, 128], coded);
            let Some(mut span) = opened else { return };
            span.attach_head(&image.head, &image.bytes).unwrap();
            let known = span.readouts(2, 0);
            for (at, place) in known.iter().enumerate() {
                let bytes = row(at).1[..hidden].iter().flat_map(|v| v.to_le_bytes());
                span.write_readout(place, bytes.collect()).unwrap();
            }
            let best = GreedyPickRepr::of_row(&row(1).0[..vocabulary]).token;
            let own = [(1, None), (4559, Some(&known[0])), (best, Some(&known[1]))];
            let mut alone: Option<Vec<Vec<u8>>> = None;
            for seats in [1, SEATS] {
                let mut last = Vec::new();
                let mut readouts = Vec::new();
                for step in 0..3 {
                    let rows = |seat: usize| -> Vec<HeadInput<'_>> {
                        match (step, last.get(seat)) {
                            (0, _) => own.to_vec(),
                            (_, Some((token, readout))) => vec![(*token, Some(readout))],
                            _ => unreachable!(),
                        }
                    };
                    let first = if step == 0 { 0 } else { 2 + step };
                    let parts: Vec<_> = (0..seats).map(|seat| (seat, first, rows(seat))).collect();
                    let answers = span.run_head(&parts, true).unwrap();
                    let wanted = &control[step * (hidden + vocabulary)..][..hidden + vocabulary];
                    let (wanted, scores) = wanted.split_at(hidden);
                    let most = (0..vocabulary).max_by(|&a, &b| scores[a].total_cmp(&scores[b]));
                    for (seat, (pick, readout)) in answers.iter().enumerate() {
                        let bytes = span.read_readout(readout).unwrap();
                        let mine = bytes.as_chunks::<4>().0.iter();
                        let mine: Vec<_> =
                            mine.map(|v| f64::from(f32::from_le_bytes(*v))).collect();
                        let dot = |a: &[f64], b: &[f64]| {
                            std::iter::zip(a, b).map(|(a, b)| a * b).sum::<f64>()
                        };
                        let cosine =
                            dot(&mine, wanted) / (dot(&mine, &mine) * dot(wanted, wanted)).sqrt();
                        let case = format!("coded {coded} seat {seat} of {seats} step {step}");
                        let token = pick.record[0];
                        let share = pick.share;
                        eprintln!("nano head {case}: {token} cosine {cosine:.6} share {share:?}");
                        assert_eq!(Some(token as usize), most, "{case}");
                        assert!(cosine >= NEAR, "{case}: {cosine}");
                        readouts.push(bytes);
                    }
                    last = answers
                        .into_iter()
                        .map(|(pick, own)| (pick.record[0], own))
                        .collect();
                }
                match &alone {
                    None => alone = Some(readouts),
                    Some(alone) => {
                        for (step, readouts) in readouts.chunks(seats).enumerate() {
                            for (seat, own) in readouts.iter().enumerate() {
                                assert!(own == &alone[step], "seat {seat} step {step} moved");
                            }
                        }
                    }
                }
            }
        }
    }

    /// **Beside another seat's draft the head goes on from the token that was drawn.** The seats draw so hot that most draws are
    /// not the greedy pick. The first seat's ask drafts for all of them, and what waits for a seat is there for its drawn token
    /// and is the draft that the seat gets alone, behind a prompt, a step and a verify.
    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn a_draft_beside_goes_on_from_the_drawn_token_in_mxfp4() {
        use crate::engine::{MixedRun, SpeculativeRun, StepRow};
        use crate::plugin::nano::CudaNanoEngine;
        use crate::plugin::serving::StepEngine;
        const SEATS: usize = 4;
        const PROMPT: usize = 60;
        const DEPTH: usize = 3;
        const ROUNDS: usize = 24;
        let Some(image) = head_image() else { return };
        let Some(span) = session(MXFP4, Opens::Spanned, [SEATS, 4096], true) else {
            return;
        };
        let mut engine = CudaNanoEngine::of_span(span, SEATS);
        engine.enable_verify(SEATS).unwrap();
        engine.attach_head(&image.head, &image.bytes).unwrap();
        (0..SEATS).for_each(|seat| engine.dflash_take_in(seat));
        // the greedy pick and the draw of each of the last pass's rows, whose seats and positions these are
        let draw = |engine: &mut CudaNanoEngine, rows: &[(usize, usize)]| -> Vec<[u32; 2]> {
            let greedy = engine.greedy_picks(rows.len()).unwrap().unwrap();
            let ask = |(row, &(seat, position)): (usize, &(usize, usize))| {
                let params = SamplingParamsRepr {
                    temperature: 2.,
                    top_p: 1.,
                    top_k: 0,
                    soft_cap: 0.,
                    seed: 1 + seat as u64,
                    position: position as u64,
                };
                (row as u32, params)
            };
            let asks: Vec<_> = rows.iter().enumerate().map(ask).collect();
            let drawn = engine.sampled_picks(&asks).unwrap().unwrap();
            let both = greedy.iter().zip(drawn);
            both.map(|(greedy, drawn)| [greedy[0], drawn[0]]).collect()
        };
        let token = |seat: usize, i: usize| (1000 + (i + 977 * seat) * 7919 % 90_000) as u32;
        let prompts: Vec<Vec<u32>> = (0..SEATS)
            .map(|seat| (0..PROMPT).map(|i| token(seat, i)).collect())
            .collect();
        let run = |(seat, tokens)| MixedRun {
            slot: seat as u32,
            first: 0,
            tokens,
            decode: false,
        };
        let runs: Vec<_> = prompts
            .iter()
            .map(Vec::as_slice)
            .enumerate()
            .map(run)
            .collect();
        let all: Vec<_> = (0..SEATS).collect();
        engine
            .step_prompts(&runs, &all, None)
            .unwrap()
            .whole()
            .unwrap();
        let mut held = [PROMPT; SEATS];
        let mut last = draw(&mut engine, &[0, 1, 2, 3].map(|seat| (seat, PROMPT)));
        let (mut waited, mut other) = (0, 0);
        for round in 0..ROUNDS {
            let mut drafts = vec![Vec::new(); SEATS];
            for seat in 0..SEATS {
                let [greedy, drawn] = last[seat];
                let mut asks = held;
                let mut beside = None;
                if seat > 0 {
                    beside = engine.waits_beside(seat, held[seat], drawn, DEPTH);
                    asks = [0; SEATS];
                    asks[seat] = held[seat];
                }
                let own = engine.dflash_draft(seat as u32, drawn, DEPTH, &asks);
                drafts[seat] = own.unwrap();
                // nobody had asked in the first round
                if seat > 0 && round > 0 {
                    assert_eq!(
                        beside.as_ref(),
                        Some(&drafts[seat]),
                        "round {round} seat {seat}"
                    );
                    waited += 1;
                    other += usize::from(greedy != drawn);
                }
            }
            if round % 3 == 2 {
                let row = |seat: usize| StepRow {
                    slot: seat as u32,
                    token: last[seat][1],
                    position: held[seat] as u32,
                };
                engine
                    .step(&all.iter().map(|&seat| row(seat)).collect::<Vec<_>>(), 1)
                    .unwrap();
                held.iter_mut().for_each(|held| *held += 1);
                last = draw(&mut engine, &[0, 1, 2, 3].map(|seat| (seat, held[seat])));
                continue;
            }
            // one seat's run has no draft
            let runs: Vec<_> = (0..SEATS)
                .map(|seat| {
                    let own = &drafts[seat][..if (round + seat) % 4 == 3 {
                        0
                    } else {
                        drafts[seat].len()
                    }];
                    SpeculativeRun {
                        slot: seat as u32,
                        first: held[seat] as u32,
                        tokens: [&[last[seat][1]], own].concat(),
                    }
                })
                .collect();
            engine.verify_step(&runs).unwrap();
            let rows = runs.iter().flat_map(|run| {
                (1..=run.tokens.len()).map(|n| (run.slot as usize, run.first as usize + n))
            });
            let picks = draw(&mut engine, &rows.collect::<Vec<_>>());
            let (mut picks, mut keeps) = (picks.as_slice(), Vec::new());
            for (seat, run) in runs.iter().enumerate() {
                let (own, rest) = picks.split_at(run.tokens.len());
                picks = rest;
                let right = run.tokens[1..].iter().zip(own);
                let kept = 1 + right.take_while(|(draft, own)| **draft == own[1]).count();
                last[seat] = own[kept - 1];
                held[seat] += kept;
                if run.tokens.len() > 1 {
                    keeps.push((run.slot, kept));
                }
            }
            if !keeps.is_empty() {
                engine.commit_verified(&keeps).unwrap();
            }
        }
        println!(
            "{waited} drafts waited, {other} of them behind a draw that is not the greedy pick"
        );
        assert!(other > waited / 4);
    }

    /// **A seat that drafts tells the text that it tells without.** The seats ask for another number of drafts every round, some
    /// step in between, one never asks and one is let go on its way. Two rounds are sometimes on the cards at once, where the
    /// second reads the picks of the first. A seat that has told its text begins again beside the others.
    fn drafts_change_no_text(file: &str, coded: bool) {
        use crate::emitter::kernels::elementwise::CHAIN_SOURCE_NONE;
        use crate::engine::{ChainPlan, MixedRun, SpeculativeRun, StepRow};
        use crate::nano_arena::side::late::{self, Side};
        use crate::plugin::nano::CudaNanoEngine;
        use crate::plugin::serving::StepEngine;
        const SEATS: usize = 8;
        const ANSWERS: usize = 64;
        const DEPTH: usize = 3;
        const NEVER: usize = 5;
        const LET_GO: usize = 2;
        const LATE: usize = 4;
        let Some(image) = head_image() else { return };
        let Some(span) = session(file, Opens::Spanned, [SEATS, 4096], coded) else {
            return;
        };
        let mut engine = CudaNanoEngine::of_span(span, SEATS);
        // the kept rows go into the states beside the drafts, and one of the two comes late
        let side = if coded { Side::Beside } else { Side::Default };
        late::with(side, || engine.enable_verify(SEATS)).unwrap();
        let count = |seat: usize| match seat % 4 {
            1 => 2049 + 13 * seat,
            2 => 2040 + seat / 4,
            _ => 39 + 97 * seat,
        };
        let begin = |engine: &mut CudaNanoEngine, seats: &[usize]| -> Vec<u32> {
            let prompts: Vec<Vec<u32>> = seats
                .iter()
                .map(|&seat| {
                    let token = |i: usize| (1000 + (i + 977 * seat) * 7919 % 90_000) as u32;
                    (0..count(seat)).map(token).collect()
                })
                .collect();
            let mut picks = vec![0; seats.len()];
            // the chunks of the seats share calls, some of which stop
            for from in (0..).step_by(400) {
                let own = prompts
                    .iter()
                    .enumerate()
                    .filter(|(_, own)| from < own.len());
                let own: Vec<_> = own.collect();
                if own.is_empty() {
                    break;
                }
                let own: Vec<_> = own
                    .into_iter()
                    .map(|(at, own)| (at, seats[at], &own[from..own.len().min(from + 400)]))
                    .collect();
                let runs: Vec<_> = own
                    .iter()
                    .map(|&(_, seat, tokens)| MixedRun {
                        slot: seat as u32,
                        first: from as u32,
                        tokens,
                        decode: false,
                    })
                    .collect();
                let ends = |at: usize, tokens: &[u32]| from + tokens.len() == prompts[at].len();
                let deciding = own.iter().enumerate();
                let deciding: Vec<_> = deciding.filter(|(_, own)| ends(own.0, own.2)).collect();
                let deciding: Vec<_> = deciding.iter().map(|(run, own)| (*run, own.0)).collect();
                let runs_of: Vec<_> = deciding.iter().map(|own| own.0).collect();
                let budget = Some(std::time::Duration::from_millis(5));
                while engine
                    .step_prompts(&runs, &runs_of, budget)
                    .unwrap()
                    .stopped()
                {}
                let answers = engine
                    .greedy_picks(runs_of.len())
                    .unwrap()
                    .unwrap_or_default();
                for ((_, at), pick) in deciding.iter().zip(answers) {
                    picks[*at] = pick[0];
                }
            }
            picks
        };
        let row = |seat: usize, text: &[u32]| StepRow {
            slot: seat as u32,
            token: text[text.len() - 1],
            position: (count(seat) + text.len() - 1) as u32,
        };
        let mut plain = Vec::new();
        for seat in 0..SEATS {
            let mut text = begin(&mut engine, &[seat]);
            while text.len() < ANSWERS {
                engine.step(&[row(seat, &text)], 1).unwrap();
                text.push(engine.greedy_picks(1).unwrap().unwrap()[0][0]);
            }
            plain.push(text);
        }
        copies_change_no_text(&mut engine, &plain, &begin, &count);
        engine.attach_head(&image.head, &image.bytes).unwrap();
        let all: Vec<_> = (0..SEATS).collect();
        for &seat in &all {
            engine.dflash_take_in(seat);
        }
        let mut texts: Vec<Vec<u32>> = begin(&mut engine, &all)
            .into_iter()
            .map(|own| vec![own])
            .collect();
        let (mut again, mut proposed, mut right) = (0, 0, 0);
        for round in 0_usize.. {
            for seat in 0..SEATS {
                if texts[seat].len() < ANSWERS {
                    continue;
                }
                let own = &texts[seat][..ANSWERS];
                let same = own
                    .iter()
                    .zip(&plain[seat])
                    .take_while(|(a, b)| a == b)
                    .count();
                assert_eq!(same, ANSWERS, "coded {coded} seat {seat} differs at {same}");
                if again < 3 {
                    again += 1;
                    engine.dflash_take_in(seat);
                    texts[seat] = begin(&mut engine, &[seat]);
                }
            }
            let live: Vec<_> = (0..SEATS)
                .filter(|&seat| texts[seat].len() < ANSWERS)
                .collect();
            if live.is_empty() {
                break;
            }
            if round == 9 {
                engine.dflash_let_go(LET_GO);
                assert!(
                    !engine.dflash_can_draft(LET_GO, row(LET_GO, &texts[LET_GO]).position as usize)
                );
            }
            if round % 7 == 6 {
                let rows: Vec<_> = live.iter().map(|&seat| row(seat, &texts[seat])).collect();
                let first = engine.submit_picks(&rows, None, &[], 0).unwrap();
                let mut next = rows.clone();
                next.iter_mut().for_each(|own| own.position += 1);
                // the last seat of the second round has a token of the host's own
                let mut sources: Vec<_> = (0..rows.len() as u32).collect();
                let last = live[live.len() - 1];
                let known = plain[last][texts[last].len()];
                sources[rows.len() - 1] = CHAIN_SOURCE_NONE;
                next[rows.len() - 1].token = known;
                let plan = ChainPlan {
                    previous_slot: 0,
                    sources,
                };
                let second = engine.submit_picks(&next, Some(plan), &[], 1).unwrap();
                for (slot, flight) in [first, second].iter().enumerate() {
                    let picks = engine.collect_picks(flight, slot).unwrap();
                    for (&seat, pick) in live.iter().zip(picks) {
                        texts[seat].push(pick[0]);
                    }
                }
                continue;
            }
            let steps = |seat: usize| (round + seat) % 5 == 4;
            let mut held = vec![0; SEATS];
            for seat in 0..SEATS {
                held[seat] = row(seat, &texts[seat]).position as usize;
            }
            let mut runs = Vec::new();
            for &seat in live.iter().filter(|&&seat| !steps(seat)) {
                let last = row(seat, &texts[seat]);
                let mut tokens = vec![last.token];
                if seat != NEVER && engine.dflash_can_draft(seat, held[seat]) {
                    let depth = 1 + (round + seat) % DEPTH;
                    let drafts = engine
                        .dflash_draft(last.slot, last.token, depth, &held)
                        .unwrap();
                    assert!(
                        drafts.len() <= depth,
                        "seat {seat}: more drafts than {depth}"
                    );
                    tokens.extend(drafts);
                }
                runs.push(SpeculativeRun {
                    slot: last.slot,
                    first: last.position,
                    tokens,
                });
            }
            if !runs.is_empty() {
                engine.verify_step(&runs).unwrap();
                let total = runs.iter().map(|run| run.tokens.len()).sum();
                let picks = engine.greedy_picks(total).unwrap().unwrap();
                let mut picks = picks.iter().map(|pick| pick[0]);
                let mut keeps = Vec::new();
                for run in &runs {
                    let picks: Vec<_> = picks.by_ref().take(run.tokens.len()).collect();
                    let drafts = run.tokens[1..].iter().zip(&picks);
                    let kept = 1 + drafts.take_while(|(draft, pick)| draft == pick).count();
                    (proposed, right) = (proposed + run.tokens.len() - 1, right + kept - 1);
                    texts[run.slot as usize].extend(&picks[..kept]);
                    if run.tokens.len() > 1 {
                        keeps.push((run.slot, kept));
                    }
                }
                if !keeps.is_empty() {
                    engine.commit_verified(&keeps).unwrap();
                }
            }
            let rows: Vec<_> = live.iter().filter(|&&seat| steps(seat)).collect();
            let rows: Vec<_> = rows.iter().map(|&&seat| row(seat, &texts[seat])).collect();
            if !rows.is_empty() {
                engine.step(&rows, 1).unwrap();
                let picks = engine.greedy_picks(rows.len()).unwrap().unwrap();
                for (own, pick) in rows.iter().zip(picks) {
                    texts[own.slot as usize].push(pick[0]);
                }
            }
        }
        println!("coded {coded}: {right} of {proposed} drafts were right");
        assert!(right > 0 && right < proposed);
        // a seat that may draft again in the middle of its text drafts the same tokens whatever its blocks held before
        let alone = |engine: &mut CudaNanoEngine, seat: usize, text: &mut Vec<u32>| {
            let mut drafted = Vec::new();
            for _ in 0..12 {
                let last = row(seat, text);
                let mut held = vec![0; SEATS];
                held[seat] = last.position as usize;
                let drafts = engine
                    .dflash_draft(last.slot, last.token, DEPTH, &held)
                    .unwrap();
                let mut tokens = vec![last.token];
                tokens.extend(&drafts);
                let rows = tokens.len();
                let run = SpeculativeRun {
                    slot: last.slot,
                    first: last.position,
                    tokens,
                };
                engine.verify_step(&[run]).unwrap();
                let picks = engine.greedy_picks(rows).unwrap().unwrap();
                let right = drafts.iter().zip(&picks);
                let kept = 1 + right.take_while(|(draft, pick)| **draft == pick[0]).count();
                text.extend(picks[..kept].iter().map(|pick| pick[0]));
                if rows > 1 {
                    engine.commit_verified(&[(last.slot, kept)]).unwrap();
                }
                drafted.push(drafts);
            }
            drafted
        };
        let behind = [0, 1].map(|turn| {
            engine.dflash_take_in(LATE);
            if turn > 0 {
                // the head's rows of a longer draft lie where the next request has none
                let mut text = begin(&mut engine, &[LATE]);
                alone(&mut engine, LATE, &mut text);
            }
            engine.dflash_let_go(LATE);
            let mut text = begin(&mut engine, &[LATE]);
            for at in 0..8 {
                if at == 4 {
                    engine.dflash_take_in(LATE);
                }
                engine.step(&[row(LATE, &text)], 1).unwrap();
                text.push(engine.greedy_picks(1).unwrap().unwrap()[0][0]);
            }
            let held = row(LATE, &text).position as usize;
            assert!(
                engine.dflash_can_draft(LATE, held),
                "no draft in the middle of a text"
            );
            let drafted = alone(&mut engine, LATE, &mut text);
            let told = text.len().min(ANSWERS);
            assert_eq!(text[..told], plain[LATE][..told], "turn {turn}");
            drafted
        });
        assert!(behind[0].iter().any(|own| !own.is_empty()));
        assert_eq!(behind[0], behind[1], "a block told of its former rows");
    }

    /// **The head reads a prompt the same however it is cut**: whole, whose slices read the experts together, in chunks of one
    /// block, and in short ones beside another seat. Behind each the seats draft the same tokens, past the positions that a row
    /// attends to too, and as sure of them.
    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn the_head_reads_a_prompt_the_same_however_it_is_cut_in_mxfp4() {
        use crate::engine::{MixedRun, SpeculativeRun};
        use crate::plugin::nano::CudaNanoEngine;
        use crate::plugin::serving::StepEngine;
        const SEATS: usize = 3;
        const PROMPT: usize = 7_000;
        const ROUNDS: usize = 24;
        let Some(image) = head_image() else { return };
        let opened = session(MXFP4, Opens::Spanned, [SEATS, 8192], true);
        let Some(span) = opened else { return };
        let mut engine = CudaNanoEngine::of_span(span, SEATS);
        engine.enable_verify(SEATS).unwrap();
        engine.attach_head(&image.head, &image.bytes).unwrap();
        // a text with something to say about the next word: a run of tokens that comes again
        let token = |i: usize| (1000 + (i % 900 + i / 2700) * 7919 % 90_000) as u32;
        let prompt: Vec<_> = (0..PROMPT).map(token).collect();
        let run = |seat: usize, first: usize, end: usize| MixedRun {
            slot: seat as u32,
            first: first as u32,
            tokens: &prompt[first..end],
            decode: false,
        };
        let mut first = [0; SEATS];
        for (seat, width) in [(0, PROMPT), (1, 2048)] {
            for from in (0..PROMPT).step_by(width) {
                let end = PROMPT.min(from + width);
                engine
                    .step_prompts(&[run(seat, from, end)], &[0], None)
                    .unwrap()
                    .whole()
                    .unwrap();
            }
            first[seat] = engine.greedy_picks(1).unwrap().unwrap()[0][0];
        }
        // the short chunks share their calls with those of a seat that starts again and again
        for from in (0..PROMPT).step_by(700) {
            let end = PROMPT.min(from + 700);
            engine.dflash_take_in(1);
            let runs = [run(1, 0, 90), run(2, from, end)];
            engine
                .step_prompts(&runs, &[1], None)
                .unwrap()
                .whole()
                .unwrap();
            first[2] = engine.greedy_picks(1).unwrap().unwrap()[0][0];
        }
        // the second seat reads its chunks once more behind that
        for from in (0..PROMPT).step_by(2048) {
            let end = PROMPT.min(from + 2048);
            engine
                .step_prompts(&[run(1, from, end)], &[0], None)
                .unwrap()
                .whole()
                .unwrap();
        }
        assert_eq!(first, [first[0]; SEATS]);
        let (mut last, mut held, mut drafted) = (first[0], PROMPT, 0);
        for round in 0..ROUNDS {
            let drafts = [0, 1, 2].map(|seat| {
                let mut asks = [0; SEATS];
                asks[seat] = held;
                engine.dflash_draft(seat as u32, last, 3, &asks).unwrap()
            });
            assert_eq!(
                drafts,
                [0; SEATS].map(|_| drafts[0].clone()),
                "round {round}"
            );
            drafted += drafts[0].len();
            let tokens = [&[last][..], &drafts[0]].concat();
            let runs = [0, 1, 2].map(|seat| SpeculativeRun {
                slot: seat,
                first: held as u32,
                tokens: tokens.clone(),
            });
            engine.verify_step(&runs).unwrap();
            let picks = engine.greedy_picks(SEATS * tokens.len()).unwrap().unwrap();
            let right = tokens[1..].iter().zip(&picks);
            let kept = 1 + right.take_while(|(draft, pick)| **draft == pick[0]).count();
            if tokens.len() > 1 {
                engine
                    .commit_verified(&[(0, kept), (1, kept), (2, kept)])
                    .unwrap();
            }
            (last, held) = (picks[kept - 1][0], held + kept);
        }
        let told = held - PROMPT;
        println!("{drafted} tokens drafted in {ROUNDS} rounds, {told} written");
        assert!(drafted > 0 && told > ROUNDS);
    }

    /// **A seat that goes on behind its first row drafts**: from a page, and where its last request stood, whether the host let
    /// that request go or not. The head starts with the rows that the seat gets then, and the text stays that of a prompt read
    /// whole. The seat can draft in every round; what the head proposes may still be nothing, where it is unsure, so tokens
    /// are asked for behind a page and behind rows that repeat.
    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn a_seat_that_goes_on_drafts_again() {
        use crate::engine::{MixedRun, SpeculativeRun};
        use crate::plugin::nano::CudaNanoEngine;
        use crate::plugin::serving::{StepEngine, put_page, take_page};
        const PAGE: usize = 672;
        const PROMPT: usize = 700;
        const ANSWERS: usize = 24;
        let Some(image) = head_image() else { return };
        let Some(span) = session(MXFP4, Opens::Spanned, [1, 4096], true) else {
            return;
        };
        let mut engine = CudaNanoEngine::of_span(span, 1);
        engine.enable_verify(1).unwrap();
        engine.attach_head(&image.head, &image.bytes).unwrap();
        let prompt: Vec<_> = (0..PROMPT)
            .map(|i| (1000 + i * 7919 % 90_000) as u32)
            .collect();
        // the pick behind some rows of a prompt
        let read = |engine: &mut CudaNanoEngine, first: usize, tokens: &[u32]| {
            let run = MixedRun {
                slot: 0,
                first: first as u32,
                tokens,
                decode: false,
            };
            engine
                .step_prompts(&[run], &[0], None)
                .unwrap()
                .whole()
                .unwrap();
            engine.greedy_picks(1).unwrap().unwrap()[0][0]
        };
        // the answer that begins with `token` at `position`, the tokens drafted for it, and where the seat stands then
        let tell = |engine: &mut CudaNanoEngine, position: usize, token: u32| {
            let (mut text, mut drafts) = (vec![token], 0);
            while text.len() < ANSWERS {
                let held = position + text.len() - 1;
                assert!(engine.dflash_can_draft(0, held), "behind {held} rows");
                let mut tokens = vec![text[text.len() - 1]];
                tokens.extend(engine.dflash_draft(0, tokens[0], 2, &[held]).unwrap());
                drafts += tokens.len() - 1;
                let run = SpeculativeRun {
                    slot: 0,
                    first: held as u32,
                    tokens: tokens.clone(),
                };
                engine.verify_step(&[run]).unwrap();
                let picks = engine.greedy_picks(tokens.len()).unwrap().unwrap();
                let right = tokens[1..].iter().zip(&picks);
                let kept = 1 + right.take_while(|(draft, pick)| **draft == pick[0]).count();
                text.extend(picks[..kept].iter().map(|pick| pick[0]));
                if tokens.len() > 1 {
                    engine.commit_verified(&[(0, kept)]).unwrap();
                }
            }
            let held = position + text.len() - 1;
            text.truncate(ANSWERS);
            (text, drafts, held)
        };
        engine.dflash_take_in(0);
        read(&mut engine, 0, &prompt[..PAGE]);
        let page = take_page(&engine, 0).unwrap();
        let first = read(&mut engine, PAGE, &prompt[PAGE..]);
        let (whole, drafts, _) = tell(&mut engine, PROMPT, first);
        assert!(drafts > 0);
        for let_go in [false, true] {
            // the next request of the seat begins, and attaches
            let begins = |engine: &mut CudaNanoEngine| {
                if let_go {
                    engine.dflash_let_go(0);
                }
                engine.dflash_take_in(0);
            };
            begins(&mut engine);
            put_page(&mut engine, 0, &page, PAGE).unwrap();
            assert!(!engine.dflash_can_draft(0, PAGE), "of the request before");
            let first = read(&mut engine, PAGE, &prompt[PAGE..]);
            let (text, drafts, mut held) = tell(&mut engine, PROMPT, first);
            assert_eq!(text, whole, "let go: {let_go}");
            assert!(drafts > 0, "from a page, let go: {let_go}");
            // the ones behind it go on where the one before ended: rows that are all unlike, and eight that repeat
            let repeat: Vec<_> = prompt[..8].iter().copied().cycle().take(40).collect();
            let [unlike, alike] = [&prompt[..40], &repeat[..]].map(|rows| {
                begins(&mut engine);
                let first = read(&mut engine, held, rows);
                let (_, drafts, stands) = tell(&mut engine, held + rows.len(), first);
                held = stands;
                drafts
            });
            eprintln!(
                "let go: {let_go}: {drafts} tokens drafted from a page, {unlike} behind unlike rows, {alike} behind rows that \
                 repeat"
            );
            assert!(alike > 0, "behind a request, let go: {let_go}");
        }
    }

    /// **A round that draws its picks on the card draws what a round alone draws.** Every seat runs twice: a round at a time,
    /// its picks from the kept scores, and with a round always queued behind the one that runs, which reads that one's picks.
    /// The rounds go greedy, every second seat drawn, every seat drawn and every seat drawn under a soft-cap, in turn.
    fn chained_draws_are_the_draws_alone(file: &str, coded: bool) {
        use crate::engine::{ChainPlan, MixedRun, StepRow};
        use crate::plugin::nano::CudaNanoEngine;
        use crate::plugin::serving::StepEngine;
        const SEATS: usize = 6;
        const TURNS: usize = 32;
        let Some(span) = session(file, Opens::Spanned, [2 * SEATS, 1024], coded) else {
            return;
        };
        let mut engine = CudaNanoEngine::of_span(span, 2 * SEATS);
        let count = |seat: usize| 39 + 31 * (seat % SEATS);
        let mut first = [0; 2 * SEATS];
        for (seat, first) in first.iter_mut().enumerate() {
            let token = |i: usize| (1000 + (i + 977 * (seat % SEATS)) * 7919 % 90_000) as u32;
            let tokens: Vec<u32> = (0..count(seat)).map(token).collect();
            let run = MixedRun {
                slot: seat as u32,
                first: 0,
                tokens: &tokens,
                decode: false,
            };
            engine
                .step_prompts(&[run], &[0], None)
                .unwrap()
                .whole()
                .unwrap();
            *first = engine.greedy_picks(1).unwrap().unwrap()[0][0];
        }
        let draws = |turn: usize| -> Vec<(u32, SamplingParamsRepr)> {
            let drawn = |row: &usize| turn % 4 > 1 || turn % 4 == 1 && row % 2 == 1;
            let params = |row: usize| SamplingParamsRepr {
                temperature: [0.7, 1.0, 1.3][row % 3],
                top_p: [0.95, 0.8][row % 2],
                top_k: [0, 40, 5][row % 3],
                soft_cap: if turn % 4 == 3 { 30.0 } else { 0.0 },
                seed: 0x9E37_79B9 + row as u64,
                position: turn as u64,
            };
            let rows = (0..SEATS).filter(drawn);
            rows.map(|row| (row as u32, params(row))).collect()
        };
        let rows = |from: usize, turn: usize, tokens: &[u32]| -> Vec<StepRow> {
            let row = |(row, &token): (usize, &u32)| StepRow {
                slot: (from + row) as u32,
                token,
                position: (count(row) + turn) as u32,
            };
            tokens.iter().enumerate().map(row).collect()
        };
        let mut alone: Vec<Vec<[u32; 4]>> = Vec::new();
        let mut tokens = first[..SEATS].to_vec();
        for turn in 0..TURNS {
            engine.step(&rows(0, turn, &tokens), 1).unwrap();
            let mut picks = engine.greedy_picks(SEATS).unwrap().unwrap();
            let draws = draws(turn);
            if !draws.is_empty() {
                let drawn = engine.sampled_picks(&draws).unwrap().unwrap();
                for ((row, _), pick) in draws.iter().zip(drawn) {
                    picks[*row as usize] = pick;
                }
            }
            tokens = picks.iter().map(|pick| pick[0]).collect();
            alone.push(picks);
        }
        let mut flight = engine.submit_picks(&rows(SEATS, 0, &first[SEATS..]), None, &draws(0), 0);
        for (turn, alone) in alone.iter().enumerate() {
            let behind = (turn + 1 < TURNS).then(|| {
                let plan = ChainPlan {
                    previous_slot: turn % 2,
                    sources: (0..SEATS as u32).collect(),
                };
                let rows = rows(SEATS, turn + 1, &[0; SEATS]);
                engine.submit_picks(&rows, Some(plan), &draws(turn + 1), (turn + 1) % 2)
            });
            let picks = engine.collect_picks(&flight.unwrap(), turn % 2).unwrap();
            assert_eq!(&picks, alone, "coded {coded} turn {turn}");
            let Some(behind) = behind else { break };
            flight = behind;
        }
        println!("coded {coded}: {TURNS} rounds of {SEATS} seats draw the same alone and chained");
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn chained_draws_are_the_draws_alone_in_mxfp4() {
        for coded in [true, false] {
            chained_draws_are_the_draws_alone(MXFP4, coded);
        }
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (50 GB)"]
    fn chained_draws_are_the_draws_alone_in_q3() {
        for coded in [true, false] {
            chained_draws_are_the_draws_alone("UD-Q3_K_XL", coded);
        }
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (27 GB)"]
    fn chained_draws_are_the_draws_alone_in_iq2() {
        for coded in [true, false] {
            chained_draws_are_the_draws_alone("UD-IQ2_XXS", coded);
        }
    }

    /// Runs of every width that a card's verify may have, whose tokens are the text's own up to a wrong one, side by side: the
    /// kept rows leave the state that the rows alone leave, so the texts stay `plain`.
    fn copies_change_no_text(
        engine: &mut crate::plugin::nano::CudaNanoEngine,
        plain: &[Vec<u32>],
        begin: &impl Fn(&mut crate::plugin::nano::CudaNanoEngine, &[usize]) -> Vec<u32>,
        count: &impl Fn(usize) -> usize,
    ) {
        use crate::engine::SpeculativeRun;
        use crate::plugin::serving::StepEngine;
        const MOST: usize = 16;
        // the most rows of a call
        const CALL: usize = 64;
        let all: Vec<_> = (0..plain.len()).collect();
        let firsts = begin(engine, &all);
        for (first, plain) in firsts.iter().zip(plain) {
            assert_eq!(*first, plain[0]);
        }
        let mut told = vec![1; plain.len()];
        let mut seen = [false; MOST];
        for round in 0.. {
            let (mut runs, mut room) = (Vec::new(), CALL);
            for (seat, plain) in plain.iter().enumerate() {
                let left = &plain[told[seat] - 1..plain.len() - 1];
                let wide = (1 + (5 * round + 3 * seat) % MOST).min(left.len());
                if wide == 0 || wide > room {
                    continue;
                }
                room -= wide;
                seen[wide - 1] = true;
                let mut tokens = left[..wide].to_vec();
                // half of the runs have a wrong token, at any place behind the first
                if wide > 1 && (round + seat) % 2 == 0 {
                    tokens[1 + round % (wide - 1)] ^= 1;
                }
                runs.push(SpeculativeRun {
                    slot: seat as u32,
                    first: (count(seat) + told[seat] - 1) as u32,
                    tokens,
                });
            }
            if runs.is_empty() {
                break;
            }
            engine.verify_step(&runs).unwrap();
            let total = runs.iter().map(|run| run.tokens.len()).sum();
            let picks = engine.greedy_picks(total).unwrap().unwrap();
            let mut picks = picks.iter().map(|pick| pick[0]);
            let mut keeps = Vec::new();
            for run in &runs {
                let seat = run.slot as usize;
                let picks: Vec<_> = picks.by_ref().take(run.tokens.len()).collect();
                let right = run.tokens[1..].iter().zip(&picks);
                let kept = 1 + right.take_while(|(token, pick)| token == pick).count();
                let own = &plain[seat][told[seat]..][..kept];
                assert_eq!(
                    &picks[..kept],
                    own,
                    "seat {seat} behind {} rows of {}",
                    told[seat],
                    run.tokens.len()
                );
                told[seat] += kept;
                if run.tokens.len() > 1 {
                    keeps.push((run.slot, kept));
                }
            }
            if !keeps.is_empty() {
                engine.commit_verified(&keeps).unwrap();
            }
        }
        assert_eq!(seen, [true; MOST]);
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (50 GB)"]
    fn drafts_change_no_text_in_q3() {
        for coded in [true, false] {
            drafts_change_no_text("UD-Q3_K_XL", coded);
        }
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (27 GB)"]
    fn drafts_change_no_text_in_iq2() {
        for coded in [true, false] {
            drafts_change_no_text("UD-IQ2_XXS", coded);
        }
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn drafts_change_no_text_in_mxfp4() {
        for coded in [true, false] {
            drafts_change_no_text(MXFP4, coded);
        }
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn rounds_keep_the_bits_of_their_rows_in_mxfp4() {
        for coded in [true, false] {
            rounds_keep_the_bits_of_their_rows(MXFP4, coded);
        }
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (50 GB)"]
    fn rounds_keep_the_bits_of_their_rows_in_q3() {
        for coded in [true, false] {
            rounds_keep_the_bits_of_their_rows("UD-Q3_K_XL", coded);
        }
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn rounds_keep_the_bits_of_their_rows_in_q4() {
        for coded in [true, false] {
            rounds_keep_the_bits_of_their_rows("UD-Q4_K_XL-00001-of-00002", coded);
        }
    }

    #[test]
    #[ignore = "opens card 0 and loads the whole model (27 GB)"]
    fn rounds_keep_the_bits_of_their_rows_in_iq2() {
        for coded in [true, false] {
            rounds_keep_the_bits_of_their_rows("UD-IQ2_XXS", coded);
        }
    }

    /// Prompts of several seats leave in the passes they share what each leaves alone: the scores of its last row and of the
    /// decode row behind it. So they do on both sides of the position from which the index selects, and where the call stops
    /// between two operators for decode rows of two more seats, which keep their bits too. A call that is given up leaves its
    /// seats where they stood, and a seat that met no number is lost alone. A prompt's chunks may have any length.
    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn prompts_share_passes_that_stop_and_keep_their_bits() {
        use crate::nano_arena::{SpanRow, SpanToken};
        use std::hash::{DefaultHasher, Hash, Hasher};
        use std::time::{Duration, Instant};
        const SHORT: usize = 32;
        const DECODING: [usize; 2] = [SHORT, SHORT + 1];
        let Some(mut span) = session(MXFP4, Opens::Whole, [SHORT + 2, 4096], true) else {
            return;
        };
        let hash = |span: &NanoSpan, row: usize| {
            let scores = span.scores(row).unwrap();
            if scores.iter().any(|score| score.is_nan()) {
                assert!(scores.iter().all(|score| score.is_nan()));
                return None;
            }
            let mut hash = DefaultHasher::new();
            scores
                .iter()
                .for_each(|score| score.to_bits().hash(&mut hash));
            Some(hash.finish())
        };
        let walk =
            |span: &mut NanoSpan, chunks: &[(usize, Vec<RowToken>)], scored: &[usize], budget| {
                let chunks = chunks.iter().map(|(seat, tokens)| SeatRows {
                    seat: *seat,
                    tokens,
                });
                span.prompt(&chunks.collect::<Vec<_>>(), scored, budget)
                    .unwrap()
            };
        // One decode row of each seat, and the scores of each.
        let step = |span: &mut NanoSpan, seats: &[usize], token: &dyn Fn(usize) -> u32| -> Vec<_> {
            let row = |&seat: &usize| SpanRow {
                seat,
                position: span.position(seat),
                token: SpanToken::Id(token(seat)),
            };
            let rows: Vec<_> = seats.iter().map(row).collect();
            span.step(&rows).unwrap();
            (0..seats.len()).map(|row| hash(span, row)).collect()
        };
        let next = |seat: usize| 7000 + seat as u32;
        let start = |span: &mut NanoSpan, seat: usize, behind: usize| {
            span.reset(seat).unwrap();
            if behind > 0 {
                assert!(!walk(span, &[(seat, prompt(seat, behind))], &[], None));
            }
        };
        // The decode rows that run between two walks, each seat's alone.
        let decoding = |turn: usize| move |_: usize| 9000 + 13 * turn as u32;
        let decoded = DECODING.map(|seat| {
            start(&mut span, seat, 50);
            let steps = (0..400).map(|turn| step(&mut span, &[seat], &decoding(turn))[0]);
            steps.collect::<Vec<_>>()
        });
        // A seat whose state holds no number, between two healthy ones.
        let chunks = [0, 1, 2].map(|seat| (seat, prompt(seat, 90)[50..].to_vec()));
        for budget in [None, Some(Duration::ZERO)] {
            let mut left = Vec::new();
            for spoilt in [false, true] {
                (0..3).for_each(|seat| start(&mut span, seat, 50));
                if spoilt {
                    span.ask(|stage: &mut NanoSession| stage.seats().spoil(1))
                        .unwrap();
                }
                while walk(&mut span, &chunks, &[0, 1, 2], budget) {}
                left.push([0, 1, 2].map(|row| hash(&span, row)));
            }
            assert!(left[0].iter().all(Option::is_some));
            assert_eq!(left[1], [left[0][0], None, left[0][2]]);
        }
        // How many positions each seat has behind it, and how many its chunk has.
        let calls: [Vec<(usize, usize)>; 6] = [
            vec![(0, 700)],
            vec![(0, 39), (0, 1), (100, 64), (1000, 300)],
            vec![(2048, 30), (2500, 200), (0, 7), (3000, 1)],
            vec![(1900, 300), (0, 39)],
            vec![(0, 39), (0, 700), (0, 2138), (0, 2045)],
            vec![(0, 39); SHORT],
        ];
        for call in &calls {
            let rows: usize = call.iter().map(|(_, rows)| rows).sum();
            let chunk = |(seat, &(behind, rows)): (usize, &(usize, usize))| {
                (seat, prompt(seat, behind + rows)[behind..].to_vec())
            };
            let chunks: Vec<_> = call.iter().enumerate().map(chunk).collect();
            let seats: Vec<_> = (0..call.len()).collect();
            let mut spent = 0.;
            let mut alone = Vec::new();
            for (seat, &(behind, _)) in call.iter().enumerate() {
                start(&mut span, seat, behind);
                let begun = Instant::now();
                walk(&mut span, &chunks[seat..=seat], &[0], None);
                spent += begun.elapsed().as_secs_f64() * 1e3;
                let last = hash(&span, 0);
                alone.push([last, step(&mut span, &[seat], &next)[0]]);
                assert!(alone[seat].iter().all(Option::is_some));
            }
            let budgets = [None, Some(0), Some(24), Some(75)];
            let budgets = budgets.map(|ms| ms.map(Duration::from_millis));
            let stops = call.len() <= span.copies();
            for budget in budgets.into_iter().take(if stops { 4 } else { 1 }) {
                for (seat, &(behind, _)) in call.iter().enumerate() {
                    start(&mut span, seat, behind);
                }
                // Not every chunk of a call ends its prompt.
                let scored: Vec<_> = seats
                    .iter()
                    .copied()
                    .step_by(1 + usize::from(budget.is_some()))
                    .collect();
                if budget.is_some() {
                    DECODING.iter().for_each(|&seat| start(&mut span, seat, 50));
                    // Given up by the word of a seat, and then by another call.
                    for _ in 0..7 {
                        assert!(walk(&mut span, &chunks, &scored, Some(Duration::ZERO)));
                    }
                    span.leave_prompt(call.len() - 1).unwrap();
                    for _ in 0..3 {
                        assert!(walk(&mut span, &chunks[..1], &[], Some(Duration::ZERO)));
                    }
                    if call.len() == 1 {
                        span.leave_prompt(0).unwrap();
                    }
                }
                let begun = Instant::now();
                let (mut turn, mut longest) = (0, 0.);
                let mut since = begun;
                while walk(&mut span, &chunks, &scored, budget) {
                    for (steps, own) in
                        decoded
                            .iter()
                            .zip(step(&mut span, &DECODING, &decoding(turn)))
                    {
                        assert!(own == steps[turn], "decode row {turn} beside {call:?}");
                    }
                    let gap = since.elapsed().as_secs_f64() * 1e3;
                    (since, longest) = (Instant::now(), f64::max(longest, gap));
                    turn += 1;
                }
                let took = begun.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "{rows} rows of {} seats under {budget:?}: {took:.0} ms with {turn} rounds between, the longest {longest:.0} ms; one after another {spent:.0} ms",
                    call.len()
                );
                assert_eq!(turn > 0, budget.is_some());
                for (row, &seat) in scored.iter().enumerate() {
                    assert!(
                        hash(&span, row) == alone[seat][0],
                        "the last of seat {seat}, {call:?}, {budget:?}"
                    );
                }
                for (seat, own) in step(&mut span, &seats, &next).into_iter().enumerate() {
                    assert!(
                        own == alone[seat][1],
                        "behind seat {seat}, {call:?}, {budget:?}"
                    );
                }
            }
        }
        // A prompt leaves the same however long its chunks are: a served one takes whole blocks on one card, half ones on a span.
        let long = prompt(0, 4000);
        let left = [256, 1024, 2048].map(|chunk| {
            span.reset(0).unwrap();
            for own in long.chunks(chunk) {
                assert!(!walk(&mut span, &[(0, own.to_vec())], &[0], None));
            }
            [hash(&span, 0), step(&mut span, &[0], &next)[0]]
        });
        assert!(left[0].iter().all(Option::is_some));
        assert_eq!(left, [left[0]; 3]);
    }

    /// Every score of every decode step of the whole model has the bits that the same launches leave one by one. The
    /// second prompt lets the index choose the positions that a row attends to.
    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn a_recorded_step_has_the_scores_of_its_launches_one_by_one() {
        const STEPS: usize = 12;
        let Some(mut session) = session(MXFP4, Opens::Whole, [1, 4096], true) else {
            return;
        };
        let run = |count: usize, session: &mut NanoSpan| {
            load(session, 0, &prompt(0, count));
            let step = |_| {
                let token = picks(session)[0];
                pass(session, &[(0, ids([token]))]);
                (token, bits(session, 0))
            };
            (0..STEPS).map(step).collect::<Vec<(u32, Vec<u32>)>>()
        };
        let recorded = session.ask(|stage| Ok(stage.parts.iter().all(|part| part.graph.is_some())));
        assert!(recorded.unwrap().into_iter().all(|whole| whole));
        let recorded = [39, 2100].map(|count| run(count, &mut session));
        let forget = |stage: &mut NanoSession| {
            stage.parts.iter_mut().for_each(|part| part.graph = None);
            Ok(())
        };
        session.ask(forget).unwrap();
        let queued = [39, 2100].map(|count| run(count, &mut session));
        for (recorded, queued) in recorded.iter().zip(&queued) {
            for (step, (a, b)) in recorded.iter().zip(queued).enumerate() {
                assert_eq!(a.0, b.0, "token of step {step}");
                let other = a.1.iter().zip(&b.1).filter(|(a, b)| a != b).count();
                assert_eq!(other, 0, "scores of step {step} with other bits");
            }
        }
    }

    /// The picks over the tops of a long row are those of a walk over every score, on what the model itself writes for a text
    /// of this crate: the last rows of prompts of 30,000, 100,000 and 200,000 tokens, and the decode rows behind each.
    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn a_long_texts_picks_are_those_of_every_score_in_mxfp4() {
        use crate::nano_arena::{SpanRow, SpanToken};
        use crate::nano_attention::checked;
        use tenta_tokenizer::{AddedTokens, EncodeOptions, SpecialTokenParsing};
        const LENGTHS: [usize; 3] = [30_000, 100_000, 200_000];
        const LAST: usize = 600;
        const STEPS: usize = 4;
        let opened = session(MXFP4, Opens::Spanned, [1, LENGTHS[2] + 64], true);
        let Some(mut span) = opened else {
            return;
        };
        let text = {
            let path = format!("whole/NemoChonk-Nano-95B-A7B-Preview-{MXFP4}.gguf");
            let mut admission = ModelAdmissionBody::prepare();
            let path = tenta_test_models::path(&path);
            assert!(AdmittedModel::admit(&mut admission, path.as_ref()));
            let options = EncodeOptions {
                special_tokens: SpecialTokenParsing::AsText,
                added: AddedTokens::None,
            };
            let tokenizer = admission.model().unwrap().tokenizer().unwrap();
            tokenizer.encode(include_bytes!("plugin/serving.rs"), options)
        };
        let text = text.unwrap();
        assert!(text.len() > LENGTHS[2] + STEPS * LENGTHS.len());
        let forget = |stage: &mut NanoSession| {
            // a recorded row launches nothing that could be compared
            stage.parts.iter_mut().for_each(|part| part.graph = None);
            Ok(())
        };
        span.ask(forget).unwrap();
        let read = |span: &mut NanoSpan, end: usize| {
            let tokens = ids(text[span.position(0)..end].iter().copied());
            let tokens = &tokens;
            assert!(
                !span
                    .prompt(&[SeatRows { seat: 0, tokens }], &[0], None)
                    .unwrap()
            );
            span.settle().unwrap();
        };
        for length in LENGTHS {
            read(&mut span, length - LAST);
            let ((), prompt) = checked::with(|| read(&mut span, length));
            let ((), decode) = checked::with(|| {
                for (step, &id) in text[length..length + STEPS].iter().enumerate() {
                    let row = SpanRow {
                        seat: 0,
                        position: length + step,
                        token: SpanToken::Id(id),
                    };
                    span.step(&[row]).unwrap();
                    span.settle().unwrap();
                }
            });
            println!("{length} tokens: {prompt} prompt rows and {decode} decode rows compared");
            assert!(prompt >= 3 * 8 && decode == 8 * STEPS);
        }
        checked::keep_real_rows();
    }
}
