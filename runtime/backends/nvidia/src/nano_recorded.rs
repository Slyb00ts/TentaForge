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
/// encodings and so share fewer launches.
pub(super) const WORK: usize = 4 << 20;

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
        NanoSeatPlan, NanoSession, NanoSpan, NanoTargetUpload, RowToken, SeatRows,
    };
    use crate::nano_attention::POSITIONS;
    use crate::nano_seats::NanoSeatPlaces;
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
        let (whole, layers) = (60, MODEL.layers);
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
            ends,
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
            session.step_pass(&rows.collect::<Vec<_>>(), true)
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
            let found = round(&mut span, &rows);
            let steps: Vec<usize> = seats.iter().map(|&s| stands[s].unwrap_or(0)).collect();
            let expected = seats.iter().zip(&steps);
            let expected: Vec<_> = expected.map(|(&seat, &step)| alone[seat][step]).collect();
            let wrong = seats.iter().zip(found.iter().zip(&expected));
            let wrong: Vec<_> = wrong.filter(|(_, (a, b))| a != b).map(|(s, _)| s).collect();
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
    #[ignore = "opens card 0 and loads eight layers of UD-Q3_K_XL (10 GB), six times"]
    fn a_late_stream_changes_no_bits() {
        use crate::nano_arena::side::late::{self, Side};
        const SEATS: usize = 32;
        const STEPS: usize = 5;
        const ROWS: [usize; 6] = [1, 2, 3, 4, 8, SEATS];
        for coded in [true, false] {
            // The streams of every row, by the rows of the round and the step.
            let run = |side: Side| -> Option<Vec<Vec<Vec<Vec<u8>>>>> {
                let shape = [SEATS, 4096];
                let open = || session("UD-Q3_K_XL", Opens::Layers(8), shape, coded);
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
    #[ignore = "opens card 0 and loads eight layers of UD-Q3_K_XL (10 GB)"]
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
            let opened = session("UD-Q3_K_XL", Opens::Layers(8), [SEATS, WINDOW], coded);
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
}
