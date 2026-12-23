// =============================================================================
// File: nano_recorded.rs
// Description: The launches of a Nano decode row between its attentions, recorded once and replayed for every row.
// Example: for part in &parts { part.run(&mut ops, &seat, &cache)?; }
// =============================================================================

use super::super::residual;
use super::{NanoOperators, SparseContext};
use crate::driver::StreamKind;
use crate::driver::ffi::CapturedGraph;
use crate::engine::EngineError;
use crate::nano_state::NanoState;
use std::ops::Range;
use std::sync::Mutex;

/// Card memory that the recorded parts of a target on one card are priced at. On the GB10 the nine graphs took 3,866,624
/// bytes for the 557 launches of an MXFP4 row and 4,128,768 for the 661 of `UD-IQ2_XXS`, whose matrices of a layer have more
/// encodings and so share fewer launches.
pub(super) const WORK: usize = 4 << 20;

/// One part of a decode row. Its launches, their arguments and their order are the same for every token and position, so
/// a card that chooses its own experts replays them as one graph. What moves with the position is the attention behind it.
pub(super) struct RowPart {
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
        seat: &NanoState,
        cache: &SparseContext,
        layers: &Range<usize>,
    ) -> Result<Vec<Self>, EngineError> {
        let parts = residual::parts(layers.clone())
            .ok_or("invalid Nano parts")?
            .into_iter();
        let mut parts: Vec<_> = parts
            .map(|(turns, attention)| Self {
                turns,
                attention,
                graph: None,
            })
            .collect();
        if ops.experts.chooses() && !crate::diagnostics::kernel_profile_on() {
            let card = ops.weights.buffers[0].card().clone();
            let stream = card.create_stream(StreamKind::blocking())?;
            for part in &mut parts {
                let recorded = stream.record(|| part.queue(ops, seat, cache))?;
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
        seat: &NanoState,
        cache: &SparseContext,
    ) -> Result<(), EngineError> {
        match &self.graph {
            Some(graph) => {
                let graph = graph.lock().map_err(|_| "poisoned Nano graph")?;
                Ok(graph.replay()?)
            }
            None => self.queue(ops, seat, cache),
        }
    }

    fn queue(
        &self,
        ops: &mut NanoOperators,
        seat: &NanoState,
        cache: &SparseContext,
    ) -> Result<(), EngineError> {
        ops.queue_part(&self.turns, seat)?;
        self.attention.map_or(Ok(()), |id| cache.project(ops, id))
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod tests {
    use crate::driver::{Arg, Driver, ModuleMap, StreamKind};
    use crate::emitter::{KernelBuilder, RegClass};
    use crate::engine::{EngineError, target_of};
    use crate::kernel::{ArgKind, LaunchConfig};
    use crate::nano_arena::{NanoSeatPlan, NanoSpan, NanoTargetUpload};
    use tenta_core_types::encoding_code::PLAN_FP8_E4M3;
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role};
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

    /// The model on card 0 behind the host's own reading of its file, or nothing where the file or the memory for it is
    /// not here.
    fn session(capacity: usize) -> Option<NanoSpan> {
        let path = "whole/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf";
        let path = std::path::PathBuf::from(tenta_test_models::path(path));
        let card = Driver::load().unwrap().open(0).unwrap();
        let (free, least) = (card.free_memory().unwrap() >> 30, 60);
        if !path.exists() {
            skipped!(
                "nothing was compared, the model file {} is not on this machine",
                path.display()
            );
            return None;
        }
        if free < least {
            skipped!(
                "nothing was compared, card 0 has {free} GiB free and the whole model takes {least}"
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
        let cache = [precision_role::KV_CACHE_KEY, precision_role::KV_CACHE_VALUE]
            .map(|id| Role::request(id, Role::REQUIRED, PLAN_FP8_E4M3, [0; 4]));
        let answers = cache
            .each_ref()
            .map(|e| Role::answer(e, e.encoding, e.parameters, Role::REASON_HONOURED));
        let plan = NanoSeatPlan {
            capacity,
            verification: false,
            coded_prompt: true,
            ends: None,
            requested: cache.to_vec(),
            effective: answers.to_vec(),
        };
        let (address, limits) = (produced.content_address(), [60 << 30]);
        let metadata = produced.metadata();
        let cards = [card];
        let upload =
            NanoTargetUpload::open(&context, address, metadata, &cards, &limits, 8 << 30, plan);
        let mut upload = upload.unwrap();
        let sent = produced.upload::<ServingRefusal>(model, |c| {
            if c.component != COMPONENT_METADATA {
                upload.put(c.component, c.offset, c.bytes, &c.hash).unwrap();
            }
            Ok(())
        });
        sent.unwrap();
        Some(upload.finish(manifest).unwrap())
    }

    /// Every score of every decode step of the whole model has the bits that the same launches leave one by one. The
    /// second prompt lets the index choose the positions that a row attends to.
    #[test]
    #[ignore = "opens card 0 and loads the whole model (53 GB)"]
    fn a_recorded_step_has_the_scores_of_its_launches_one_by_one() {
        const STEPS: usize = 12;
        let Some(mut session) = session(4096) else {
            return;
        };
        let run = |count: usize, session: &mut NanoSpan| {
            if session.position() > 0 {
                session.reset().unwrap();
            }
            let prompt: Vec<u32> = (0..count as u32)
                .map(|i| 1000 + i * 7919 % 90_000)
                .collect();
            session.prompt_block(&prompt, true).unwrap();
            let step = |_| {
                let [token, ..] = session.greedy().unwrap();
                session.step(token as usize, true).unwrap();
                let scores = session.scores().unwrap();
                (token, scores.into_iter().map(f32::to_bits).collect())
            };
            (0..STEPS).map(step).collect::<Vec<(u32, Vec<u32>)>>()
        };
        for stage in session.sessions() {
            assert!(stage.parts.iter().all(|part| part.graph.is_some()));
        }
        let recorded = [39, 2100].map(|count| run(count, &mut session));
        for stage in session.sessions() {
            stage.parts.iter_mut().for_each(|part| part.graph = None);
        }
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
