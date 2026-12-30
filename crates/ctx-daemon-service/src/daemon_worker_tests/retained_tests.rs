use ctx_history_index::{
    acquire_generation_retention_lease, load_generation_retention_lease, promote_semantic_lease,
};

use super::*;
use crate::semantic_snapshot::{publish_complete_pair, recover_pair, startup_pair};

impl CoreFixture {
    fn publish(&self, count: u64) -> PinnedSourceBackedGeneration {
        let records = (1..=count)
            .map(|seq| self.record(seq, EventRole::User, format!("question {seq}")))
            .collect();
        PinnedSourceBackedGeneration::from_index(self.index(records))
    }

    fn vectors(&self) -> Result<SemanticVectorStore> {
        SemanticVectorStore::open(
            &source_backed_semantic_vector_path(self.temp.path()),
            ctx_semantic_index::semantic_model_contract(),
        )
    }

    fn control(&self) -> Result<rusqlite::Connection> {
        Ok(rusqlite::Connection::open(
            source_backed_semantic_vector_path(self.temp.path()).join("state.sqlite"),
        )?)
    }

    fn served(&self) -> Result<String> {
        let root = source_backed_index_root(self.temp.path());
        let lease = load_generation_retention_lease(&root)?.expect("semantic snapshot");
        assert_eq!(lease.owner_kind(), "semantic_snapshot");
        assert_eq!(
            lease.owner_id(),
            VerifiedIndex::open_pinned(&root)?.generation_id()
        );
        let served = VerifiedIndex::open_pinned_generation_for_query(&root, lease.generation_id())?;
        let store = SemanticVectorStore::open_read_only(
            &source_backed_semantic_vector_path(self.temp.path()),
            ctx_semantic_index::semantic_model_contract(),
        )?
        .unwrap();
        assert!(matches!(
            store.pin_retained_snapshot(
                served.generation_id(),
                served.semantic_eligible_event_count()?
            )?,
            SourceBackedGenerationPin::Ready(_)
        ));
        Ok(served.generation_id().to_owned())
    }
}

fn recording_executor() -> RecordingSemanticExecutor {
    RecordingSemanticExecutor {
        on_embed: None,
        contract: semantic_model_contract().clone(),
        documents: Default::default(),
    }
}

fn reconcile_fixture(
    data_root: &Path,
    target: &PinnedSourceBackedGeneration,
    store: &mut SemanticVectorStore,
    executor: &RecordingSemanticExecutor,
    budget: DaemonSemanticReconciliationBudget,
) -> Result<()> {
    let (outcome, _) = reconcile_source_backed_semantic_page(
        data_root,
        target,
        store,
        executor,
        None,
        budget,
        &|| {},
        &mut || false,
    )?;
    assert_eq!(
        outcome.ready(),
        matches!(budget, DaemonSemanticReconciliationBudget::Drain)
    );
    Ok(())
}

fn stage_successor(
    fixture: &CoreFixture,
    executor: &RecordingSemanticExecutor,
) -> Result<(String, PinnedSourceBackedGeneration, SemanticVectorStore)> {
    let data = fixture.temp.path();
    let a = fixture.publish(1);
    let mut store = fixture.vectors()?;
    recover_pair(data, &mut store)?;
    store.enable_snapshot_staging();
    reconcile_fixture(
        data,
        &a,
        &mut store,
        executor,
        DaemonSemanticReconciliationBudget::Drain,
    )?;
    assert!(publish_complete_pair(data, &a, &mut store)?);
    let b = fixture.publish(2);
    recover_pair(data, &mut store)?;
    reconcile_fixture(
        data,
        &b,
        &mut store,
        executor,
        DaemonSemanticReconciliationBudget::Drain,
    )?;
    assert_eq!(fixture.served()?, a.generation_id());
    Ok((a.generation_id().to_owned(), b, store))
}

#[test]
fn retained_daemon_recovers_handover() -> Result<()> {
    let mut served = Vec::new();
    let mut ids = None;
    for boundary in 0..3 {
        let fixture = CoreFixture::new();
        let data = fixture.temp.path();
        let executor = recording_executor();
        let (a, b, mut store) = stage_successor(&fixture, &executor)?;
        let root = source_backed_index_root(data);
        match boundary {
            0 => {}
            1 => assert!(promote_semantic_lease(&root, b.generation_id())?),
            _ => assert!(publish_complete_pair(data, &b, &mut store)?),
        }
        ids.get_or_insert((a, b.generation_id().to_owned()));
        drop((b, store));
        let calls = executor.documents.lock().unwrap().len();
        startup_pair(data, ctx_semantic_index::semantic_model_contract())?;
        recover_pair(data, &mut fixture.vectors()?)?;
        served.push(fixture.served()?);
        let orphan_candidates: u64 = fixture.control()?.query_row(
            "SELECT count(*) FROM semantic_maintenance_state WHERE key='semantic_candidate_v1'",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(orphan_candidates, 0);
        let document_embedding_calls_during_recovery =
            executor.documents.lock().unwrap().len() - calls;
        assert_eq!(document_embedding_calls_during_recovery, 0);
    }
    let (a, b) = ids.unwrap();
    assert_eq!(served, [a.clone(), b.clone(), b.clone()]);
    Ok(())
}

#[test]
fn retained_daemon_rejects_late_completion() -> Result<()> {
    let fixture = CoreFixture::new();
    let data = fixture.temp.path();
    let root = source_backed_index_root(data);
    let (a, b, mut store) = stage_successor(&fixture, &recording_executor())?;
    let c = fixture.publish(3);
    let promoted = publish_complete_pair(data, &b, &mut store)?;
    assert!(!promoted);
    let lease = load_generation_retention_lease(&root)?.unwrap();
    assert_eq!(lease.generation_id(), a);
    assert_eq!(lease.owner_id(), c.generation_id());
    assert_eq!(fixture.served()?, a);
    let before = acquire_generation_retention_lease(
        &root,
        c.generation_id(),
        "consumer",
        c.generation_id(),
    )?;
    assert!(store.stage_complete_snapshot(b.generation_id(), b.semantic_eligible_event_count()?)?);
    assert!(!publish_complete_pair(data, &b, &mut store)?);
    let after = load_generation_retention_lease(&root)?.unwrap();
    assert_eq!(after, before);
    Ok(())
}

#[test]
fn retained_daemon_seeds_existing_ready_store() -> Result<()> {
    for case in ["ready", "partial", "empty", "reset"] {
        let fixture = CoreFixture::new();
        let data = fixture.temp.path();
        let target = if case == "empty" {
            PinnedSourceBackedGeneration::from_index(fixture.index(vec![fixture.tool_record(1)]))
        } else {
            fixture.publish(1)
        };
        let executor = recording_executor();
        let budget = if case == "partial" {
            DaemonSemanticReconciliationBudget::OneDurableBoundary
        } else {
            DaemonSemanticReconciliationBudget::Drain
        };
        reconcile_fixture(data, &target, &mut fixture.vectors()?, &executor, budget)?;
        if case == "reset" {
            fixture.control()?.execute("INSERT OR REPLACE INTO semantic_maintenance_state(key,value) VALUES ('projection_full_rebuild_v1','true')", [])?;
        }
        let calls = executor.documents.lock().unwrap().len();
        let root = source_backed_index_root(data);
        assert!(load_generation_retention_lease(&root)?.is_none());
        startup_pair(data, ctx_semantic_index::semantic_model_contract())?;
        assert_eq!(executor.documents.lock().unwrap().len(), calls);
        if case == "ready" {
            assert_eq!(fixture.served()?, target.generation_id());
            let mut runtime = DaemonRuntime::default();
            runtime.config.daemon.enabled = true;
            runtime.config.semantic_enabled = true;
            let job = run_daemon_semantic_job_one_durable_boundary(
                data,
                &target,
                &mut runtime,
                None,
                true,
                &ARTIFACT,
                &RejectingSemanticAuthConfig,
            )?;
            assert_eq!(job["status"], "ready");
            assert!(runtime.semantic_executor.is_none());
            let successor = fixture.publish(2);
            assert_ne!(successor.generation_id(), target.generation_id());
            assert_eq!(fixture.served()?, target.generation_id());
        } else {
            assert!(load_generation_retention_lease(&root)?.is_none(), "{case}");
        }
    }
    Ok(())
}

#[test]
fn retained_daemon_retirement_retries_after_concurrent_append() -> Result<()> {
    let fixture = CoreFixture::new();
    let data = fixture.temp.path();
    let root = source_backed_index_root(data);
    let a = ready_store_for_reload(data)?;
    startup_pair(data, ctx_semantic_index::semantic_model_contract())?;
    let observed = load_generation_retention_lease(&root)?.unwrap();
    let b = fixture.publish(2);
    let advanced = load_generation_retention_lease(&root)?.unwrap();
    assert_eq!(advanced.generation_id(), a);
    assert_eq!(advanced.owner_id(), b.generation_id());
    assert_ne!(advanced, observed);
    crate::semantic_snapshot::retire_observed_lease(&root, &observed)?;
    assert!(load_generation_retention_lease(&root)?.is_none());
    Ok(())
}

#[test]
fn retained_daemon_retirement_rejects_new_target() -> Result<()> {
    let fixture = CoreFixture::new();
    let data = fixture.temp.path();
    let root = source_backed_index_root(data);
    let (_, b, mut store) = stage_successor(&fixture, &recording_executor())?;
    let observed = load_generation_retention_lease(&root)?.unwrap();
    assert!(publish_complete_pair(data, &b, &mut store)?);
    assert!(crate::semantic_snapshot::retire_observed_lease(&root, &observed).is_err());
    assert_eq!(fixture.served()?, b.generation_id());
    Ok(())
}

#[test]
fn retained_daemon_releases_bad_digest_after_restart() -> Result<()> {
    let fixture = CoreFixture::new();
    let data = fixture.temp.path();
    let root = source_backed_index_root(data);
    let a = ready_store_for_reload(data)?;
    startup_pair(data, ctx_semantic_index::semantic_model_contract())?;
    fixture.publish(2);
    assert_eq!(fixture.served()?, a);
    fixture.control()?.execute(
        "UPDATE semantic_maintenance_state SET value = json_set(value, '$.flat_generation_hash', ?1)
         WHERE key = 'semantic_snapshot_v1'",
        ["0".repeat(64)],
    )?;
    let mut store = fixture.vectors()?;
    recover_pair(data, &mut store)?;
    assert!(store.snapshot_slots_settled(None)?);
    assert!(load_generation_retention_lease(&root)?.is_none());
    Ok(())
}

#[test]
fn retained_daemon_retirement_keeps_exact_ack_and_foreign_lease() -> Result<()> {
    let fixture = CoreFixture::new();
    let data = fixture.temp.path();
    let root = source_backed_index_root(data);
    let (_, b, mut store) = stage_successor(&fixture, &recording_executor())?;
    assert!(publish_complete_pair(data, &b, &mut store)?);
    drop(store);
    crate::semantic_snapshot::retire_pair(data)?;
    assert!(load_generation_retention_lease(&root)?.is_none());
    assert!(SemanticQueryPin::preflight_readiness(
        b.verified_index(),
        data,
        ctx_semantic_index::semantic_model_contract()
    )?);
    let mut runtime = DaemonRuntime::default();
    runtime.config.daemon.enabled = true;
    runtime.config.semantic_enabled = true;
    let job = run_daemon_semantic_job_one_durable_boundary(
        data,
        &b,
        &mut runtime,
        None,
        true,
        &ARTIFACT,
        &RejectingSemanticAuthConfig,
    )?;
    assert_eq!(job["status"], "ready");
    assert_eq!(fixture.served()?, b.generation_id());
    let foreign = acquire_generation_retention_lease(
        &root,
        b.generation_id(),
        "consumer",
        b.generation_id(),
    )?;
    crate::semantic_snapshot::retire_pair(data)?;
    assert_eq!(load_generation_retention_lease(&root)?, Some(foreign));
    assert!(matches!(
        fixture
            .vectors()?
            .pin_retained_snapshot(b.generation_id(), b.semantic_eligible_event_count()?)?,
        SourceBackedGenerationPin::NotReady
    ));
    Ok(())
}

#[test]
fn retained_daemon_keeps_ready_job_until_first_durable_boundary() -> Result<()> {
    use crate::paths_status::read_daemon_job_status;

    let fixture = Arc::new(CoreFixture::new());
    let data = fixture.temp.path();
    let a = fixture.publish(1);
    let mut store = fixture.vectors()?;
    let preparation = prepare_snapshot(data, &mut store, true);
    let (outcome, count) = reconcile_source_backed_semantic_page(
        data,
        &a,
        &mut store,
        &recording_executor(),
        None,
        DaemonSemanticReconciliationBudget::Drain,
        &|| {},
        &mut || false,
    )?;
    let mut job = finish_reconciliation(data, &a, &mut store, preparation, 1, outcome, count);
    assert_eq!(job["status"], "ready");
    job["core_generation_id"] = json!(a.generation_id());
    write_daemon_job_status(&daemon_semantic_job_path(data), &job)?;
    let b = fixture.publish(2);
    let reader = Arc::clone(&fixture);
    let mut executor = recording_executor();
    executor.on_embed = Some(Box::new(move || {
        // Inside B's model call, while its transaction coordination is held.
        let path = daemon_semantic_job_path(reader.temp.path());
        assert_eq!(read_daemon_job_status(&path), Some(job.clone()));
        assert_eq!(reader.served().unwrap(), a.generation_id());
    }));
    let preparation = prepare_snapshot(data, &mut store, true);
    let (outcome, count) = reconcile_source_backed_semantic_page(
        data,
        &b,
        &mut store,
        &executor,
        None,
        DaemonSemanticReconciliationBudget::OneDurableBoundary,
        &|| {},
        &mut || false,
    )?;
    assert_eq!(executor.documents.lock().unwrap().len(), 1);
    let job = finish_reconciliation(data, &b, &mut store, preparation, 2, outcome, count);
    assert_eq!(job["status"], "budget_exhausted");
    let progress = read_daemon_job_status(&daemon_semantic_job_path(data)).unwrap();
    assert_eq!(progress["status"], "budget_exhausted");
    assert_eq!(progress["core_generation_id"], b.generation_id());
    assert_eq!(progress["source_generation_ready"], false);
    assert_eq!(progress["source_work_remaining"], true);
    Ok(())
}

#[test]
fn retained_daemon_retires_on_disable_or_contract_change() -> Result<()> {
    use crate::daemon_scheduler::configure_semantic_snapshot;
    let fixture = CoreFixture::new();
    let data = fixture.temp.path();
    let target = fixture.publish(1);
    reconcile_fixture(
        data,
        &target,
        &mut fixture.vectors()?,
        &recording_executor(),
        DaemonSemanticReconciliationBudget::Drain,
    )?;
    let mut active = DaemonConfigSnapshot::default();
    active.daemon.enabled = true;
    active.semantic_enabled = true;
    for case in ["disable", "contract", "scheduled"] {
        configure_semantic_snapshot(data, &active, &active, true)?;
        assert_eq!(fixture.served()?, target.generation_id());
        let mut next = active.clone();
        match case {
            "disable" => next.semantic_enabled = false,
            "contract" => {
                next.semantic_executor = SemanticEmbeddingExecutorConfig::http(
                    "http://127.0.0.1:41020",
                    ExternalSemanticSpace::new("different-space", 96)?,
                )?
            }
            _ => next.daemon.scheduled_import_interval = Some(Duration::from_secs(60)),
        }
        configure_semantic_snapshot(data, &active, &next, false)?;
        assert!(load_generation_retention_lease(source_backed_index_root(data))?.is_none());
        assert!(fixture.vectors()?.snapshot_slots_settled(None)?);
        assert!(SemanticQueryPin::preflight_readiness(
            target.verified_index(),
            data,
            ctx_semantic_index::semantic_model_contract()
        )?);
    }
    Ok(())
}

#[test]
fn retained_daemon_ready_survives_optional_publication_failure() -> Result<()> {
    let fixture = CoreFixture::new();
    let data = fixture.temp.path();
    let target = fixture.publish(1);
    let mut store = fixture.vectors()?;
    fixture.control()?.execute_batch(
        "CREATE TRIGGER reject_candidate BEFORE INSERT ON semantic_maintenance_state
         WHEN NEW.key='semantic_candidate_v1'
         BEGIN SELECT RAISE(ABORT, 'forced snapshot failure'); END;",
    )?;
    let preparation = prepare_snapshot(data, &mut store, true);
    let (outcome, count) = reconcile_source_backed_semantic_page(
        data,
        &target,
        &mut store,
        &recording_executor(),
        None,
        DaemonSemanticReconciliationBudget::Drain,
        &|| {},
        &mut || false,
    )?;
    let initial = finish_reconciliation(data, &target, &mut store, preparation, 1, outcome, count);
    assert_eq!(initial["status"], "ready");
    assert!(initial["snapshot_error"]
        .as_str()
        .unwrap()
        .contains("forced snapshot failure"));
    drop(store);
    let mut runtime = DaemonRuntime::default();
    runtime.config.daemon.enabled = true;
    runtime.config.semantic_enabled = true;
    let job = run_daemon_semantic_job_one_durable_boundary(
        data,
        &target,
        &mut runtime,
        None,
        true,
        &ARTIFACT,
        &RejectingSemanticAuthConfig,
    )?;
    assert_eq!(job["status"], "ready");
    assert!(job["snapshot_error"]
        .as_str()
        .unwrap()
        .contains("forced snapshot failure"));
    assert!(load_generation_retention_lease(source_backed_index_root(data))?.is_none());
    assert!(SemanticQueryPin::preflight_readiness(
        target.verified_index(),
        data,
        ctx_semantic_index::semantic_model_contract()
    )?);

    let successor = fixture.publish(2);
    fixture.control()?.execute_batch(
        "DROP TRIGGER reject_candidate;
         CREATE TRIGGER reject_candidate BEFORE INSERT ON semantic_maintenance_state
         WHEN NEW.key='semantic_candidate_v1'
         BEGIN SELECT RAISE(ROLLBACK, 'lost acknowledgement transaction'); END;",
    )?;
    let mut store = fixture.vectors()?;
    assert!(prepare_snapshot(data, &mut store, true)?);
    let error = reconcile_source_backed_semantic_page(
        data,
        &successor,
        &mut store,
        &recording_executor(),
        None,
        DaemonSemanticReconciliationBudget::Drain,
        &|| {},
        &mut || false,
    )
    .unwrap_err();
    assert!(format!("{error:#}").contains("lost acknowledgement transaction"));
    assert!(SemanticQueryPin::preflight_readiness(
        successor.verified_index(),
        data,
        ctx_semantic_index::semantic_model_contract()
    )
    .is_err());
    Ok(())
}

pub(crate) fn ready_store_for_reload(data: &Path) -> Result<String> {
    let fixture = CoreFixture::new();
    let a = PinnedSourceBackedGeneration::from_index(
        fixture.index_at(data, vec![fixture.record(1, EventRole::User, "question 1")]),
    );
    let contract = ctx_semantic_index::semantic_model_contract();
    let mut store = SemanticVectorStore::open(&source_backed_semantic_vector_path(data), contract)?;
    reconcile_fixture(
        data,
        &a,
        &mut store,
        &recording_executor(),
        DaemonSemanticReconciliationBudget::Drain,
    )?;
    write_daemon_job_status(
        &daemon_semantic_job_path(data),
        &json!({
            "status": "ready",
            "core_generation_id": a.generation_id(),
            "source_contract_fingerprint": ctx_semantic_index::source_backed_semantic_contract_fingerprint(contract)?,
        }),
    )?;
    Ok(a.generation_id().to_owned())
}

#[test]
fn retained_daemon_reseeds_exact_after_unleased_orphan_cleanup() -> Result<()> {
    let fixture = CoreFixture::new();
    let data = fixture.temp.path();
    let root = source_backed_index_root(data);
    let a = ready_store_for_reload(data)?;
    let contract = ctx_semantic_index::semantic_model_contract();
    startup_pair(data, contract)?;
    // Simulate a crash immediately after retirement, before slot cleanup.
    let lease = load_generation_retention_lease(&root)?.unwrap();
    assert!(ctx_history_index::retire_semantic_lease(&root, &lease)?);
    assert!(!fixture.vectors()?.snapshot_slots_settled(None)?);
    startup_pair(data, contract)?;
    assert_eq!(fixture.served()?, a);
    let b = fixture.publish(2);
    assert_ne!(a, b.generation_id());
    assert_eq!(fixture.served()?, a);
    Ok(())
}

// Fourteen newly changed sources, then one addition for each source
// finalized in the previous two-boundary turn. Earlier records are immutable.
#[test]
fn retained_cli_continuous_ingestion_budget() -> Result<()> {
    for seeded in [true, false] {
        let fixture = Arc::new(CoreFixture::new());
        let data = fixture.temp.path();
        let root = source_backed_index_root(data);
        let mut store = fixture.vectors()?;
        let mut executor = recording_executor();
        let started = Instant::now();
        let prior = if seeded {
            let a = fixture.publish(1);
            reconcile_fixture(
                data,
                &a,
                &mut store,
                &executor,
                DaemonSemanticReconciliationBudget::Drain,
            )?;
            assert!(publish_complete_pair(data, &a, &mut store)?);
            eprintln!("daemon seed to first pair {:?}", started.elapsed());
            Some(a.generation_id().to_owned())
        } else {
            None
        };
        let reader = Arc::clone(&fixture);
        let expected = prior.clone();
        executor.on_embed = Some(Box::new(move || {
            let lease =
                load_generation_retention_lease(source_backed_index_root(reader.temp.path()))
                    .unwrap();
            assert_eq!(
                lease.as_ref().map(|lease| lease.generation_id()),
                expected.as_deref()
            );
        }));
        let mut lineage = 60_u8;
        for update in 0..6 {
            let mut writer = GenerationWriter::open(&root, WriterOptions::default())?
                .into_writer()
                .unwrap();
            for _ in 0..if update == 0 { 14 } else { 1 } {
                let source = CoreFixture::with_lineage(lineage);
                let record = source.record_in_session(
                    &format!("session-{lineage}"),
                    1,
                    EventRole::User,
                    format!("apple harvest {lineage}"),
                );
                writer.begin_source(source.source.clone())?;
                writer.add_core_record(record)?;
                let observation =
                    SourceObservation::new(source.source, "fixture-v1", vec![lineage])?;
                writer.certify_source(CertifiedSource::certify(
                    observation.clone(),
                    observation,
                    "fixture-parser-v1",
                    [lineage; 32],
                    ScannedSourceCounts {
                        complete_records: 1,
                        retained_records: 1,
                        indexed_documents: 1,
                        certified_bytes: 80,
                        ..ScannedSourceCounts::default()
                    },
                )?)?;
                lineage += 1;
            }
            writer.commit(|_| true)?;
            let target =
                PinnedSourceBackedGeneration::from_index(VerifiedIndex::open_pinned(&root)?);
            for pending in [14, 13] {
                let preparation = prepare_snapshot(data, &mut store, true);
                let (outcome, count) = reconcile_source_backed_semantic_page(
                    data,
                    &target,
                    &mut store,
                    &executor,
                    None,
                    DaemonSemanticReconciliationBudget::OneDurableBoundary,
                    &|| {},
                    &mut || false,
                )?;
                assert_eq!(
                    outcome.sources_total().unwrap() - outcome.sources_completed().unwrap(),
                    pending,
                    "turn {update}"
                );
                let job = finish_reconciliation(
                    data,
                    &target,
                    &mut store,
                    preparation,
                    update + 1,
                    outcome,
                    count,
                );
                assert_eq!(job["status"], "budget_exhausted");
                assert!(job.get("snapshot_error").is_none());
            }
            if let Some(a) = &prior {
                assert_eq!(&fixture.served()?, a);
            } else {
                assert!(load_generation_retention_lease(&root)?.is_none());
            }
            if update == 5 {
                // A daemon drain is itself time- and work-bounded. Continue
                // through the remaining 13 two-boundary sources and final ack.
                let deadline = Instant::now() + Duration::from_secs(90);
                for _ in 0..=26 {
                    let preparation = prepare_snapshot(data, &mut store, true);
                    let (outcome, count) = reconcile_source_backed_semantic_page(
                        data,
                        &target,
                        &mut store,
                        &executor,
                        Some(deadline),
                        DaemonSemanticReconciliationBudget::Drain,
                        &|| {},
                        &mut || false,
                    )?;
                    let job = finish_reconciliation(
                        data,
                        &target,
                        &mut store,
                        preparation,
                        update + 1,
                        outcome,
                        count,
                    );
                    assert!(job.get("snapshot_error").is_none());
                    if outcome.ready() {
                        break;
                    }
                    assert!(outcome.work_remaining() && Instant::now() < deadline);
                }
                assert_eq!(fixture.served()?, target.generation_id());
                if !seeded {
                    eprintln!(
                        "daemon cold start through six turns and drain to first pair {:?}",
                        started.elapsed()
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn indexing_heartbeat_advances_between_batches_before_first_durable_boundary() -> Result<()> {
    use crate::{
        daemon::IndexingHeartbeat,
        paths_status::{read_daemon_job_status, read_daemon_status, DaemonLock},
        query_service::DaemonLifecycleState,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    let fixture = CoreFixture::new();
    let root = fixture.temp.path();
    let record = fixture.record(
        1,
        EventRole::User,
        "x".repeat(ctx_history_index::SEMANTIC_SOURCE_MAX_CHARS),
    );
    let generation = PinnedSourceBackedGeneration::from_index(fixture.index(vec![record]));
    let lock = DaemonLock::acquire_for_finite_worker(root)?.unwrap();
    let start = lock.started_at_ms().unwrap();
    let lifecycle = Arc::new(DaemonLifecycleState::starting());
    assert!(lifecycle.mark_ready());
    let heartbeat = IndexingHeartbeat::for_test(root, lifecycle)?;
    write_daemon_lifecycle_status_with_runtime(
        root,
        &lifecycle_args(crate::DaemonTrigger::Search),
        "running",
        start,
        None,
        None,
        true,
        &json!({"status":"applied"}),
    )?;
    let ready = json!({"status":"ready","core_generation_id":"previous"});
    write_daemon_job_status(&daemon_semantic_job_path(root), &ready)?;

    // At 4096 dimensions a single maximum-length event spans two executor
    // calls. Simulate elapsed time inside the first one without sleeping.
    let config = SemanticEmbeddingExecutorConfig::http(
        "http://127.0.0.1:41020",
        ExternalSemanticSpace::new("long-page", 4096)?,
    )?;
    let mut store = SemanticVectorStore::open(
        &source_backed_semantic_vector_path(root),
        &semantic_index_contract(config.contract())?,
    )?;
    let mut executor = recording_executor();
    executor.contract = config.contract().clone();
    let beats = heartbeat.clone();
    let data = root.to_owned();
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    executor.on_embed = Some(Box::new(move || {
        assert_eq!(
            read_daemon_job_status(&daemon_semantic_job_path(&data)).unwrap(),
            ready
        );
        let mut receipt = read_daemon_status(&data).unwrap();
        if observed.fetch_add(1, Ordering::SeqCst) == 0 {
            receipt["heartbeat_at_ms"] = json!(1);
            write_daemon_status(&data, &receipt).unwrap();
            beats.make_due();
        } else {
            assert!(receipt["heartbeat_at_ms"].as_i64().unwrap() >= start);
        }
    }));
    let (outcome, _) = reconcile_source_backed_semantic_page(
        root,
        &generation,
        &mut store,
        &executor,
        None,
        DaemonSemanticReconciliationBudget::OneDurableBoundary,
        &|| heartbeat.progress(),
        &mut || false,
    )?;
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(!outcome.ready());
    assert_eq!(
        read_daemon_job_status(&daemon_semantic_job_path(root)).unwrap()["status"],
        "budget_exhausted"
    );
    Ok(())
}
