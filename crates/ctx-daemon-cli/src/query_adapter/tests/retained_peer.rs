use super::*;
use ctx_daemon_runtime::{
    daemon_lock_path, pid_lock_payload, write_daemon_job_status, write_daemon_status, PidFileLock,
};
use ctx_daemon_service::{
    daemon_semantic_job_path, testing::write_daemon_service_endpoint, DaemonIpcService,
    DaemonQueryEndpoint,
};
use ctx_history_index::{
    acquire_generation_retention_lease, load_generation_retention_lease, promote_semantic_lease,
};
use ctx_history_refresh::source_backed_index_root;
use ctx_semantic_index::test_support::{edit_snapshot_receipt, mark_snapshot_rebuild_pending};

#[test]
fn semantic_supersession_preserves_the_requested_reader_pair_policy() -> Result<()> {
    for retain_peer in [false, true] {
        let temp = semantic_tempdir()?;
        let root = ctx_history_refresh::source_backed_index_root(temp.path());
        let (first, _) = semantic_index_revision_at(&root, 1, true)?;
        let first_id = first.generation_id().to_owned();
        let (second, _) = semantic_index_revision_at(&root, 2, true)?;
        let second_id = second.generation_id().to_owned();
        drop(second);
        let initial = PinnedSourceBackedGeneration::from_index(first);
        let pin = if retain_peer {
            wait_for_daemon_semantic_generation_with_retained_peer(
                temp.path(),
                initial,
                Duration::ZERO,
            )?
        } else {
            wait_for_daemon_semantic_generation(temp.path(), initial, Duration::ZERO)?
        };
        assert_eq!(pin.generation_id(), second_id);

        let (_third, _) = semantic_index_revision_at(&root, 3, true)?;
        let mut index = pin.into_index();
        let peer = index.take_retained_generation_peer_for_reader()?;
        if retain_peer {
            assert_eq!(peer.unwrap().generation_id(), first_id);
        } else {
            assert!(peer.is_none());
            assert!(VerifiedIndex::open_pinned_generation(&root, &first_id).is_err());
        }
    }
    Ok(())
}

fn publish_addition(root: &Path, revision: u64) -> Result<VerifiedIndex> {
    let (index, _) = semantic_revision_for_file(
        &source_backed_index_root(root),
        revision,
        true,
        &format!("source-{revision}.jsonl"),
    )?;
    Ok(index)
}

fn promote(root: &Path, index: &VerifiedIndex) -> Result<()> {
    let mut store = reconciled_ready_nonempty_store(index, root)?;
    assert!(store.stage_complete_snapshot(
        index.generation_id(),
        index.semantic_eligible_event_count()?
    )?);
    assert!(promote_semantic_lease(
        &source_backed_index_root(root),
        index.generation_id()
    )?);
    store.settle_snapshots(Some(index.generation_id()))
}

struct Fixture {
    active: VerifiedIndex,
    a: String,
    old_event_id: Uuid,
    status: Value,
    job: Value,
    _lock: PidFileLock,
}

fn fixture(root: &Path) -> Result<Fixture> {
    fixture_with_times(root, None, None)
}

fn fixture_with_times(
    root: &Path,
    retained_ms: Option<i64>,
    active_ms: Option<i64>,
) -> Result<Fixture> {
    fs::write(
        root.join("config.toml"),
        "[indexing]\nmode = \"auto\"\n[search]\nsemantic = true\n",
    )?;
    ctx_history_platform::platform_security::restrict_private_file(&root.join("config.toml"))?;
    let index_root = source_backed_index_root(root);
    let (first, old_event_id) =
        semantic_revision_for_file_at(&index_root, 1, true, "query-adapter.jsonl", retained_ms)?;
    let a = first.generation_id().to_owned();
    promote(root, &first)?;
    drop(first);
    let (active, _) =
        semantic_revision_for_file_at(&index_root, 2, true, "source-2.jsonl", active_ms)?;
    let lease = load_generation_retention_lease(&index_root)?.expect("certified addition");
    assert_eq!(lease.owner_id(), active.generation_id());
    assert_eq!(lease.generation_id(), a);
    ctx_history_platform::platform_security::establish_private_data_root(&root.join("daemon"))?;
    let owner = pid_lock_payload(json!({"persistent": true}));
    let lock = PidFileLock::acquire(&daemon_lock_path(root), owner.clone())?.expect("test daemon");
    let contract = semantic_model_contract();
    let config = json!({
        "daemon_enabled":true, "daemon_mode":"full", "semantic_enabled":true,
        "semantic_executor":"builtin", "semantic_contract_fingerprint":contract.fingerprint(),
        "semantic_builtin_throttling_configured":true,
        "semantic_builtin_throttling_effective":true,
    });
    let status = json!({
        "schema_version":1, "status":"running", "pid":std::process::id(),
        "started_at_ms":owner["started_at_ms"], "heartbeat_at_ms":ctx_history_core::utc_now().timestamp_millis(),
        "start_mode":"manual", "semantic_runtime_active":true,
        "config_reload":{"status":"applied","requested":config,"applied":config},
    });
    let job = json!({
        "schema_version":1, "status":"ready", "core_generation_id":a, "last_run_at_ms":1,
        "model_contract_fingerprint":contract.fingerprint(),
        "source_contract_fingerprint":ctx_semantic_index::source_backed_semantic_contract_fingerprint(contract)?,
        "source_generation_ready":true, "source_work_remaining":false,
    });
    write_daemon_status(root, &status)?;
    write_daemon_job_status(&daemon_semantic_job_path(root), &job)?;
    #[cfg(unix)]
    let endpoint = DaemonQueryEndpoint::Unix {
        path: root.join("daemon/query.sock"),
        token: "q".repeat(32),
    };
    #[cfg(windows)]
    let endpoint = DaemonQueryEndpoint::WindowsNamedPipe {
        pipe_name: r"\\.\pipe\ctx-retained-test".to_owned(),
        token: "q".repeat(32),
    };
    write_daemon_service_endpoint(root, DaemonIpcService::SemanticQuery, &endpoint)?;
    Ok(Fixture {
        active,
        a,
        old_event_id,
        status,
        job,
        _lock: lock,
    })
}

#[test]
fn retained_query_binds_before_embedding() -> Result<()> {
    let temp = semantic_tempdir()?;
    let root = temp.path();
    let Fixture {
        active,
        a,
        old_event_id,
        _lock,
        ..
    } = fixture(root)?;
    let before = tree_snapshot(&source_backed_index_root(root))?;
    DOCUMENT_CALLS.set(0);
    let (pin, adapter) = try_retained_search(root, &active)?.expect("ready A during B");
    assert_eq!(pin.generation_id(), a);
    assert_eq!(DOCUMENT_CALLS.get(), 0);
    assert!(tree_snapshot(&source_backed_index_root(root))? == before);
    // Publish and settle another generation before the admitted reader even embeds.
    let next = publish_addition(root, 3)?;
    promote(root, &next)?;
    DOCUMENT_CALLS.set(0);
    let mut session = adapter.begin_query(pin.verified_index()).unwrap();
    assert!(adapter.begin_query(pin.verified_index()).is_err());
    let mut query_calls = 0;
    session.prepare_alternative_with("orchard", |_, _, _| {
        query_calls += 1;
        Ok(Some((embedding(), 1)))
    })?;
    let mut active_generation_scan_requests = 0;
    let (hits, _) = session.search_with_daemon_request(&default_compiled_filter(), 1, |_| {
        active_generation_scan_requests += 1;
        Ok(None)
    })?;
    let document_calls = DOCUMENT_CALLS.get();
    assert_eq!(hits[0].event.event_id, old_event_id);
    assert_eq!(query_calls, 1);
    assert_eq!(document_calls, 0);
    assert_eq!(active_generation_scan_requests, 0);
    Ok(())
}

#[test]
fn retained_query_rejects_invalid_proof() -> Result<()> {
    for fault in [
        "owner",
        "active",
        "model",
        "executor",
        "policy",
        "receipt",
        "eligible",
        "rebuild",
        "failed",
        "stale",
        "disabled",
        "unrelated",
        "exact",
    ] {
        let temp = semantic_tempdir()?;
        let root = temp.path();
        let index_root = source_backed_index_root(root);
        let Fixture {
            active,
            a,
            mut status,
            mut job,
            _lock,
            ..
        } = fixture(root)?;
        assert!(try_retained_search(root, &active)?.is_some());
        match fault {
            "owner" => {
                acquire_generation_retention_lease(
                    &index_root,
                    &a,
                    "foreign",
                    active.generation_id(),
                )?;
            }
            "active" => {
                let path = index_root.join("generation-retention-lease.json");
                let mut lease: Value = serde_json::from_slice(&fs::read(&path)?)?;
                lease["owner_id"] = json!(a);
                fs::write(path, serde_json::to_vec(&lease)?)?;
            }
            "model" => job["model_contract_fingerprint"] = json!("wrong"),
            "executor" => {
                status["config_reload"]["applied"]["semantic_executor"] =
                    json!("http://127.0.0.1:1111/")
            }
            "failed" => job["status"] = json!("failed"),
            "disabled" => job["status"] = json!("disabled"),
            "stale" => status["started_at_ms"] = json!(1),
            "unrelated" => job["core_generation_id"] = json!("9".repeat(64)),
            "exact" => reconcile_ready_nonempty_generation(&active, root)?,
            _ => {
                let store = SemanticVectorStore::open(
                    &source_backed_semantic_vector_path(root),
                    semantic_model_contract(),
                )?;
                if fault == "rebuild" {
                    mark_snapshot_rebuild_pending(&store)?;
                } else {
                    edit_snapshot_receipt(&store, |receipt| match fault {
                        "policy" => receipt["semantic_policy_fingerprint"] = json!("0".repeat(64)),
                        "receipt" => receipt["flat_generation_hash"] = json!("0".repeat(64)),
                        "eligible" => receipt["semantic_documents"] = json!(2),
                        _ => unreachable!(),
                    })?;
                }
            }
        }
        write_daemon_status(root, &status)?;
        write_daemon_job_status(&daemon_semantic_job_path(root), &job)?;
        let mut query_calls = 0;
        let selected = try_retained_search(root, &active)?;
        if let Some((pin, adapter)) = &selected {
            adapter
                .begin_query(pin.verified_index())
                .unwrap()
                .prepare_alternative_with("private", |_, _, _| {
                    query_calls += 1;
                    Ok(Some((embedding(), 1)))
                })?;
        }
        assert_eq!(query_calls, 0, "{fault}");
        assert!(selected.is_none(), "{fault}");
    }
    Ok(())
}

#[test]
fn retained_query_skips_first_build_and_ready_empty() -> Result<()> {
    let temp = semantic_tempdir()?;
    let root = temp.path();
    let (active, _) = semantic_index_revision_at(&source_backed_index_root(root), 1, false)?;
    assert!(try_retained_search(root, &active)?.is_none());
    let mut store = SemanticVectorStore::open(
        &source_backed_semantic_vector_path(root),
        semantic_model_contract(),
    )?;
    acknowledge_empty_generation(&mut store, &active)?;
    assert!(try_retained_search(root, &active)?.is_none());
    Ok(())
}

#[test]
fn retained_query_corroborates_superseded_in_progress_receipt() -> Result<()> {
    let temp = semantic_tempdir()?;
    let root = temp.path();
    let Fixture {
        active: b,
        a,
        status,
        mut job,
        _lock,
        ..
    } = fixture(root)?;
    let contract = semantic_model_contract();
    let mut store = SemanticVectorStore::open(&source_backed_semantic_vector_path(root), contract)?;
    let outcome = store.reconcile_source_backed_index_one_durable_boundary_with_progress_details(
        &b,
        &mut SourceBackedSemanticDocumentBuilder::new(&b),
        &mut FixtureSemanticEmbedder {
            dimensions: contract.dimensions(),
        },
        &mut || Ok(()),
        &mut |_| Ok(()),
    )?;
    assert!(!outcome.ready() && outcome.work_remaining());
    job["core_generation_id"] = json!(b.generation_id());
    job["source_generation_ready"] = json!(false);
    job["source_work_remaining"] = json!(true);
    job["status"] = json!("budget_exhausted");
    job["last_run_at_ms"] = status["started_at_ms"].clone();
    write_daemon_job_status(&daemon_semantic_job_path(root), &job)?;
    assert!(try_retained_search(root, &b)?.is_some());
    let c = publish_addition(root, 3)?;
    let (pin, adapter) = try_retained_search(root, &c)?.expect("B interrupted by C");
    assert_eq!(pin.generation_id(), a);
    assert!(adapter.begin_query(&c).is_err());
    let d = publish_addition(root, 4)?;
    assert_eq!(
        try_retained_search(root, &d)?
            .expect("B still in progress")
            .0
            .generation_id(),
        a
    );
    job["core_generation_id"] = json!("8".repeat(64));
    write_daemon_job_status(&daemon_semantic_job_path(root), &job)?;
    assert!(try_retained_search(root, &d)?.is_none());
    Ok(())
}

#[test]
fn retained_query_retries_publication_once_preserving_peer_policy() -> Result<()> {
    for (retain_peer, races) in [(false, 1), (true, 1), (true, 2)] {
        let temp = semantic_tempdir()?;
        let root = temp.path();
        let Fixture {
            active, a, _lock, ..
        } = fixture(root)?;
        let b = active.generation_id().to_owned();
        let mut active = PinnedSourceBackedGeneration::from_index(active);
        let mut attempts = 0;
        let mut c = None;
        let result =
            retained::select_with(root, &mut active, retain_peer, |root, active, budget| {
                attempts += 1;
                retained::try_retained_search_with(root, active, budget, &mut None, || {
                    if attempts <= races {
                        let successor = publish_addition(root, attempts + 2)?;
                        c.get_or_insert_with(|| successor.generation_id().to_owned());
                    }
                    Ok(())
                })
            })?;
        assert_eq!(attempts, 2);
        assert_eq!(active.generation_id(), c.unwrap());
        if races == 1 {
            assert_eq!(result.unwrap().0.generation_id(), a);
        } else {
            assert!(result.is_none());
        }
        let peer = active
            .into_index()
            .take_retained_generation_peer_for_reader()?;
        assert_eq!(
            peer.as_ref().map(VerifiedIndex::generation_id),
            retain_peer.then_some(b.as_str())
        );
    }
    Ok(())
}

#[test]
fn retained_query_refuses_lease_change_between_pins() -> Result<()> {
    let temp = semantic_tempdir()?;
    let root = temp.path();
    let Fixture {
        active, a, _lock, ..
    } = fixture(root)?;
    let error = retained::try_retained_search_with(
        root,
        &active,
        &mut Default::default(),
        &mut None,
        || {
            acquire_generation_retention_lease(
                source_backed_index_root(root),
                &a,
                "foreign",
                active.generation_id(),
            )?;
            Ok(())
        },
    )
    .err()
    .expect("publication changed");
    assert!(active_generation_changed_during_repin(&error));
    assert!(try_retained_search(root, &active)?.is_none());
    Ok(())
}

#[test]
fn retained_query_uses_indexed_event_lag_and_reloads_config() -> Result<()> {
    // Both dates are decades old. Only the difference between generations matters.
    let temp = semantic_tempdir()?;
    let root = temp.path();
    let Fixture { active, _lock, .. } = fixture_with_times(root, Some(1_000), Some(3_601_001))?;
    let mut active = PinnedSourceBackedGeneration::from_index(active);
    let mut rejection = None;
    assert!(select_retained_search_observed(root, &mut active, false, &mut rejection)?.is_none());
    assert_eq!(
        rejection,
        Some(RetainedSearchRejection::LagExceeded {
            lag_ms: 3_600_001,
            max_lag_ms: 3_600_000
        })
    );
    for (limit, allowed) in [(3601, true), (0, false)] {
        fs::write(
            root.join("config.toml"),
            format!("[search]\nsemantic = true\nsemantic_snapshot_max_lag_seconds = {limit}\n"),
        )?;
        let selected = select_retained_search_observed(root, &mut active, false, &mut rejection)?;
        assert_eq!(selected.is_some(), allowed);
        assert_eq!(
            rejection,
            (!allowed).then_some(RetainedSearchRejection::LagExceeded {
                lag_ms: 3_600_001,
                max_lag_ms: 0
            })
        );
    }
    Ok(())
}

#[test]
fn retained_query_rechecks_publication_on_lag_rejection() -> Result<()> {
    let temp = semantic_tempdir()?;
    let root = temp.path();
    let Fixture { active, _lock, .. } = fixture_with_times(root, Some(1_000), Some(3_601_001))?;
    let error = retained::try_retained_search_with(
        root,
        &active,
        &mut Default::default(),
        &mut None,
        || {
            publish_addition(root, 3)?;
            Ok(())
        },
    )
    .err()
    .expect("the lag calculation used a superseded active generation");
    assert!(active_generation_changed_during_repin(&error));
    Ok(())
}

#[test]
fn retained_query_refuses_a_changed_lag_limit_between_pins() -> Result<()> {
    let temp = semantic_tempdir()?;
    let root = temp.path();
    let Fixture { active, _lock, .. } = fixture_with_times(root, Some(1_000), Some(2_000))?;
    assert!(try_retained_search(root, &active)?.is_some());
    let result = retained::try_retained_search_with(
        root,
        &active,
        &mut Default::default(),
        &mut None,
        || {
            fs::write(
                root.join("config.toml"),
                "[search]\nsemantic = true\nsemantic_snapshot_max_lag_seconds = 0\n",
            )?;
            Ok(())
        },
    )?;
    assert!(result.is_none());
    Ok(())
}

#[test]
fn retained_query_accepts_boundary_and_undated_snapshots() -> Result<()> {
    for (old, new) in [
        (Some(-1), Some(3_599_999)),
        (Some(500), Some(100)),
        (None, Some(8_000_000)),
    ] {
        let temp = semantic_tempdir()?;
        let Fixture { active, _lock, .. } = fixture_with_times(temp.path(), old, new)?;
        assert!(try_retained_search(temp.path(), &active)?.is_some());
    }
    Ok(())
}

#[test]
fn retained_query_reports_stale_heartbeat_at_either_admission_check() -> Result<()> {
    let temp = semantic_tempdir()?;
    let root = temp.path();
    let Fixture {
        active,
        status,
        _lock,
        ..
    } = fixture(root)?;
    let mut active = PinnedSourceBackedGeneration::from_index(active);
    let mut stale = status.clone();
    stale["heartbeat_at_ms"] = json!(ctx_history_core::utc_now().timestamp_millis() - 41_000);
    write_daemon_status(root, &stale)?;
    let mut rejection = None;
    assert!(select_retained_search_observed(root, &mut active, false, &mut rejection)?.is_none());
    assert!(
        matches!(rejection, Some(RetainedSearchRejection::StaleHeartbeat { heartbeat_age_ms }) if heartbeat_age_ms >= 41_000)
    );

    write_daemon_status(root, &status)?;
    assert!(select_retained_search_observed(root, &mut active, false, &mut rejection)?.is_some());
    assert_eq!(rejection, None);
    let result = retained::try_retained_search_with(
        root,
        active.verified_index(),
        &mut Default::default(),
        &mut rejection,
        || write_daemon_status(root, &stale),
    )?;
    assert!(result.is_none());
    assert!(
        matches!(rejection, Some(RetainedSearchRejection::StaleHeartbeat { heartbeat_age_ms }) if heartbeat_age_ms >= 41_000)
    );

    for invalid in [json!(null), json!(0), json!(i64::MAX)] {
        stale["heartbeat_at_ms"] = invalid;
        write_daemon_status(root, &stale)?;
        assert!(
            select_retained_search_observed(root, &mut active, false, &mut rejection)?.is_none()
        );
        assert_eq!(rejection, None);
    }
    Ok(())
}

#[test]
fn retained_query_requires_current_daemon_authority() -> Result<()> {
    let temp = semantic_tempdir()?;
    let root = temp.path();
    let Fixture {
        active,
        status,
        _lock,
        ..
    } = fixture(root)?;
    for (field, value) in [
        ("/status", json!("failed")),
        ("/heartbeat_at_ms", json!(1)),
        ("/semantic_runtime_active", json!(false)),
        ("/config_reload/status", json!("activation_failed")),
        ("/config_reload/requested/semantic_enabled", json!(false)),
    ] {
        let mut invalid = status.clone();
        *invalid.pointer_mut(field).unwrap() = value;
        write_daemon_status(root, &invalid)?;
        assert!(try_retained_search(root, &active)?.is_none(), "{field}");
    }
    write_daemon_status(root, &status)?;
    // A reload can apply the runtime but still fail to reconcile retention.
    let result = retained::try_retained_search_with(
        root,
        &active,
        &mut Default::default(),
        &mut None,
        || {
            let mut invalid = status.clone();
            invalid["config_reload"]["snapshot_error"] = json!("unresolved transition");
            write_daemon_status(root, &invalid)
        },
    )?;
    assert!(result.is_none());
    write_daemon_status(root, &status)?;
    assert!(try_retained_search(root, &active)?.is_some());
    drop(_lock);
    assert!(try_retained_search(root, &active)?.is_none());
    Ok(())
}

fn reject_unowned_progress(missing: bool) -> Result<()> {
    let temp = semantic_tempdir()?;
    let root = temp.path();
    let Fixture {
        active: b,
        status,
        mut job,
        _lock,
        ..
    } = fixture(root)?;
    // The durable ready A receipt predates this daemon and remains eligible.
    assert!(try_retained_search(root, &b)?.is_some());
    job["core_generation_id"] = json!(b.generation_id());
    job["source_generation_ready"] = json!(false);
    job["source_work_remaining"] = json!(true);
    job["status"] = json!("budget_exhausted");
    if missing {
        job.as_object_mut().unwrap().remove("last_run_at_ms");
    } else {
        job["last_run_at_ms"] = json!(status["started_at_ms"].as_i64().unwrap() - 1);
    }
    write_daemon_job_status(&daemon_semantic_job_path(root), &job)?;
    assert!(try_retained_search(root, &b)?.is_none());
    let c = publish_addition(root, 3)?;
    assert!(try_retained_search(root, &c)?.is_none());
    Ok(())
}

#[test]
fn retained_query_rejects_missing_pending_timestamp() -> Result<()> {
    reject_unowned_progress(true)
}

#[test]
fn retained_query_rejects_stale_pending_timestamp() -> Result<()> {
    reject_unowned_progress(false)
}

fn stale_certification(index_root: &Path, slot: &str) -> Result<()> {
    let pointer: Value =
        serde_json::from_slice(&fs::read(index_root.join("active-generation.json"))?)?;
    let directory = pointer[slot]["directory"].as_str().unwrap();
    let path = index_root
        .join("integrity-certifications")
        .join(format!("{directory}.physical-certification.json"));
    let mut cert: Value = serde_json::from_slice(&fs::read(&path)?)?;
    // Simulate an obsolete certification while leaving every Core artifact valid.
    cert["version"] = json!(0);
    fs::write(path, serde_json::to_vec(&cert)?)?;
    Ok(())
}

#[test]
fn retained_query_retry_never_recertifies_active_or_peer() -> Result<()> {
    for retain_peer in [false, true] {
        let temp = semantic_tempdir()?;
        let root = temp.path();
        let index_root = source_backed_index_root(root);
        let Fixture { active, _lock, .. } = fixture(root)?;
        let b = active.generation_id().to_owned();
        let mut active = PinnedSourceBackedGeneration::from_index(active);
        let c = publish_addition(root, 3)?;
        stale_certification(&index_root, "active")?;
        let before = tree_snapshot(&index_root)?;
        let result = select_retained_search(root, &mut active, retain_peer);
        assert!(
            tree_snapshot(&index_root)? == before,
            "active certification changed"
        );
        let error = result.err().expect("obsolete successor certification");
        assert!(matches!(
            error.downcast_ref::<IndexError>(),
            Some(IndexError::ChecksumMismatch)
        ));
        assert_eq!(active.generation_id(), b);
        // Restore the active certification through ordinary fixture maintenance.
        drop(VerifiedIndex::open_pinned(&index_root)?);
        stale_certification(&index_root, "previous")?;
        let before = tree_snapshot(&index_root)?;
        assert!(select_retained_search(root, &mut active, retain_peer)?.is_some());
        assert_eq!(active.generation_id(), c.generation_id());
        let peer = active
            .into_index()
            .into_retained_generation_peer_for_reader();
        assert!(
            tree_snapshot(&index_root)? == before,
            "peer certification changed"
        );
        if retain_peer {
            assert!(matches!(peer, Err(IndexError::ChecksumMismatch)));
        } else {
            assert!(peer?.is_none());
        }
    }
    Ok(())
}

#[test]
fn retained_query_retry_rejects_corrupt_successor() -> Result<()> {
    let temp = semantic_tempdir()?;
    let root = temp.path();
    let index_root = source_backed_index_root(root);
    let Fixture { active, _lock, .. } = fixture(root)?;
    let mut active = PinnedSourceBackedGeneration::from_index(active);
    drop(publish_addition(root, 3)?);
    let pointer: Value =
        serde_json::from_slice(&fs::read(index_root.join("active-generation.json"))?)?;
    let meta = index_root
        .join("index-generations")
        .join(pointer["active"]["directory"].as_str().unwrap())
        .join("meta.json");
    // Preserve parseable Tantivy metadata and the original certificate, but
    // invalidate the physical digest of C. B remains a valid pinned reader.
    OpenOptions::new()
        .append(true)
        .open(&meta)?
        .write_all(b" ")?;
    let before = tree_snapshot(&index_root)?;
    let result = select_retained_search(root, &mut active, false);
    assert!(tree_snapshot(&index_root)? == before);
    let error = result.err().expect("corrupt successor must abort search");
    assert!(matches!(
        error.downcast_ref::<IndexError>(),
        Some(IndexError::ChecksumMismatch)
    ));
    Ok(())
}

#[test]
fn retained_query_preserves_durable_semantic_files_with_live_wal() -> Result<()> {
    let temp = semantic_tempdir()?;
    let root = temp.path();
    let Fixture {
        active,
        a,
        old_event_id,
        _lock,
        ..
    } = fixture(root)?;
    let semantic = source_backed_semantic_vector_path(root);
    let mut writer = SemanticVectorStore::open(&semantic, semantic_model_contract())?;
    writer.settle_snapshots(None)?;
    assert!(writer.stage_complete_snapshot(&a, 1)?);
    let snapshot = || -> Result<DurableTreeSnapshot> {
        let mut files = tree_snapshot(&semantic)?;
        // SQLite reader slots are transient shared coordination.
        files.retain(|(path, _)| path != Path::new("state.sqlite-shm"));
        Ok(files)
    };
    let before = snapshot()?;
    for file in ["state.sqlite", "state.sqlite-wal"] {
        assert!(
            before
                .iter()
                .any(|(path, bytes)| path == Path::new(file) && !bytes.is_empty()),
            "{file}"
        );
    }
    let (pin, adapter) = try_retained_search(root, &active)?.expect("staged A in WAL");
    let mut query = adapter.begin_query(pin.verified_index()).unwrap();
    query.prepare_alternative_with("apple", |_, _, _| Ok(Some((embedding(), 1))))?;
    let (hits, _) = query.search(&default_compiled_filter(), 1)?;
    assert_eq!(hits[0].event.event_id, old_event_id);
    drop(query);
    drop((pin, adapter));
    assert!(before == snapshot()?, "durable semantic state changed");
    drop(writer);
    Ok(())
}
