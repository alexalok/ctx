use super::*;
use ctx_history_index::promote_semantic_lease;

fn retained_fixture(root: &Path) -> Result<(SemanticVectorStore, Value)> {
    let a = publish_generation(root, &[("/a", "apple"), ("/b", "pear")])?;
    let contract = semantic_model_contract();
    let mut store = SemanticVectorStore::open(&source_backed_semantic_vector_path(root), contract)?;
    assert!(store.stage_complete_snapshot(a.generation_id(), a.semantic_eligible_event_count()?)?);
    assert!(promote_semantic_lease(
        &source_backed_index_root(root),
        a.generation_id()
    )?);
    store.settle_snapshots(Some(a.generation_id()))?;
    let b = publish_core(root, "b.jsonl", &[("/c", "plum")])?;
    let request = json!({
        "op":"pin_retained",
        "schema_version":DAEMON_SEMANTIC_QUERY_SCHEMA_VERSION,
        "model_key":contract.model_key(),
        "model_contract_fingerprint":contract.fingerprint(),
        "executor_route_identity":contract.executor_route_identity(),
        "core_generation_id":a.generation_id(),
        "active_generation_id":b.generation_id(),
        "lock_wait_ns":50_000_000,
    });
    Ok((store, request))
}

fn scan_request(pin: &Value) -> Value {
    assert_eq!(pin["ok"], true, "{pin}");
    assert_eq!(pin["lock_wait_ns"], 50_000_000);
    let mut query = vec![0.0_f32; semantic_model_contract().dimensions()];
    query[0] = 1.0;
    let mut scan = pin.clone();
    scan["op"] = json!("scan_retained");
    scan["filter"] = json!(EventSearchFilters {
        workspace: Some("/a".into()),
        ..Default::default()
    });
    scan["candidate_limit"] = json!(10);
    scan["embeddings_hex"] = json!([encode_f32_le_hex(&query)]);
    scan
}

#[test]
fn retained_scans_share_validation_and_survive_promotion() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let (mut store, request) = retained_fixture(root)?;
    let handler = ctx_authenticated_request_handler(
        root,
        SharedSemanticRuntime::default(),
        Arc::new(crate::source_backed_refresh_adapter::refresh_engine(
            &crate::test_support::CONFIG,
        )),
        Arc::new(crate::daemon_wakeup::DaemonWakeup::default()),
        &crate::test_support::CONFIG,
    );
    for (key, bad) in [
        ("schema_version", json!(1)),
        ("model_contract_fingerprint", Value::Null),
        ("executor_route_identity", json!("wrong")),
        ("active_generation_id", json!("0".repeat(64))),
        ("core_generation_id", json!("0".repeat(64))),
    ] {
        let mut invalid = request.clone();
        invalid[key] = bad;
        assert_eq!(
            handler.semantic_query_response(&invalid)["ok"],
            false,
            "{key}"
        );
    }
    let pins = std::thread::scope(|scope| {
        let other = scope.spawn(|| handler.semantic_query_response(&request));
        [
            handler.semantic_query_response(&request),
            other.join().unwrap(),
        ]
    });
    let [one, two] = pins.each_ref().map(scan_request);
    assert_ne!(one["retained_token"], two["retained_token"]);
    let abandoned = scan_request(&handler.semantic_query_response(&request));
    let mut release = abandoned.clone();
    release["op"] = json!("release_retained");
    assert_eq!(handler.semantic_query_response(&release)["ok"], true);
    assert_eq!(handler.semantic_query_response(&abandoned)["ok"], false);
    let mut wrong = scan_request(&handler.semantic_query_response(&request));
    wrong["flat_generation_hash"] = json!("0".repeat(64));
    assert_eq!(handler.semantic_query_response(&wrong)["ok"], false);

    // Committed handover retires the old pair for new readers, not in-flight scans.
    assert!(promote_semantic_lease(
        &source_backed_index_root(root),
        request["active_generation_id"].as_str().unwrap()
    )?);
    store.settle_snapshots(None)?;
    assert_eq!(handler.semantic_query_response(&request)["ok"], false);
    let first = handler.semantic_query_response(&one);
    let second = handler.semantic_query_response(&two);
    assert_eq!(first["ok"], true, "{first}");
    assert_eq!(second["ok"], true, "{second}");
    assert_eq!(first["hits"], second["hits"]);
    assert_eq!(first["hits"].as_array().unwrap().len(), 1);
    let mut hits = [first, second].map(|result| {
        result["diagnostics"]["retained_cache_hit"]
            .as_bool()
            .unwrap()
    });
    hits.sort();
    assert_eq!(hits, [false, true]);
    assert_eq!(handler.semantic_query_response(&one)["ok"], false);
    Ok(())
}

#[test]
fn retained_cache_rechecks_receipts_and_lease() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let (store, mut request) = retained_fixture(root)?;
    let cache = DaemonSemanticScanCache::default();
    let send = |r: &Value| {
        handle_scan_generation(
            root,
            &cache,
            semantic_model_contract(),
            DAEMON_SEMANTIC_QUERY_SCHEMA_VERSION,
            r,
        )
    };
    for hit in [false, true] {
        let response = send(&scan_request(&send(&request)?))?;
        assert_eq!(response["diagnostics"]["retained_cache_hit"], hit);
    }
    let mut stale = request.clone();
    stale["active_generation_id"] = json!("0".repeat(64));
    assert_eq!(send(&stale)?["ok"], false);
    let response = send(&scan_request(&send(&request)?))?;
    assert_eq!(response["diagnostics"]["retained_cache_hit"], true);
    let next = publish_core(root, "c.jsonl", &[("/d", "orange")])?;
    assert_eq!(send(&request)?["ok"], false);
    request["active_generation_id"] = json!(next.generation_id());
    let response = send(&scan_request(&send(&request)?))?;
    assert_eq!(response["diagnostics"]["retained_cache_hit"], false);
    ctx_semantic_index::test_support::edit_snapshot_receipt(&store, |r| {
        r["semantic_documents"] = json!(1)
    })?;
    assert_eq!(send(&request)?["ok"], false);
    Ok(())
}
