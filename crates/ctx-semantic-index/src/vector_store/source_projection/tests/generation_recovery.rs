#[test]
fn two_lost_candidate_publications_rebuild_from_flat_authority() -> Result<()> {
    let fixture = Fixture::new(1)?;
    let initial = fixture.publish("two-loss-a", &[(0, bodies("initial", 3))])?;
    let middle = fixture.publish("two-loss-b", &[(0, bodies("middle", 3))])?;
    let target = fixture.publish("two-loss-c", &[(0, bodies("target", 4))])?;
    let mut store = SemanticVectorStore::open(&fixture.semantic_path, semantic_model_contract())?;
    let mut builder = CoreBuilder::default();
    let mut embedder = MarkerEmbedder::default();
    reconcile_all(&mut store, &initial, &mut builder, &mut embedder)?;
    reconcile_all(&mut store, &middle, &mut builder, &mut embedder)?;
    reconcile_all(&mut store, &target, &mut builder, &mut embedder)?;
    let expected = projection_snapshot(&store)?;
    let newest = store.flat.rollback_active_manifest()?;
    let preceding = store.flat.rollback_active_manifest()?;
    assert!(newest.generation > preceding.generation);
    drop(store);

    builder.calls.clear();
    let mut restarted =
        SemanticVectorStore::open(&fixture.semantic_path, semantic_model_contract())?;
    reconcile_all(&mut restarted, &target, &mut builder, &mut embedder)?;
    assert!(
        !builder.calls.is_empty(),
        "lost candidates must trigger a rebuild"
    );
    assert_eq!(projection_snapshot(&restarted)?, expected);
    Ok(())
}

#[test]
fn same_generation_wrong_hash_fails_closed() -> Result<()> {
    let fixture = Fixture::new(1)?;
    let index = fixture.publish("wrong-hash", &[(0, bodies("hash", 2))])?;
    let mut store = SemanticVectorStore::open(&fixture.semantic_path, semantic_model_contract())?;
    store.flat.fail_after_source_frontier_commit_once();
    let error = store
        .reconcile_source_backed_index(
            &index,
            &mut CoreBuilder::default(),
            &mut MarkerEmbedder::default(),
        )
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("injected failure after semantic source frontier commit"));
    let mut frontier = store
        .source_frontier()?
        .ok_or_else(|| anyhow!("staged page lost its frontier"))?;
    frontier.flat_publication.generation_hash = Some("0".repeat(64));
    store.store_source_frontier(&frontier)?;
    drop(store);

    let mut restarted =
        SemanticVectorStore::open(&fixture.semantic_path, semantic_model_contract())?;
    let error = restarted
        .reconcile_source_backed_index(
            &index,
            &mut CoreBuilder::default(),
            &mut MarkerEmbedder::default(),
        )
        .unwrap_err();
    assert!(error.to_string().contains("different manifest hash"));
    Ok(())
}

#[test]
fn disagreeing_retained_candidate_fails_closed() -> Result<()> {
    let fixture = Fixture::new(1)?;
    let index = fixture.publish("candidate-hash", &[(0, bodies("candidate", 2))])?;
    let mut store = SemanticVectorStore::open(&fixture.semantic_path, semantic_model_contract())?;
    store.flat.fail_after_source_finalization_once();
    let error = store
        .reconcile_source_backed_index(
            &index,
            &mut CoreBuilder::default(),
            &mut MarkerEmbedder::default(),
        )
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("injected failure after semantic source finalization"));
    store
        .flat
        .corrupt_retained_source_candidate_hash()
        .map_err(anyhow::Error::new)?;
    drop(store);

    let mut restarted =
        SemanticVectorStore::open(&fixture.semantic_path, semantic_model_contract())?;
    let error = restarted
        .reconcile_source_backed_index(
            &index,
            &mut CoreBuilder::default(),
            &mut MarkerEmbedder::default(),
        )
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("retained Flat source candidate disagrees"));
    Ok(())
}

#[test]
fn full_compaction_preserves_receipts_and_readiness_exactly() -> Result<()> {
    let fixture = Fixture::new(2)?;
    let index = fixture.publish(
        "full-compaction",
        &[
            (
                0,
                vec![
                    "first projected".to_owned(),
                    "<turn_aborted>first filtered</turn_aborted>".to_owned(),
                    "first projected again".to_owned(),
                ],
            ),
            (
                1,
                vec![
                    "second projected".to_owned(),
                    EMPTY_DOCUMENT_TOKEN.to_owned(),
                ],
            ),
        ],
    )?;
    let mut store = SemanticVectorStore::open(&fixture.semantic_path, semantic_model_contract())?;
    reconcile_all(
        &mut store,
        &index,
        &mut CoreBuilder::default(),
        &mut MarkerEmbedder::default(),
    )?;
    let acknowledgement = store
        .source_acknowledgement()?
        .ok_or_else(|| anyhow!("pre-compaction acknowledgement is missing"))?;
    assert_eq!(acknowledgement.semantic_documents, 5);
    assert_eq!(acknowledgement.projected_documents, 3);
    assert_eq!(acknowledgement.filtered_documents, 2);
    let before = projection_snapshot(&store)?;
    let compacted = store.flat.compact().map_err(anyhow::Error::new)?;
    assert!(compacted.published);
    assert_eq!(projection_snapshot(&store)?, before);
    assert_eq!(
        store
            .source_acknowledgement()?
            .ok_or_else(|| anyhow!("post-compaction acknowledgement is missing"))?,
        acknowledgement
    );
    assert!(matches!(
        store.source_backed_generation_pin_exact(index.generation_id(), 5)?,
        SourceBackedGenerationPin::Ready(_)
    ));
    Ok(())
}

#[test]
fn core_advance_mid_catch_up_never_pins_mixed_generation() -> Result<()> {
    let fixture = Fixture::new(2)?;
    let initial = fixture.publish(
        "advance-a",
        &[(0, bodies("stable", 2)), (1, vec!["version a".to_owned()])],
    )?;
    let middle = fixture.publish(
        "advance-b",
        &[(0, bodies("stable", 2)), (1, vec!["version b".to_owned()])],
    )?;
    let newest = fixture.publish(
        "advance-c",
        &[
            (0, bodies("stable-new", 2)),
            (1, vec!["version a".to_owned()]),
        ],
    )?;
    let mut store = SemanticVectorStore::open(&fixture.semantic_path, semantic_model_contract())?;
    let mut builder = CoreBuilder::default();
    let mut embedder = MarkerEmbedder::default();
    reconcile_all(&mut store, &initial, &mut builder, &mut embedder)?;

    builder.calls.clear();
    builder.fail_after = Some(0);
    let error = store
        .reconcile_source_backed_index(&middle, &mut builder, &mut embedder)
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("forced Core projection interruption"));
    assert!(matches!(
        store.source_backed_generation_pin_exact(initial.generation_id(), 3)?,
        SourceBackedGenerationPin::NotReady
    ));
    assert!(matches!(
        store.source_backed_generation_pin_exact(middle.generation_id(), 3)?,
        SourceBackedGenerationPin::NotReady
    ));

    builder.fail_after = None;
    builder.calls.clear();
    let completed = reconcile_all(&mut store, &newest, &mut builder, &mut embedder)?;
    assert_eq!(completed.records_decoded, 2);
    assert_eq!(builder.calls.len(), 2);
    assert!(matches!(
        store.source_backed_generation_pin_exact(newest.generation_id(), 3)?,
        SourceBackedGenerationPin::Ready(_)
    ));
    assert!(matches!(
        store.source_backed_generation_pin_exact(middle.generation_id(), 3)?,
        SourceBackedGenerationPin::NotReady
    ));
    Ok(())
}

fn retained_fixture() -> Result<(Fixture, SemanticVectorStore, String)> {
    let fixture = Fixture::new(2)?;
    let initial = fixture.publish(
        "retained-a",
        &[(0, bodies("stable", 2)), (1, vec!["version a".to_owned()])],
    )?;
    let mut store = open_store(&fixture.semantic_path)?;
    reconcile_all(
        &mut store,
        &initial,
        &mut CoreBuilder::default(),
        &mut MarkerEmbedder::default(),
    )?;
    let a = initial.generation_id().to_owned();
    assert!(matches!(
        store.pin_retained_snapshot(&a, 3)?,
        SourceBackedGenerationPin::NotReady
    ));
    assert!(store.stage_complete_snapshot(&a, 3)?);
    store.settle_snapshots(Some(&a))?;
    Ok((fixture, store, a))
}

fn partial_publications(
    fixture: &Fixture,
    store: &mut SemanticVectorStore,
    names: &[&str],
) -> Result<String> {
    let mut last = String::new();
    for &name in names {
        let index = fixture.publish(name, &[(0, bodies(name, 2)), (1, bodies(name, 1))])?;
        last = index.generation_id().to_owned();
        let prior = store.flat.source_publication_count();
        for _ in 0..4 {
            let outcome = store
                .reconcile_source_backed_index_one_durable_boundary_with_checkpoint_and_progress(
                    &index,
                    &mut CoreBuilder::default(),
                    &mut MarkerEmbedder::default(),
                    &mut || Ok(()),
                    &mut |_| Ok(()),
                )?;
            assert!(!outcome.ready);
            if store.flat.source_publication_count() > prior {
                break;
            }
        }
        assert!(store.flat.source_publication_count() > prior);
    }
    Ok(last)
}

fn corrupt_manifest_payload(path: &Path) -> Result<()> {
    let mut envelope: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
    let created = &mut envelope["manifest"]["created_unix_millis"];
    *created = serde_json::Value::from(created.as_u64().unwrap() ^ 1);
    fs::write(path, serde_json::to_vec(&envelope)?)?;
    Ok(())
}

#[test]
fn retained_flat_bad_digest_recovers_cleanup_during_partial_ingestion() -> Result<()> {
    for damage in ["receipt", "manifest"] {
        let (fixture, mut store, a) = retained_fixture()?;
        let (manifest, _, _) = store.flat.snapshot_files()?;
        partial_publications(&fixture, &mut store, &["advance-b", "advance-c"])?;
        assert!(manifest.exists());
        if damage == "receipt" {
            store.conn.execute(
                "UPDATE semantic_maintenance_state SET value = json_set(value, '$.flat_generation_hash', ?1)
                 WHERE key = 'semantic_snapshot_v1'",
                ["0".repeat(64)],
            )?;
        } else {
            corrupt_manifest_payload(&manifest)?;
        }
        drop(store);
        let mut store = open_store(&fixture.semantic_path)?;
        // Writable open defers cleanup until the daemon settles the damaged receipt.
        assert!(manifest.exists());
        assert!(!matches!(
            store.pin_retained_snapshot(&a, 3),
            Ok(SourceBackedGenerationPin::Ready(_))
        ));
        if !store.snapshot_slots_settled(Some(&a))? {
            store.settle_snapshots(Some(&a))?;
        }
        assert!(store.snapshot_slots_settled(None)?, "{damage}");
        partial_publications(
            &fixture,
            &mut store,
            &["advance-d", "advance-e", "advance-f"],
        )?;
        assert!(!manifest.exists(), "{damage}");
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn retained_flat_transient_manifest_io_preserves_receipt_until_retry() -> Result<()> {
    let (_fixture, mut store, a) = retained_fixture()?;
    let (manifest, _, _) = store.flat.snapshot_files()?;
    let dir = manifest.parent().unwrap();
    let saved = dir.with_extension("saved");
    // ENOTDIR simulates an I/O failure distinct from a missing manifest.
    fs::rename(dir, &saved)?;
    fs::write(dir, b"unavailable")?;
    SemanticVectorStore::protect_snapshot_files(&store.flat, &store.conn)?;
    assert!(!store.snapshot_slots_settled(Some(&a))?);
    assert!(store.settle_snapshots(Some(&a)).is_err());
    assert!(!store.snapshot_slots_settled(Some(&a))?);
    fs::remove_file(dir)?;
    fs::rename(saved, dir)?;
    store.settle_snapshots(Some(&a))?;
    assert!(store.snapshot_slots_settled(Some(&a))?);
    assert!(matches!(
        store.pin_retained_snapshot(&a, 3)?,
        SourceBackedGenerationPin::Ready(_)
    ));
    Ok(())
}

#[test]
fn retained_flat_survives_cleanup_and_restart() -> Result<()> {
    let (fixture, mut store, a) = retained_fixture()?;
    let before = store.flat.source_publication_count();
    let b = partial_publications(
        &fixture,
        &mut store,
        &["advance-b", "advance-c", "advance-d"],
    )?;
    assert!(store.flat.source_publication_count() >= before + 3);
    assert!(store.flat.compact()?.published);
    drop(store);
    drop(open_store(&fixture.semantic_path)?);
    let store =
        SemanticVectorStore::open_read_only(&fixture.semantic_path, semantic_model_contract())?
            .unwrap();
    assert!(matches!(
        store.source_backed_generation_pin_exact(&a, 3)?,
        SourceBackedGenerationPin::NotReady
    ));
    assert!(matches!(
        store.pin_retained_snapshot(&a, 3)?,
        SourceBackedGenerationPin::Ready(_)
    ));
    assert!(matches!(
        store.pin_retained_snapshot(&b, 3)?,
        SourceBackedGenerationPin::NotReady
    ));
    assert!(matches!(
        store.pin_retained_snapshot(&a, 4)?,
        SourceBackedGenerationPin::NotReady
    ));
    Ok(())
}

#[test]
fn retained_flat_requires_every_artifact() -> Result<()> {
    for damage in ["catalog", "manifest", "manifest-payload", "vector"] {
        let (_fixture, store, a) = retained_fixture()?;
        let (manifest, pages, segments) = store.flat.snapshot_files()?;
        match damage {
            "catalog" => fs::remove_file(&pages[0])?,
            "manifest-payload" => corrupt_manifest_payload(&manifest)?,
            "manifest" => {
                let ack = store.source_acknowledgement()?.unwrap();
                let name = manifest
                    .file_name()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .replace(&ack.flat_generation_hash, &"0".repeat(64));
                fs::rename(&manifest, manifest.with_file_name(name))?;
            }
            _ => fs::OpenOptions::new()
                .write(true)
                .open(&segments[0])?
                .set_len(1)?,
        }
        assert!(!matches!(
            store.pin_retained_snapshot(&a, 3),
            Ok(SourceBackedGenerationPin::Ready(_))
        ));
    }
    Ok(())
}

#[test]
fn retained_flat_releases_retired_files() -> Result<()> {
    let (fixture, mut store, a) = retained_fixture()?;
    let (manifest, pages, segments) = store.flat.snapshot_files()?;
    let SourceBackedGenerationPin::Ready(pin) = store.pin_retained_snapshot(&a, 3)? else {
        panic!("expected retained pin");
    };
    store.settle_snapshots(None)?;
    // Drop the second source in B so its vectors are unique to A even
    // accounting for the ordinary previous-manifest rollback window.
    for (name, sources, count) in [
        ("new-b", vec![(0, bodies("stable", 2))], 2),
        (
            "new-c",
            vec![(0, bodies("stable", 2)), (1, bodies("new", 1))],
            3,
        ),
    ] {
        let index = fixture.publish(name, &sources)?;
        reconcile_all(
            &mut store,
            &index,
            &mut CoreBuilder::default(),
            &mut MarkerEmbedder::default(),
        )?;
        assert!(matches!(
            store.source_backed_generation_pin_exact(index.generation_id(), count)?,
            SourceBackedGenerationPin::Ready(_)
        ));
    }
    let scored = pin
        .scan_segments()
        .iter()
        .flat_map(|segment| segment.chunks())
        .map(|chunk| chunk.vector[1])
        .sum::<f32>();
    assert_eq!(scored, 3.0);
    drop(pin);
    drop(store);
    let store = open_store(&fixture.semantic_path)?;
    assert!(!manifest.exists());
    let (_, current_pages, current_segments) = store.flat.snapshot_files()?;
    assert!(segments.iter().any(|file| current_segments.contains(file)));
    assert!(segments.iter().any(|file| !file.exists()));
    for file in pages.iter().chain(&segments) {
        assert_eq!(
            file.exists(),
            current_pages.contains(file) || current_segments.contains(file)
        );
    }
    Ok(())
}

#[test]
fn retained_flat_candidate_survives_interrupted_lease_switch() -> Result<()> {
    let (fixture, mut store, a) = retained_fixture()?;
    let stale_writer = open_store(&fixture.semantic_path)?;
    let next = fixture.publish("handover-b", &[(0, bodies("b", 3))])?;
    let b = next.generation_id();
    store.enable_snapshot_staging();
    store.flat.fail_after_source_acknowledgement_once();
    let error = store
        .reconcile_source_backed_index(
            &next,
            &mut CoreBuilder::default(),
            &mut MarkerEmbedder::default(),
        )
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("injected failure after semantic source acknowledgement"));
    drop(store);
    let mut store = open_store(&fixture.semantic_path)?;
    let latest = fixture.publish("handover-c", &[(0, bodies("c", 3)), (1, bodies("new", 1))])?;
    store.enable_snapshot_staging();
    reconcile_all(
        &mut store,
        &latest,
        &mut CoreBuilder::default(),
        &mut MarkerEmbedder::default(),
    )?;
    assert!(!store.stage_complete_snapshot(latest.generation_id(), 4)?);
    assert!(stale_writer.flat.compact()?.published);
    for core in [&a, b] {
        assert!(matches!(
            store.pin_retained_snapshot(core, 3)?,
            SourceBackedGenerationPin::Ready(_)
        ));
    }
    store.settle_snapshots(Some(b))?;
    assert!(matches!(
        store.pin_retained_snapshot(&a, 3)?,
        SourceBackedGenerationPin::NotReady
    ));
    assert!(matches!(
        store.pin_retained_snapshot(b, 3)?,
        SourceBackedGenerationPin::Ready(_)
    ));
    assert!(store.stage_complete_snapshot(latest.generation_id(), 4)?);
    let SourceBackedGenerationPin::Ready(pin) =
        store.pin_retained_snapshot(latest.generation_id(), 4)?
    else {
        panic!("missing compacted candidate");
    };
    assert_eq!(
        pin.generation(),
        store.flat.active_publication_token()?.generation
    );
    store.settle_snapshots(Some(&a))?;
    assert!(matches!(
        store.pin_retained_snapshot(b, 3)?,
        SourceBackedGenerationPin::NotReady
    ));
    Ok(())
}

#[test]
fn retained_flat_invalid_receipt_defers_cleanup_until_settlement() -> Result<()> {
    let (fixture, mut store, a) = retained_fixture()?;
    let (manifest, _, _) = store.flat.snapshot_files()?;
    store.conn.execute(
        "UPDATE semantic_maintenance_state SET value = 'invalid' WHERE key = 'semantic_snapshot_v1'", [],
    )?;
    let next = fixture.publish(
        "damage-b",
        &[(0, bodies("diff", 3)), (1, bodies("diff", 1))],
    )?;
    reconcile_all(
        &mut store,
        &next,
        &mut CoreBuilder::default(),
        &mut MarkerEmbedder::default(),
    )?;
    drop(store);
    let mut store = open_store(&fixture.semantic_path)?;
    assert!(manifest.exists());
    assert!(!matches!(
        store.pin_retained_snapshot(&a, 3),
        Ok(SourceBackedGenerationPin::Ready(_))
    ));
    store.settle_snapshots(Some(&a))?;
    drop(store);
    drop(open_store(&fixture.semantic_path)?);
    assert!(!manifest.exists());
    Ok(())
}

#[test]
fn retained_flat_never_stages_empty_coverage() -> Result<()> {
    let fixture = Fixture::new(1)?;
    let index = fixture.publish("empty", &[])?;
    let mut store = open_store(&fixture.semantic_path)?;
    store.enable_snapshot_staging();
    reconcile_all(
        &mut store,
        &index,
        &mut CoreBuilder::default(),
        &mut MarkerEmbedder::default(),
    )?;
    assert!(!store.stage_complete_snapshot(index.generation_id(), 0)?);
    assert!(matches!(
        store.source_backed_generation_pin_exact(index.generation_id(), 0)?,
        SourceBackedGenerationPin::ReadyEmpty
    ));
    assert!(matches!(
        store.pin_retained_snapshot(index.generation_id(), 0)?,
        SourceBackedGenerationPin::NotReady
    ));
    Ok(())
}

fn hold_flat_writer(root: &Path) -> Result<fs::File> {
    let writer = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(root.join("flat_writer.lock"))?;
    fs2::FileExt::try_lock_exclusive(&writer)?;
    Ok(writer)
}

#[test]
fn retained_flat_retries_a_busy_writer_and_pins_the_requested_generation() -> Result<()> {
    let (fixture, mut store, a) = retained_fixture()?;
    let original = store.flat.active_publication_token()?.generation;
    partial_publications(&fixture, &mut store, &["advance-b"])?;
    assert_ne!(store.flat.active_publication_token()?.generation, original);
    let reader =
        SemanticVectorStore::open_read_only(&fixture.semantic_path, semantic_model_contract())?
            .unwrap();

    let writer = hold_flat_writer(&fixture.semantic_path)?;
    let mut budget = crate::RetainedLockBudget::default();
    // Release only after the first failed lock attempt, independent of scheduling.
    budget.on_wait(move || fs2::FileExt::unlock(&writer).unwrap());
    let SourceBackedGenerationPin::Ready(pin) =
        reader.pin_retained_snapshot_with_budget(&a, 3, &mut budget, None)?
    else {
        panic!("retained generation unavailable after writer released the lock");
    };
    assert_eq!(pin.generation(), original);
    Ok(())
}

#[test]
fn retained_flat_fails_closed_while_writer_remains_busy() -> Result<()> {
    use crate::vector_store::flat_segments::FlatStoreError;

    let (fixture, _store, a) = retained_fixture()?;
    let reader =
        SemanticVectorStore::open_read_only(&fixture.semantic_path, semantic_model_contract())?
            .unwrap();
    let writer = hold_flat_writer(&fixture.semantic_path)?;
    let Err(error) = reader.pin_retained_snapshot(&a, 3) else {
        panic!("expected lock contention to prevent retained admission");
    };
    assert!(matches!(
        error.downcast_ref::<FlatStoreError>(),
        Some(FlatStoreError::Io { source, .. })
            if source.raw_os_error() == fs2::lock_contended_error().raw_os_error()
    ));
    fs2::FileExt::unlock(&writer)?;
    assert!(matches!(
        reader.pin_retained_snapshot(&a, 3)?,
        SourceBackedGenerationPin::Ready(_)
    ));
    Ok(())
}

#[test]
fn retained_flat_pins_during_writer_turn_and_rejects_bad_receipt() -> Result<()> {
    let (fixture, store, a) = retained_fixture()?;
    let reader =
        SemanticVectorStore::open_read_only(&fixture.semantic_path, semantic_model_contract())?
            .unwrap();
    store.flat.begin_source_generation_view()?;
    assert!(matches!(
        reader.pin_retained_snapshot(&a, 3)?,
        SourceBackedGenerationPin::Ready(_)
    ));
    store.flat.end_source_generation_view()?;

    let original = store.source_acknowledgement()?.unwrap();
    for field in [
        "semantic_policy_fingerprint",
        "contract_fingerprint",
        "consumer_build_id",
        "source_receipts_hash",
        "flat_generation_hash",
    ] {
        let mut damaged = serde_json::to_value(&original)?;
        damaged[field] = serde_json::Value::String("0".repeat(64));
        store.conn.execute(
            "UPDATE semantic_maintenance_state SET value = ?1 WHERE key = 'semantic_snapshot_v1'",
            [damaged.to_string()],
        )?;
        assert!(
            !matches!(
                reader.pin_retained_snapshot(&a, 3),
                Ok(SourceBackedGenerationPin::Ready(_))
            ),
            "{field}"
        );
    }
    assert!(matches!(
        reader.source_backed_generation_pin_exact(&a, 3)?,
        SourceBackedGenerationPin::Ready(_)
    ));
    Ok(())
}

#[cfg(unix)]
#[test]
fn retained_cached_pin_rejects_replaced_same_size_vector_and_busy_writer() -> Result<()> {
    let (fixture, store, a) = retained_fixture()?;
    let reader = SemanticVectorStore::open_read_only(
        &fixture.semantic_path, semantic_model_contract()
    )?.unwrap();
    let mut cache = crate::RetainedSnapshotCache::default();
    let mut budget = crate::RetainedLockBudget::default();
    for hit in [false, true] {
        assert!(matches!(
            reader.pin_retained_snapshot_with_budget(&a, 3, &mut budget, Some(&mut cache))?,
            SourceBackedGenerationPin::Ready(_)
        ));
        assert_eq!(cache.was_hit(), hit);
    }
    let writer = hold_flat_writer(&fixture.semantic_path)?;
    budget.account_spent_nanos(1_000_000_000);
    assert!(reader.pin_retained_snapshot_with_budget(&a, 3, &mut budget, Some(&mut cache)).is_err());
    fs2::FileExt::unlock(&writer)?;

    let (_, _, segments) = store.flat.snapshot_files()?;
    let vector = &segments[0];
    let mut contents = fs::read(vector)?;
    *contents.last_mut().unwrap() ^= 1;
    let replacement = vector.with_extension("replacement");
    fs::write(&replacement, contents)?;
    fs::rename(replacement, vector)?;
    assert!(!matches!(
        reader.pin_retained_snapshot_with_budget(&a, 3, &mut budget, Some(&mut cache)),
        Ok(SourceBackedGenerationPin::Ready(_))
    ));
    Ok(())
}
