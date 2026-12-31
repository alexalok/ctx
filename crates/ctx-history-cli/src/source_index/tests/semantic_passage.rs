use super::*;
use ctx_daemon_cli::RetainedSearchRejection;
use ctx_history_read_application::{
    execute_search_observed, plan_search, GenerationRead, GenerationReadRequest,
    GenerationReadTarget, HistorySemanticBatch, HistorySemanticError, HistorySemanticPort,
    HistorySemanticQuery, SearchApplicationReadModelInput, SearchApplicationRequest, SearchPolicy,
    SearchRenderMetrics, SearchResultCommands, SemanticAvailability,
};
use ctx_semantic_index::{
    semantic_model_contract, source_backed_semantic_vector_path, SemanticBatchEmbedder,
    SemanticChunkDocument, SemanticQueryPin, SemanticVectorStore,
    SourceBackedSemanticDocumentBuilder,
};

const PASSAGE_QUERY: &str = "quartzmarigold";

// Deterministic executor: the literal marker, not a model or network service,
// selects the chunk. All projection, scoring and output code is production.
struct MarkerEmbedder;

impl SemanticBatchEmbedder for MarkerEmbedder {
    fn document_fits(&mut self, _: &str) -> anyhow::Result<bool> {
        Ok(true)
    }

    fn embed_chunks(&mut self, chunks: &[SemanticChunkDocument]) -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(chunks
            .iter()
            .map(|chunk| marker_vector(chunk.text()))
            .collect())
    }
}

fn marker_vector(text: &str) -> Vec<f32> {
    let mut vector = vec![0.0; semantic_model_contract().dimensions()];
    vector[usize::from(!text.contains(PASSAGE_QUERY))] = 1.0;
    vector
}

struct PassagePort(PathBuf, usize, bool);
struct PassageQuery<'a> {
    index: &'a VerifiedIndex,
    pin: SemanticQueryPin,
    vectors: Vec<Vec<f32>>,
    query_dimension: usize,
    corrupt_passage: bool,
    fruit_hook: Option<&'a QueryHook>,
}

impl HistorySemanticPort for PassagePort {
    type Query<'a> = PassageQuery<'a>;

    fn begin_query<'a>(
        &'a self,
        index: &'a VerifiedIndex,
    ) -> Result<Self::Query<'a>, HistorySemanticError> {
        Ok(PassageQuery {
            index,
            pin: SemanticQueryPin::preflight(index, &self.0, semantic_model_contract())
                .map_err(|error| HistorySemanticError::failed(error.to_string()))?,
            vectors: Vec::new(),
            query_dimension: self.1,
            corrupt_passage: self.2,
            fruit_hook: None,
        })
    }
}

impl HistorySemanticQuery for PassageQuery<'_> {
    fn resolve_passage(
        &mut self,
        event: &ctx_history_index::RankedEventRef,
        evidence: &ctx_history_index::SemanticSearchEvidence,
    ) -> Result<ctx_history_index::SemanticPassageSource, HistorySemanticError> {
        let mut evidence = evidence.clone();
        if self.corrupt_passage {
            evidence.source_text_hash = "00".repeat(32);
        }
        self.pin
            .resolve_passage(self.index, semantic_model_contract(), event, &evidence)
            .map_err(|error| {
                if let Some(typed) = error.downcast_ref::<ctx_semantic_index::SemanticNotReady>() {
                    HistorySemanticError::not_ready(
                        ctx_history_read_application::SemanticReason::from_adapter_code(
                            typed.code(),
                        ),
                        typed.detail(),
                        typed.retryable(),
                    )
                } else {
                    HistorySemanticError::failed(error.to_string())
                }
            })
    }

    fn prepare_alternative(&mut self, query: &str) -> Result<Value, HistorySemanticError> {
        assert!(!query.is_empty());
        let mut vector = vec![0.0; semantic_model_contract().dimensions()];
        let dimension = if let Some(hook) = self.fruit_hook {
            hook()?;
            usize::from(!fruit(query))
        } else {
            self.query_dimension
        };
        vector[dimension] = 1.0;
        self.vectors.push(vector);
        Ok(json!({}))
    }

    fn candidates(
        &mut self,
        filter: &CompiledSearchFilter,
        limit: usize,
    ) -> Result<HistorySemanticBatch, HistorySemanticError> {
        let (candidates, diagnostics) =
            self.pin
                .search(self.index, filter, &self.vectors, limit)
                .map_err(|error| HistorySemanticError::failed(error.to_string()))?;
        Ok(HistorySemanticBatch {
            candidates,
            diagnostics,
        })
    }
}

fn passage_fixture(bodies: &[(&str, String)]) -> (tempfile::TempDir, Vec<CoreEventRecord>) {
    passage_fixture_with_embedder(bodies, &mut MarkerEmbedder)
}

fn passage_fixture_with_embedder(
    bodies: &[(&str, String)],
    embedder: &mut dyn SemanticBatchEmbedder,
) -> (tempfile::TempDir, Vec<CoreEventRecord>) {
    let temp = tempdir().unwrap();
    let records = bodies
        .iter()
        .enumerate()
        .map(|(position, (role, body))| {
            let mut event = fixture_event(
                CaptureProvider::Codex,
                "codex_session_jsonl",
                91,
                position as u64 + 1,
            );
            event.role = Some(role.to_string());
            fixture_core_event(&event, body.clone())
        })
        .collect::<Vec<_>>();
    append_fixture_session(temp.path(), &records, 91);
    let index = VerifiedIndex::open_pinned(index_root(temp.path())).unwrap();
    let mut store = SemanticVectorStore::open(
        &source_backed_semantic_vector_path(temp.path()),
        semantic_model_contract(),
    )
    .unwrap();
    let mut builder = SourceBackedSemanticDocumentBuilder::new(&index);
    loop {
        let outcome = store
            .reconcile_source_backed_index(&index, &mut builder, embedder)
            .unwrap();
        if !outcome.work_remaining() {
            break;
        }
    }
    drop(store);
    (temp, records)
}

fn passage_output(
    data_root: &Path,
    requested: SourceSearchRequest,
    query_dimension: usize,
) -> (Value, String) {
    let mut result = passage_application(data_root, requested, query_dimension, false).unwrap();
    let commands = result
        .query()
        .collection
        .result_window
        .hits
        .iter()
        .map(|_| SearchResultCommands {
            suggested_next_commands: Vec::new(),
        })
        .collect::<Vec<_>>();
    let value = result
        .render_read_model(SearchApplicationReadModelInput {
            commands: &commands,
            freshness_mode: "off",
            generated_at: "2026-09-06T00:00:00Z",
            semantic_fallback_code: None,
            semantic_fallback_detail: None,
            metrics: SearchRenderMetrics {
                refresh_status: "existing_generation",
                refresh_source_count: 1,
                query_duration: result.query_duration(),
            },
        })
        .unwrap();
    let context = RenderContext::for_test(TestContext::pipe(StreamKind::Stdout));
    let compact = result.project_read_model(&value).unwrap();
    let human = render::render_search_document(&compact, false, &context).render_plain();
    (value, human)
}

fn semantic_request(query: &str) -> SourceSearchRequest {
    let mut requested = request(RefreshArg::Off);
    requested.query = query.to_owned();
    requested.backend = Some(SearchBackendArg::Semantic);
    requested
}

fn assert_cited_text(value: &Value, records: &[CoreEventRecord]) {
    let result = &value["results"][0];
    let snippet = result["snippet"].as_str().unwrap();
    for citation in result["semantic_passage"]["citations"].as_array().unwrap() {
        let record = records
            .iter()
            .find(|record| citation["ctx_event_id"] == record.event_id.to_string())
            .unwrap();
        let range = citation["normalized_body_char_range"].as_array().unwrap();
        let start = range[0].as_u64().unwrap() as usize;
        let end = range[1].as_u64().unwrap() as usize;
        let cited = record
            .core_record
            .content
            .meaningful_text()
            .chars()
            .skip(start)
            .take(end - start)
            .collect::<String>();
        assert!(!cited.is_empty());
        assert!(
            snippet.contains(&cited),
            "snippet must contain its exact cited Core text: {citation}"
        );
    }
}

#[test]
fn semantic_passage_supported_output_keeps_anchor_and_selected_assistant() {
    let bodies = [
        ("user", "Explain the rollout decision.".to_owned()),
        ("assistant", "Earlier incorrect answer.".to_owned()),
        (
            "assistant",
            format!(
                "{} The final answer is {PASSAGE_QUERY}.",
                "ordinary context ".repeat(200)
            ),
        ),
        ("user", "Next unrelated turn.".to_owned()),
        ("assistant", "Unrelated answer.".to_owned()),
    ];
    let (temp, records) = passage_fixture(&bodies);
    assert_eq!(
        bodies
            .iter()
            .filter(|(_, body)| body.contains(PASSAGE_QUERY))
            .count(),
        1
    );
    for backend in [SearchBackendArg::Semantic, SearchBackendArg::Hybrid] {
        let mut request = semantic_request(PASSAGE_QUERY);
        request.backend = Some(backend);
        // Keep the semantic anchor as champion when the lexical assistant also matches.
        request.semantic_weight = 0.75;
        let (value, human) = passage_output(temp.path(), request, 0);
        println!(
            "SEARCH_JSON\n{}\nSEARCH_HUMAN\n{}",
            serde_json::to_string_pretty(&value).unwrap(),
            human
        );
        let result = &value["results"][0];
        assert_eq!(result["ctx_event_id"], records[0].event_id.to_string());
        assert_eq!(result["item_id"], records[0].session_id.to_string());
        assert!(
            result["snippet"].as_str().unwrap().contains(PASSAGE_QUERY),
            "supported search output lost the winning assistant passage"
        );
        let citations = result["semantic_passage"]["citations"].as_array().unwrap();
        assert_eq!(citations.len(), 1);
        assert_eq!(
            citations[0]["ctx_event_id"],
            records[2].event_id.to_string()
        );
        assert_eq!(citations[0]["role"], "assistant");
        assert!(human.contains(PASSAGE_QUERY));
        assert!(human.contains("Passage") && human.contains("assistant"));
        assert!(human.contains(&records[2].event_id.as_uuid().simple().to_string()[..8]));
        assert_cited_text(&value, &records);
    }
}

#[test]
fn semantic_passage_cross_member_unicode_trim_and_dense_identity() {
    let (temp, records) = passage_fixture(&[
        ("user", "  \t請解釋 e\u{301} 👩‍💻  ".to_owned()),
        (
            "assistant",
            format!("\n  {PASSAGE_QUERY} 答案 e\u{301} 👩‍💻   "),
        ),
    ]);
    let mut request = semantic_request(PASSAGE_QUERY);
    request.events = true;
    let (value, human) = passage_output(temp.path(), request, 0);
    let result = &value["results"][0];
    assert_eq!(result["item_id"], records[0].event_id.to_string());
    let citations = result["semantic_passage"]["citations"].as_array().unwrap();
    assert_eq!(citations.len(), 2);
    assert_eq!(citations[0]["normalized_body_char_range"][0], 3);
    assert_eq!(citations[1]["normalized_body_char_range"][0], 3);
    assert!(human.contains("user") && human.contains("assistant"));
    assert_cited_text(&value, &records);
}

#[test]
fn semantic_passage_unpaired_and_no_positive_winner() {
    let (temp, records) = passage_fixture(&[("user", format!("  {PASSAGE_QUERY} alone  "))]);
    let (value, _) = passage_output(temp.path(), semantic_request(PASSAGE_QUERY), 0);
    assert_eq!(
        value["results"][0]["semantic_passage"]["citations"][0]["ctx_event_id"],
        records[0].event_id.to_string()
    );
    assert_cited_text(&value, &records);
    let (empty, _) = passage_output(temp.path(), semantic_request(PASSAGE_QUERY), 2);
    assert_eq!(empty["results"].as_array().unwrap().len(), 0);
    let mut request = semantic_request(PASSAGE_QUERY);
    request.backend = Some(SearchBackendArg::Hybrid);
    let (lexical, _) = passage_output(temp.path(), request, 2);
    assert!(lexical["results"][0].get("semantic_passage").is_none());
    assert!(lexical["results"][0]["snippet"]
        .as_str()
        .unwrap()
        .contains(PASSAGE_QUERY));
}

#[test]
fn semantic_passage_ties_keep_first_chunk_and_query_and_ignore_terms_outside_winner() {
    let first = format!(
        "{PASSAGE_QUERY} first winning passage. {}",
        "padding ".repeat(250)
    );
    let body = format!(
        "{first}{PASSAGE_QUERY} second passage. {} offspanquery",
        "padding ".repeat(250)
    );
    let (temp, records) = passage_fixture(&[("user", "Question.".to_owned()), ("assistant", body)]);
    let mut request = semantic_request("offspanquery");
    request.terms = vec!["secondalternative".to_owned()];
    let (value, _) = passage_output(temp.path(), request, 0);
    let result = &value["results"][0];
    assert_eq!(result["semantic_passage"]["query_ordinal"], 0);
    assert_eq!(result["semantic_passage"]["source_char_range"][0], 0);
    assert!(result["snippet"]
        .as_str()
        .unwrap()
        .contains("first winning passage"));
    assert!(!result["snippet"].as_str().unwrap().contains("offspanquery"));
    assert_cited_text(&value, &records);
}

#[test]
fn semantic_passage_source_cap_and_snippet_limits_preserve_exact_citation() {
    use unicode_segmentation::UnicodeSegmentation as _;
    let body = format!(
        "  {PASSAGE_QUERY} {} outsidecaptoken",
        "界e\u{301}👩‍💻 ".repeat(12000)
    );
    let (temp, records) = passage_fixture(&[("user", "Question.".to_owned()), ("assistant", body)]);
    let (value, _) = passage_output(temp.path(), semantic_request(PASSAGE_QUERY), 0);
    let result = &value["results"][0];
    let snippet = result["snippet"].as_str().unwrap();
    assert!(snippet.graphemes(true).count() <= SEARCH_SNIPPET_MAX_CHARS);
    assert!(snippet.len() <= SEARCH_SNIPPET_MAX_BYTES);
    assert_eq!(result["snippet_truncated"], true);
    assert!(
        result["semantic_passage"]["source_char_range"][1]
            .as_u64()
            .unwrap()
            <= 65536
    );
    assert!(!snippet.contains("outsidecaptoken"));
    assert_cited_text(&value, &records);
}

#[test]
fn semantic_passage_rejects_wrong_hash_generation_identity_and_coordinates() {
    let (temp, records) = passage_fixture(&[
        ("user", "Question".to_owned()),
        ("assistant", PASSAGE_QUERY.to_owned()),
    ]);
    let index = VerifiedIndex::open_pinned(index_root(temp.path())).unwrap();
    let mut pin =
        SemanticQueryPin::preflight(&index, temp.path(), semantic_model_contract()).unwrap();
    let filter = CompiledSearchFilter::compile(EventSearchFilters::default()).unwrap();
    let (candidates, _) = pin
        .search(&index, &filter, &[marker_vector(PASSAGE_QUERY)], 10)
        .unwrap();
    let hit = &candidates[0];
    let evidence = hit.semantic_evidence.as_ref().unwrap();
    let resolved = pin
        .resolve_passage(&index, semantic_model_contract(), &hit.event, evidence)
        .unwrap();
    assert_eq!(resolved.members[1].event.event_id, records[1].event_id);
    for changed in 0..4 {
        let mut evidence = evidence.clone();
        let mut event = hit.event.clone();
        match changed {
            0 => evidence.source_text_hash = "00".repeat(32),
            1 => evidence.core_generation_id = "wrong-generation".to_owned(),
            2 => event.event_identity_digest = [0; 32],
            _ => evidence.end_char = usize::MAX,
        }
        assert!(pin
            .resolve_passage(&index, semantic_model_contract(), &event, &evidence)
            .is_err());
    }
}

fn passage_application(
    data_root: &Path,
    requested: SourceSearchRequest,
    query_dimension: usize,
    corrupt_passage: bool,
) -> Result<
    ctx_history_read_application::SearchApplicationResult,
    ctx_history_read_application::ObservedSearchApplicationError<anyhow::Error>,
> {
    let plan = plan_search(
        requested,
        SearchPolicy {
            default_backend: SearchBackendArg::Semantic,
            semantic: SemanticAvailability::Available,
        },
    )
    .unwrap();
    let mut generation = |_: &GenerationReadRequest| -> anyhow::Result<GenerationRead> {
        Ok(GenerationRead::new(
            VerifiedIndex::open_pinned(index_root(data_root))?,
            None,
        ))
    };
    execute_search_observed(
        SearchApplicationRequest {
            plan,
            generation_target: GenerationReadTarget::Active,
            compact_projection: false,
            active_session: None,
        },
        &mut generation,
        &PassagePort(data_root.to_owned(), query_dimension, corrupt_passage),
    )
}

struct SelectedWindowEmbedder(fn(&str) -> bool);
impl SemanticBatchEmbedder for SelectedWindowEmbedder {
    fn document_fits(&mut self, _: &str) -> anyhow::Result<bool> {
        Ok(true)
    }
    fn embed_chunks(&mut self, chunks: &[SemanticChunkDocument]) -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(chunks
            .iter()
            .map(|chunk| {
                let mut vector = vec![0.0; semantic_model_contract().dimensions()];
                vector[usize::from(!(self.0)(chunk.text()))] = 1.0;
                vector
            })
            .collect())
    }
}

#[test]
fn semantic_passage_cap_does_not_display_a_grapheme_continuing_after_scalar_65536() {
    // Composite prefix is six scalars. Z is source scalar65535, and its mark
    // lies outside the unchanged scalar-capped indexing/hash source.
    let mut body = "p ".repeat(32700);
    body.push_str("endcapmarker ");
    body.push_str(&" ".repeat(65529 - body.chars().count()));
    body.push_str("Z\u{301}");
    let (temp, records) = passage_fixture_with_embedder(
        &[("user", body)],
        &mut SelectedWindowEmbedder(|text| text.ends_with('Z')),
    );
    let (value, human) = passage_output(temp.path(), semantic_request("endcapmarker Z"), 0);
    let result = &value["results"][0];
    assert_eq!(result["semantic_passage"]["source_char_range"][1], 65536);
    assert!(result["snippet"].as_str().unwrap().contains("endcapmarker"));
    assert!(!result["snippet"].as_str().unwrap().contains('Z'));
    assert!(!human.contains('Z'));
    for citation in result["semantic_passage"]["citations"].as_array().unwrap() {
        assert!(citation["normalized_body_char_range"][1].as_u64().unwrap() <= 65529);
    }
    assert_cited_text(&value, &records);
}

#[test]
fn semantic_passage_undisplayable_grapheme_is_empty_truncated_without_citation() {
    let body = format!("Z{}", "\u{301}".repeat(5000));
    let (temp, records) = passage_fixture_with_embedder(
        &[("user", body)],
        &mut SelectedWindowEmbedder(|text| {
            !text.contains('Z') && text.chars().filter(|ch| *ch == '\u{301}').count() > 900
        }),
    );
    let (value, human) = passage_output(temp.path(), semantic_request("unrelatedquery"), 0);
    let result = &value["results"][0];
    assert_eq!(result["ctx_event_id"], records[0].event_id.to_string());
    assert_eq!(result["snippet"], "");
    assert_eq!(result["snippet_truncated"], true);
    assert!(result.get("semantic_passage").is_none());
    assert!(!human.contains("Passage"));
}

#[test]
fn semantic_passage_integrity_failure_is_typed_and_hybrid_uses_existing_fallback() {
    let (temp, _) = passage_fixture(&[
        ("user", format!("{PASSAGE_QUERY} question")),
        ("assistant", "answer".to_owned()),
    ]);
    let error = passage_application(temp.path(), semantic_request(PASSAGE_QUERY), 0, true)
        .err()
        .unwrap();
    assert!(format!("{error:?}").contains("ProjectionEventMismatch"));
    let mut request = semantic_request(PASSAGE_QUERY);
    request.backend = Some(SearchBackendArg::Hybrid);
    let result = passage_application(temp.path(), request, 0, true).unwrap();
    assert_eq!(
        result.query().collection.effective_backend,
        SearchBackendArg::Lexical
    );
    assert_eq!(
        result
            .query()
            .collection
            .semantic_fallback
            .as_ref()
            .unwrap()
            .reason,
        Some(ctx_history_read_application::SemanticReason::ProjectionEventMismatch)
    );
    assert!(result
        .query()
        .presentations
        .iter()
        .all(|presentation| presentation.semantic_passage.is_none()));
}

fn fruit(text: &str) -> bool {
    text.contains("apple") || text.contains("orchard")
}

fn fruit_store(root: &Path) -> SemanticVectorStore {
    SemanticVectorStore::open(
        &source_backed_semantic_vector_path(root),
        semantic_model_contract(),
    )
    .unwrap()
}

fn promote_fruit(root: &Path, index: &VerifiedIndex, store: &mut SemanticVectorStore) {
    assert!(store
        .stage_complete_snapshot(
            index.generation_id(),
            index.semantic_eligible_event_count().unwrap()
        )
        .unwrap());
    assert!(
        ctx_history_index::promote_semantic_lease(&index_root(root), index.generation_id())
            .unwrap()
    );
    store.settle_snapshots(Some(index.generation_id())).unwrap();
}

fn seed_fruit() -> (tempfile::TempDir, Vec<CoreEventRecord>) {
    let (temp, records) = passage_fixture_with_embedder(
        &[("user", "The orchard is full of pears.".into())],
        &mut SelectedWindowEmbedder(fruit),
    );
    let index = VerifiedIndex::open_pinned(index_root(temp.path())).unwrap();
    promote_fruit(temp.path(), &index, &mut fruit_store(temp.path()));
    (temp, records)
}

fn add_fruit(root: &Path, lineage: u8, body: &str, old: &CoreEventRecord) -> CoreEventRecord {
    let mut event = fixture_event(CaptureProvider::Codex, "codex_session_jsonl", lineage, 1);
    event.role = Some("user".to_owned());
    event.occurred_at_unix_ms = Some(1_785_672_000_123 + i64::from(lineage) * 1_000);
    let mut record = fixture_core_event(&event, body);
    let prefix = old.session_id.as_uuid().as_bytes()[..4].try_into().unwrap();
    force_compact_identity_prefix(&mut record, prefix, lineage);
    append_fixture_session(root, std::slice::from_ref(&record), lineage);
    record
}

use ctx_daemon_cli::PinnedSourceBackedGeneration;
use ctx_history_read_application::{ActiveSessionExclusion, RetainedPeerRead, SemanticReason};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const DEADLINE: Duration = Duration::from_secs(90);
type QueryHook = Arc<dyn Fn() -> Result<(), HistorySemanticError> + Send + Sync>;

// Substitute deterministic query embeddings at the admitted port boundary.
// Retention, both pins, filter resolution, ranking, citations and output are real.
struct FruitPort {
    root: PathBuf,
    admitted: Option<Mutex<Option<SemanticQueryPin>>>,
    hook: Option<QueryHook>,
}

impl HistorySemanticPort for FruitPort {
    type Query<'a> = PassageQuery<'a>;

    fn begin_query<'a>(
        &'a self,
        index: &'a VerifiedIndex,
    ) -> Result<Self::Query<'a>, HistorySemanticError> {
        let pin = match &self.admitted {
            Some(slot) => slot.lock().unwrap().take().expect("one retained query"),
            None => SemanticQueryPin::preflight(index, &self.root, semantic_model_contract())
                .map_err(|error| {
                    if let Some(typed) =
                        error.downcast_ref::<ctx_semantic_index::SemanticNotReady>()
                    {
                        HistorySemanticError::not_ready(
                            SemanticReason::from_adapter_code(typed.code()),
                            typed.detail(),
                            typed.retryable(),
                        )
                    } else {
                        HistorySemanticError::failed(error.to_string())
                    }
                })?,
        };
        Ok(PassageQuery {
            index,
            pin,
            vectors: Vec::new(),
            query_dimension: 0,
            corrupt_passage: false,
            fruit_hook: self.hook.as_ref(),
        })
    }
}

struct FruitSearch<'a> {
    root: &'a Path,
    mode: RefreshArg,
    config: config::AppConfig,
    active: Option<ActiveSessionExclusion>,
    hook: QueryHook,
    retained_rejection: Option<RetainedSearchRejection>,
}

impl<'a> FruitSearch<'a> {
    fn new(root: &'a Path, mode: RefreshArg) -> Self {
        Self {
            root,
            mode,
            config: history_config(true, true),
            active: None,
            hook: Arc::new(|| Ok(())),
            retained_rejection: None,
        }
    }

    fn run(
        &self,
        req: SourceSearchRequest,
        json_output: bool,
        width: usize,
    ) -> anyhow::Result<(String, String)> {
        self.run_observed(
            req,
            json_output,
            width,
            &mut crate::SearchExecutionObservation::default(),
        )
    }

    fn run_observed(
        &self,
        req: SourceSearchRequest,
        json_output: bool,
        width: usize,
        observation: &mut crate::SearchExecutionObservation,
    ) -> anyhow::Result<(String, String)> {
        let root = self.root;
        let plan = plan_search(req, search::source_search_policy(&self.config, true))?;
        let req = plan.request();
        let needs = search::search_needs_semantic_evidence(
            req,
            req.backend.unwrap(),
            req.semantic_weight,
            plan.policy().semantic,
        );
        let peer = ctx_history_read_application::retained_peer_read_for_search(req, !json_output);
        let pin = PinnedSourceBackedGeneration::open_active_read_only(
            root,
            peer != RetainedPeerRead::Omit,
        )?;
        let port = || FruitPort {
            root: root.to_owned(),
            admitted: None,
            hook: Some(self.hook.clone()),
        };
        let mut selected = None;
        if self.retained_rejection.is_none()
            && search::retained_search_allowed(&self.config, self.mode, needs)
            && SemanticQueryPin::preflight_readiness(
                pin.verified_index(),
                root,
                semantic_model_contract(),
            )
            .is_err()
        {
            if let Some(lease) =
                ctx_history_index::load_generation_retention_lease(index_root(root))?
            {
                assert_eq!(lease.owner_id(), pin.generation_id());
                let served = PinnedSourceBackedGeneration::open_retained_read_only(root, &lease)?;
                let vectors = SemanticQueryPin::preflight_retained(
                    served.verified_index(),
                    root,
                    semantic_model_contract(),
                )?;
                selected = Some((
                    served,
                    FruitPort {
                        admitted: Some(Mutex::new(Some(vectors))),
                        ..port()
                    },
                ));
            }
        }
        let refresh = search::RefreshOutcome {
            pin,
            status: "existing_generation",
            source_count: 1,
        };
        let (value, result) = search::search_cli_generation(
            plan,
            root,
            self.mode,
            refresh,
            !json_output,
            &port(),
            selected,
            self.active.clone(),
            observation,
        )
        .map_err(search::SourceSearchFailure::into_anyhow)?;
        let stdout = SharedWriter::default();
        let stderr = SharedWriter::default();
        let context = |kind| {
            RenderContext::for_test(
                TestContext::tty(kind, width).color(crate::ui::ColorMode::Never),
            )
        };
        let mut ui = Ui::with_writers(
            stdout.clone(),
            context(StreamKind::Stdout),
            stderr.clone(),
            context(StreamKind::Stderr),
        );
        search::render_cli_search(
            value,
            result,
            self.retained_rejection,
            json_output,
            false,
            false,
            &mut CliUsage::excluded(),
            &mut ui,
            observation,
        )
        .map_err(search::SourceSearchFailure::into_anyhow)?;
        Ok((
            String::from_utf8(stdout.bytes())?,
            String::from_utf8(stderr.bytes())?,
        ))
    }

    fn json(&self, req: SourceSearchRequest) -> Value {
        let (output, stderr) = self.run(req, true, 80).unwrap();
        assert!(stderr.is_empty());
        serde_json::from_str(&output).unwrap()
    }
}

fn fruit_search(root: &Path, req: SourceSearchRequest, mode: RefreshArg) -> Value {
    FruitSearch::new(root, mode).json(req)
}

#[test]
fn retained_cli_finds_old_passage() {
    let (temp, records_a) = seed_fruit();
    let root = temp.path();
    let a = active_generation_id(root);
    add_fruit(root, 92, "apple harvest", &records_a[0]);
    let b = active_generation_id(root);
    let (entered, paused) = mpsc::channel();
    let (resume, release) = mpsc::channel();
    let path = root.to_owned();
    let writer = thread::spawn(move || {
        let index = VerifiedIndex::open_pinned(index_root(&path)).unwrap();
        drain_fruit(
            &index,
            &mut fruit_store(&path),
            &mut PausedWriter(entered, release),
        )
        .unwrap();
    });
    paused.recv_timeout(DEADLINE).unwrap();
    for mode in [RefreshArg::Off, RefreshArg::Background] {
        for (backend, expected_backend) in [
            (Some(SearchBackendArg::Hybrid), "hybrid"),
            (None, "hybrid"),
            (Some(SearchBackendArg::Semantic), "semantic"),
        ] {
            let mut req = semantic_request("apple");
            req.backend = backend;
            let value = fruit_search(root, req, mode);
            assert_eq!(value["retrieval"]["generation_id"], a);
            assert_eq!(value["retrieval"]["active_generation_id"], b);
            assert_eq!(value["retrieval"]["semantic_snapshot"], "retained");
            assert_eq!(value["warnings"][0]["code"], "semantic_snapshot_retained");
            assert_eq!(value["retrieval"]["effective_mode"], expected_backend);
            assert!(value["retrieval"].get("semantic_fallback_code").is_none());
            assert_eq!(value["results"].as_array().unwrap().len(), 1);
            assert!(value["results"][0]["snippet"]
                .as_str()
                .unwrap()
                .contains("orchard"));
            assert_cited_text(&value, &records_a);
        }
    }
    resume.send(()).unwrap();
    writer.join().unwrap();
}

#[test]
fn retained_cli_freshness_matrix() {
    let (temp, records) = seed_fruit();
    let root = temp.path();
    let a = active_generation_id(root);
    let new = add_fruit(root, 92, "apple harvest", &records[0]);
    let b = active_generation_id(root);
    for backend in [SearchBackendArg::Lexical, SearchBackendArg::Hybrid] {
        let mut req = semantic_request("apple");
        req.backend = Some(backend);
        req.semantic_weight = 0.0;
        let value = fruit_search(root, req, RefreshArg::Off);
        assert_active(&value, &b);
        assert_eq!(
            value["results"][0]["ctx_session_id"],
            new.session_id.to_string()
        );
    }
    let mut req = semantic_request("apple");
    req.backend = Some(SearchBackendArg::Hybrid);
    req.session = Some(records[0].session_id.to_string());
    let value = fruit_search(root, req, RefreshArg::Off);
    assert_eq!(value["retrieval"]["generation_id"], a);
    assert_cited_text(&value, &records);
    let old = records[0].session_id.to_string();
    let prefix = old[..8].to_owned();
    let mut cli = FruitSearch::new(root, RefreshArg::Off);
    for excluded in [false, true] {
        let mut req = semantic_request("apple");
        if excluded {
            req.exclude_sessions = vec![prefix.clone()];
        } else {
            req.session = Some(prefix.clone());
        }
        assert!(cli
            .run(req, true, 80)
            .unwrap_err()
            .to_string()
            .contains("ambiguous"));
        let mut req = hybrid_apple();
        if excluded {
            req.exclude_sessions = vec![new.session_id.to_string()];
        } else {
            req.session = Some(new.session_id.to_string());
        }
        let value = cli.json(req);
        assert_active(&value, &b);
        assert_eq!(
            value["results"].as_array().unwrap().len(),
            usize::from(!excluded)
        );
    }
    let mut req = semantic_request("apple");
    req.exclude_sessions = vec![old.clone(), old.replace('-', "")];
    let value = cli.json(req);
    assert_eq!(value["filters"]["exclude_session"], json!([old]));
    assert_eq!(value["results"], json!([]));

    for filter in ["workspace", "provider", "since", "current"] {
        let mut req = semantic_request("apple");
        match filter {
            "workspace" => req.workspace = Some("/unrelated".into()),
            "provider" => req.provider = Some(CaptureProvider::Gemini),
            "since" => req.since = Some("2026-12-29".into()),
            _ => {
                req.include_current_session = false;
                cli.active = Some(ActiveSessionExclusion {
                    provider: "codex".into(),
                    provider_session_id: "fixture-session-91".into(),
                });
            }
        }
        let value = cli.json(req);
        assert_eq!(value["retrieval"]["generation_id"], a);
        assert_eq!(value["results"], json!([]), "{filter}");
    }

    for scope in ["wait", "scheduled", "manual", "disabled", "unsupported"] {
        let mut cli = FruitSearch::new(root, RefreshArg::Off);
        let mut req = hybrid_apple();
        match scope {
            "wait" => cli.mode = RefreshArg::Wait,
            "scheduled" => cli.config.scheduled_indexing = true,
            "manual" => cli.config.daemon.enabled = false,
            "disabled" => cli.config = history_config(true, false),
            _ => req.content_scope = SearchContentScope::Calls,
        }
        assert_active(&cli.json(req), &b);
    }
    let empty = tempdir().unwrap();
    let empty_id = publish_empty_generation(empty.path());
    let index = VerifiedIndex::open_pinned(index_root(empty.path())).unwrap();
    drain_fruit(
        &index,
        &mut fruit_store(empty.path()),
        &mut SelectedWindowEmbedder(fruit),
    )
    .unwrap();
    let value = fruit_search(empty.path(), semantic_request("apple"), RefreshArg::Off);
    assert_active(&value, &empty_id);
    assert_eq!(value["results"], json!([]));
}

fn hybrid_apple() -> SourceSearchRequest {
    let mut req = semantic_request("apple");
    req.backend = Some(SearchBackendArg::Hybrid);
    req
}

fn assert_active(value: &Value, id: &str) {
    assert_eq!(value["retrieval"]["generation_id"], id);
    assert!(value["retrieval"].get("semantic_snapshot").is_none());
    assert!(value["retrieval"].get("active_generation_id").is_none());
    assert!(value.get("warnings").is_none());
}

#[test]
fn retained_cli_warns_with_latest_event_in_served_snapshot_even_on_miss() {
    let (temp, records) = seed_fruit();
    let root = temp.path();
    // The matching orchard is undated. The last dated event in B is unrelated.
    add_fruit(root, 92, "railway timetable", &records[0]);
    {
        let index = VerifiedIndex::open_pinned(index_root(root)).unwrap();
        let mut store = fruit_store(root);
        drain_fruit(&index, &mut store, &mut SelectedWindowEmbedder(fruit)).unwrap();
        promote_fruit(root, &index, &mut store);
    }
    let served = active_generation_id(root);
    add_fruit(root, 93, "apple harvest", &records[0]);
    let cli = FruitSearch::new(root, RefreshArg::Off);
    for miss in [false, true] {
        let mut req = semantic_request("apple");
        if miss {
            req.workspace = Some("/unrelated".into());
        }
        let value = cli.json(req.clone());
        assert_eq!(value["retrieval"]["generation_id"], served);
        assert_eq!(value["results"].as_array().unwrap().is_empty(), miss);
        assert_eq!(
            value["warnings"],
            json!([{
                "code": "semantic_snapshot_retained",
                "message": "Searching the last complete semantic snapshot. The latest event timestamp in this snapshot is 2026-08-02T12:01:32.123Z. Newer messages may be missing. Use --backend lexical for the latest indexed messages.",
                "latest_event_at": "2026-08-02T12:01:32.123Z",
                "suggested_backend": "lexical"
            }])
        );
        for width in [32, 120] {
            let (_, stderr) = cli.run(req.clone(), false, width).unwrap();
            let plain = stderr.split_whitespace().collect::<Vec<_>>().join(" ");
            let message = "Searching the last complete semantic snapshot. The latest event timestamp in this snapshot is 2026-08-02 12:01:32 UTC. Newer messages may be missing. Use --backend lexical for the latest indexed messages.";
            assert_eq!(plain.matches(message).count(), 1, "{plain}");
        }
    }
}

#[test]
fn retained_cli_warns_once() {
    let (temp, records) = seed_fruit();
    let root = temp.path();
    add_fruit(root, 92, "apple harvest", &records[0]);
    let cli = FruitSearch::new(root, RefreshArg::Off);
    for query in ["apple", "snow"] {
        let req = semantic_request(query);
        let value = cli.json(req.clone());
        let message = "Searching the last complete semantic snapshot. Newer messages may be missing. Use --backend lexical for the latest indexed messages.";
        assert_eq!(
            value["warnings"],
            json!([{
                "code": "semantic_snapshot_retained",
                "message": message,
                "suggested_backend": "lexical"
            }])
        );
        assert_eq!(
            value["results"].as_array().unwrap().len(),
            usize::from(query == "apple")
        );
        for width in [32, 120] {
            let (stdout, stderr) = cli.run(req.clone(), false, width).unwrap();
            let plain = stderr.split_whitespace().collect::<Vec<_>>().join(" ");
            assert_eq!(plain.matches(message).count(), 1, "{plain}");
            assert!(!stderr.contains('/'));
            if query == "apple" && width == 120 {
                assert!(stdout.contains(&records[0].session_id.to_string()));
                assert!(stdout.contains(&records[0].event_id.to_string()));
            }
        }
        if query == "apple" {
            let commands = value["results"][0]["suggested_next_commands"]
                .as_array()
                .unwrap();
            assert_eq!(commands.len(), 3);
            for command in commands {
                let command = command.as_str().unwrap();
                let id = if command.contains("show event") {
                    records[0].event_id
                } else {
                    records[0].session_id
                };
                assert!(command.contains(&id.to_string()), "{command}");
            }
        }
    }
}

#[test]
fn retained_cli_failed_embedding_replays_active_hybrid_once() {
    let (temp, records) = seed_fruit();
    let root = temp.path();
    let new = add_fruit(root, 92, "apple harvest", &records[0]);
    let mut cli = FruitSearch::new(root, RefreshArg::Off);
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = Arc::clone(&calls);
    cli.hook = Arc::new(move || {
        count.fetch_add(1, Ordering::SeqCst);
        Err(HistorySemanticError::not_ready(
            SemanticReason::ExecutorUnavailable,
            "paused",
            true,
        ))
    });
    let mut observed = crate::SearchExecutionObservation::default();
    let (stdout, stderr) = cli
        .run_observed(hybrid_apple(), true, 80, &mut observed)
        .unwrap();
    assert!(stderr.is_empty());
    let value: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(observed.work.retrieval_rounds, Some(2));
    assert_eq!(observed.work.query_executions, Some(2));
    assert_eq!(observed.backend_effective, Some(SearchBackendArg::Lexical));
    assert_eq!(observed.result_count, Some(1));
    let query_seconds = observed.query_duration.unwrap().as_secs_f64();
    for metrics in [
        &value["phase_attribution"],
        &value["retrieval"]["phase_attribution"],
    ] {
        assert!((metrics["query_seconds"].as_f64().unwrap() - query_seconds).abs() < 1e-9);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_active(&value, &active_generation_id(root));
    assert_eq!(value["retrieval"]["requested_mode"], "hybrid");
    assert_eq!(value["retrieval"]["effective_mode"], "lexical");
    assert_eq!(
        value["retrieval"]["semantic_fallback_code"],
        "semantic_executor_unavailable"
    );
    assert_eq!(value["retrieval"]["semantic_fallback_retryable"], true);
    assert_eq!(
        value["results"][0]["ctx_event_id"],
        new.event_id.to_string()
    );
    let error = cli.run(semantic_request("apple"), true, 80).unwrap_err();
    assert_eq!(
        error.downcast_ref::<SemanticNotReady>().unwrap().code(),
        "semantic_executor_unavailable"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let mut req = hybrid_apple();
    req.since = Some("invalid".into());
    assert!(cli.run(req, true, 80).is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

fn drain_fruit(
    index: &VerifiedIndex,
    store: &mut SemanticVectorStore,
    embedder: &mut dyn SemanticBatchEmbedder,
) -> anyhow::Result<()> {
    let mut builder = SourceBackedSemanticDocumentBuilder::new(index);
    let started = Instant::now();
    while store
        .reconcile_source_backed_index(index, &mut builder, embedder)?
        .work_remaining()
    {
        assert!(started.elapsed() < DEADLINE);
    }
    Ok(())
}

struct PausedWriter(mpsc::Sender<()>, mpsc::Receiver<()>);

impl SemanticBatchEmbedder for PausedWriter {
    fn document_fits(&mut self, _: &str) -> anyhow::Result<bool> {
        Ok(true)
    }

    fn embed_chunks(&mut self, chunks: &[SemanticChunkDocument]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.0.send(())?;
        self.1.recv_timeout(DEADLINE)?;
        SelectedWindowEmbedder(fruit).embed_chunks(chunks)
    }
}

fn publish_tail(root: &Path, next: &mut u8, count: usize) -> VerifiedIndex {
    let mut writer = GenerationWriter::open(index_root(root), WriterOptions::default())
        .unwrap()
        .into_writer()
        .unwrap();
    for _ in 0..count {
        let mut event = fixture_event(CaptureProvider::Codex, "codex_session_jsonl", *next, 1);
        event.role = Some("user".to_owned());
        let record = fixture_core_event(&event, format!("apple harvest {next}"));
        writer.begin_source(event.source.clone()).unwrap();
        writer.add_core_record(record.core_record).unwrap();
        let observation = SourceObservation::new(event.source, "fixture-v1", vec![*next]).unwrap();
        writer
            .certify_source(
                CertifiedSource::certify(
                    observation.clone(),
                    observation,
                    "fixture-parser-v1",
                    [*next; 32],
                    ScannedSourceCounts {
                        complete_records: 1,
                        retained_records: 1,
                        indexed_documents: 1,
                        certified_bytes: 80,
                        ..ScannedSourceCounts::default()
                    },
                )
                .unwrap(),
            )
            .unwrap();
        *next += 1;
    }
    writer.commit(|_| true).unwrap();
    VerifiedIndex::open_pinned(index_root(root)).unwrap()
}

fn pending_boundary(index: &VerifiedIndex, store: &mut SemanticVectorStore) -> u64 {
    let mut builder = SourceBackedSemanticDocumentBuilder::new(index);
    let outcome = store
        .reconcile_source_backed_index_one_durable_boundary_with_checkpoint_and_progress(
            index,
            &mut builder,
            &mut SelectedWindowEmbedder(fruit),
            &mut || Ok(()),
            &mut |_| Ok(()),
        )
        .unwrap();
    assert!(outcome.work_remaining());
    assert!(outcome.semantic_progress_sequence().is_some());
    outcome.sources_total().unwrap() - outcome.sources_completed().unwrap()
}

fn manifests(root: &Path) -> std::collections::BTreeSet<PathBuf> {
    fs::read_dir(source_backed_semantic_vector_path(root).join("flat_manifests"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect()
}

fn assert_retained_rejection(
    rejection: RetainedSearchRejection,
    diagnostic: Value,
    details: &[&str],
) {
    let (temp, records) = seed_fruit();
    let root = temp.path();
    let mut cli = FruitSearch::new(root, RefreshArg::Off);
    cli.retained_rejection = Some(rejection);
    let ready = cli.json(hybrid_apple());
    assert_eq!(ready["retrieval"]["effective_mode"], "hybrid");
    assert!(ready
        .pointer("/retrieval/semantic_diagnostics/retained_snapshot")
        .is_none());

    add_fruit(root, 92, "apple harvest", &records[0]);
    let fallback = cli.json(hybrid_apple());
    assert_eq!(fallback["retrieval"]["effective_mode"], "lexical");
    assert_eq!(
        fallback["retrieval"]["semantic_fallback_code"],
        "semantic_generation_not_acknowledged"
    );
    assert_eq!(fallback["retrieval"]["semantic_fallback_retryable"], true);
    assert_eq!(
        fallback["retrieval"]["semantic_diagnostics"]["retained_snapshot"],
        diagnostic
    );
    let warning = cli.run(hybrid_apple(), false, 100).unwrap().1;
    for text in details {
        assert!(warning.contains(text), "{warning}");
    }
}

#[test]
fn retained_cli_reports_stale_heartbeat_only_when_active_also_unavailable() {
    assert_retained_rejection(
        RetainedSearchRejection::StaleHeartbeat {
            heartbeat_age_ms: 40_659,
        },
        json!({"reason":"stale_daemon_heartbeat", "heartbeat_age_ms":40659}),
        &["40659"],
    );
}

#[test]
fn retained_cli_reports_lag_only_on_active_fallback() {
    assert_retained_rejection(
        RetainedSearchRejection::LagExceeded {
            lag_ms: 3_600_001,
            max_lag_ms: 3_600_000,
        },
        json!({"reason":"snapshot_lag_exceeded", "lag_ms":3600001, "max_lag_ms":3600000}),
        &["3600001", "3600000"],
    );
}

#[test]
fn retained_cli_promotes_without_blocking_readers() {
    let (temp, records) = seed_fruit();
    let root = temp.path();
    let a = active_generation_id(root);
    let lease = ctx_history_index::load_generation_retention_lease(index_root(root))
        .unwrap()
        .unwrap();
    let generations = index_root(root).join("index-generations");
    let old = generations.join(lease.target().directory());
    add_fruit(root, 92, "apple harvest", &records[0]);
    let b = active_generation_id(root);
    let (admitted, paused) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    let resume = Mutex::new(resume);
    let path = root.to_owned();
    let (finished, result) = mpsc::channel();
    let reader = thread::spawn(move || {
        let mut cli = FruitSearch::new(&path, RefreshArg::Off);
        cli.hook = Arc::new(move || {
            admitted.send(()).unwrap();
            resume.lock().unwrap().recv_timeout(DEADLINE).unwrap();
            Ok(())
        });
        finished.send(cli.json(hybrid_apple())).unwrap();
    });
    paused.recv_timeout(DEADLINE).unwrap();
    let mut store = fruit_store(root);
    let mut before = manifests(root);
    assert!(!before.is_empty());
    let mut next = 93;
    for _ in 0..3 {
        let index = publish_tail(root, &mut next, 1);
        pending_boundary(&index, &mut store);
        pending_boundary(&index, &mut store);
        let after = manifests(root);
        assert!(
            after.difference(&before).next().is_some(),
            "no new Flat manifest"
        );
        before = after;
    }
    drop(store);
    let second = fruit_search(root, hybrid_apple(), RefreshArg::Off);
    assert_eq!(second["retrieval"]["generation_id"], a);
    assert_eq!(
        second["retrieval"]["active_generation_id"],
        active_generation_id(root)
    );
    assert_cited_text(&second, &records);
    let index = VerifiedIndex::open_pinned(index_root(root)).unwrap();
    let mut store = fruit_store(root);
    drain_fruit(&index, &mut store, &mut SelectedWindowEmbedder(fruit)).unwrap();
    promote_fruit(root, &index, &mut store);
    assert!(
        old.is_dir(),
        "held Core generation reclaimed during promotion"
    );
    let cli = FruitSearch::new(root, RefreshArg::Off);
    let third = cli.json(hybrid_apple());
    assert_active(&third, index.generation_id());
    assert!(third["results"].as_array().unwrap().len() > 1);
    assert!(cli.run(hybrid_apple(), false, 80).unwrap().1.is_empty());
    release.send(()).unwrap();
    let first = result.recv_timeout(DEADLINE).unwrap();
    reader.join().unwrap();
    assert_eq!(first["retrieval"]["generation_id"], a);
    assert_eq!(first["retrieval"]["active_generation_id"], b);
    assert_cited_text(&first, &records);
    drop(GenerationWriter::open(index_root(root), WriterOptions::default()).unwrap());
    assert!(
        !old.exists(),
        "retired Core must be reclaimable after final reader"
    );
    assert!(fs::read_dir(generations).unwrap().count() <= 3);
    assert!(store
        .snapshot_slots_settled(Some(index.generation_id()))
        .unwrap());
    assert_eq!(
        ctx_history_index::load_generation_retention_lease(index_root(root))
            .unwrap()
            .unwrap()
            .generation_id(),
        index.generation_id()
    );
}

#[test]
fn retained_cli_continuous_ingestion() {
    for seeded in [true, false] {
        let started = Instant::now();
        let temp = if seeded {
            seed_fruit().0
        } else {
            tempdir().unwrap()
        };
        let root = temp.path();
        let a = if seeded {
            let a = active_generation_id(root);
            eprintln!("CLI seed to first pair {:?}", started.elapsed());
            a
        } else {
            String::new()
        };
        let mut served_ids = Vec::new();
        let mut fallback_count = 0;
        let mut retained_count = 0;
        let mut next = 110;
        let mut store = fruit_store(root);
        for update in 0..6 {
            let index = publish_tail(root, &mut next, if update == 0 { 14 } else { 1 });
            assert_eq!(pending_boundary(&index, &mut store), 14);
            assert_eq!(pending_boundary(&index, &mut store), 13);
            let value = fruit_search(root, hybrid_apple(), RefreshArg::Off);
            let retrieval = &value["retrieval"];
            served_ids.push(retrieval["generation_id"].as_str().unwrap().to_owned());
            fallback_count += usize::from(retrieval.get("semantic_fallback_code").is_some());
            retained_count += usize::from(retrieval["semantic_snapshot"] == "retained");
            if seeded {
                assert_eq!(value["results"].as_array().unwrap().len(), 1);
                assert!(value["results"][0]["snippet"]
                    .as_str()
                    .unwrap()
                    .contains("orchard"));
            } else {
                assert_active(&value, index.generation_id());
                assert_eq!(
                    retrieval["semantic_fallback_code"],
                    "semantic_generation_not_acknowledged"
                );
                assert_eq!(retrieval["semantic_fallback_retryable"], true);
            }
        }
        if seeded {
            assert_eq!(served_ids, vec![a.clone(); 6]);
            assert_eq!(fallback_count, 0);
            assert_eq!(retained_count, 6);
        } else {
            assert_eq!(retained_count, 0);
            assert_eq!(fallback_count, 6);
        }
        let index = VerifiedIndex::open_pinned(index_root(root)).unwrap();
        drain_fruit(&index, &mut store, &mut SelectedWindowEmbedder(fruit)).unwrap();
        promote_fruit(root, &index, &mut store);
        if !seeded {
            eprintln!(
                "CLI cold start through six turns and drain to first pair {:?}",
                started.elapsed()
            );
        }
        let mut req = hybrid_apple();
        req.limit = 1;
        let value = fruit_search(root, req, RefreshArg::Off);
        assert_active(&value, index.generation_id());
        assert_eq!(value["retrieval"]["effective_mode"], "hybrid");
        assert_eq!(value["result_window"]["more_available"], true);
        let latest = index.generation_id();
        drop(publish_tail(root, &mut next, 1));
        let mut req = hybrid_apple();
        req.limit = 2;
        let page = fruit_search(root, req, RefreshArg::Off);
        assert_eq!(page["retrieval"]["generation_id"], latest);
        assert_eq!(page["results"].as_array().unwrap().len(), 2);
        assert_eq!(page["result_window"]["more_available"], true);
    }
}

fn delegated_fruit(root: &Path, lineage: u8, parent: StableEntityId) {
    let mut child = fixture_event(CaptureProvider::Codex, "codex_session_jsonl", lineage, 1);
    child.role = Some("user".to_owned());
    child.parent_session_id = Some(parent);
    child.root_session_id = Some(parent);
    child.agent_scope = Some(CoreAgentScope::Subagent);
    child.session_relationship = Some(ProviderNativeSessionRelationship::Delegated);
    let record = fixture_core_event(&child, "apple orchard");
    append_fixture_session(root, &[record], lineage);
}

#[test]
fn retained_cli_active_tree_excludes_parent_and_sibling_when_child_only_in_b() {
    let (temp, records) = seed_fruit();
    let root = temp.path();
    let parent = records[0].session_id;
    delegated_fruit(root, 92, parent);
    let index = VerifiedIndex::open_pinned(index_root(root)).unwrap();
    let mut store = fruit_store(root);
    drain_fruit(&index, &mut store, &mut SelectedWindowEmbedder(fruit)).unwrap();
    promote_fruit(root, &index, &mut store);
    let a = index.generation_id().to_owned();
    drop((index, store));

    delegated_fruit(root, 93, parent);
    let mut cli = FruitSearch::new(root, RefreshArg::Off);
    cli.active = Some(ActiveSessionExclusion {
        provider: "codex".into(),
        provider_session_id: "fixture-session-93".into(),
    });
    let mut req = hybrid_apple();
    req.include_current_session = false;
    req.events = true;
    let mut lexical = req.clone();
    lexical.backend = Some(SearchBackendArg::Lexical);
    assert_eq!(cli.json(lexical)["results"], json!([]));
    let value = cli.json(req.clone());
    assert_eq!(value["retrieval"]["generation_id"], a);
    assert_eq!(value["results"], json!([]));
    assert!(value["filters"].get("exclude_session").is_none());
    req.include_current_session = true;
    assert_eq!(
        cli.json(req.clone())["results"].as_array().unwrap().len(),
        2
    );
    req.include_current_session = false;
    req.session = Some(parent.to_string());
    let selected = cli.json(req);
    assert_eq!(selected["retrieval"]["generation_id"], a);
    assert_cited_text(&selected, &records);
}

#[test]
fn retained_cli_active_tree_uses_active_native_id_authority() {
    for duplicate in [true, false] {
        let (temp, records) = seed_fruit();
        let root = temp.path();
        let a = active_generation_id(root);
        let mut event = fixture_event(CaptureProvider::Codex, "codex_session_jsonl", 92, 1);
        if duplicate {
            event
                .provider_session_id
                .clone_from(&records[0].provider_session_id);
        }
        let mut cli = FruitSearch::new(root, RefreshArg::Off);
        cli.active = Some(ActiveSessionExclusion {
            provider: "codex".into(),
            provider_session_id: event.provider_session_id.clone().unwrap(),
        });
        append_fixture_session(root, &[fixture_core_event(&event, "apple harvest")], 92);
        let mut req = semantic_request("apple");
        req.include_current_session = false;
        let value = cli.json(req);
        assert_eq!(value["retrieval"]["generation_id"], a);
        assert_eq!(value["results"].as_array().unwrap().len(), 1);
        assert_cited_text(&value, &records);
    }
}
