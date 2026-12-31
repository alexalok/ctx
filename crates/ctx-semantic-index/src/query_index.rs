use std::{
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{anyhow, Result};
use ctx_history_index::{
    CompiledSearchFilter, EventSearchCandidate, SemanticFilterProjection, VerifiedIndex,
};
use ctx_semantic_model::SemanticModelContract;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;
use uuid::Uuid;

use crate::json::compact_json;

use super::{
    vector_store::{
        flat_segments::PinnedFlatGeneration, source_backed_semantic_vector_path,
        SemanticVectorSearchStats, SemanticVectorStore, SourceBackedGenerationPin,
        SourceBackedGenerationReadiness,
    },
    vector_store_search::{scan_exact_generation_projected, SEMANTIC_EXACT_TOP_K_MAX},
};

const MAX_SEMANTIC_QUERY_VECTORS: usize = 32;

#[derive(Debug, Error)]
#[error("source-backed semantic search is not ready ({code}): {detail}")]
pub struct SemanticNotReady {
    code: &'static str,
    detail: String,
    retryable: bool,
}

impl SemanticNotReady {
    pub fn new(code: &'static str, detail: impl Into<String>) -> Self {
        Self::new_with_retryable(code, detail, default_semantic_retryable(code))
    }

    pub fn new_with_retryable(
        code: &'static str,
        detail: impl Into<String>,
        retryable: bool,
    ) -> Self {
        Self {
            code,
            detail: detail.into(),
            retryable,
        }
    }

    pub fn code(&self) -> &'static str {
        self.code
    }

    pub fn detail(&self) -> &str {
        &self.detail
    }

    pub fn retryable(&self) -> bool {
        self.retryable
    }

    pub fn structured(&self) -> Value {
        json!({
            "error": self.to_string(),
            "error_code": self.code,
            "detail": self.detail,
            "retryable": self.retryable(),
        })
    }
}

fn default_semantic_retryable(code: &str) -> bool {
    matches!(
        code,
        "semantic_store_unavailable"
            | "semantic_store_missing"
            | "semantic_generation_unreadable"
            | "semantic_generation_not_acknowledged"
            | "semantic_query_service_unavailable"
            | "semantic_projection_event_mismatch"
            | "semantic_generation_receipt_mismatch"
            | "semantic_executor_unavailable"
    )
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticScanHit {
    pub event_id: Uuid,
    pub event_identity_digest: [u8; 32],
    pub similarity_bits: u32,
    pub query_ordinal: usize,
    pub source_text_hash: String,
    pub start_char: usize,
    pub end_char: usize,
}

struct LazyPinTarget {
    data_root: PathBuf,
    retained: Option<(String, crate::RetainedLockBudget)>,
    contract: SemanticModelContract,
}

pub struct SemanticQueryPin {
    core_generation_id: String,
    pinned: Option<PinnedFlatGeneration>,
    lazy_target: Option<LazyPinTarget>,
    filter_projection: Option<(CompiledSearchFilter, SemanticFilterProjection)>,
}

impl SemanticQueryPin {
    /// Checks exact generation readiness without mapping or validating flat
    /// vector segments. Returns `Ok(true)` when nonempty semantic retrieval is
    /// ready and `Ok(false)` when the acknowledged generation is empty.
    pub fn preflight_readiness(
        index: &VerifiedIndex,
        data_root: &Path,
        contract: &SemanticModelContract,
    ) -> Result<bool> {
        let vector_store = Self::open_query_store(data_root, contract)?;
        let semantic_documents = index.semantic_eligible_event_count().map_err(|error| {
            semantic_not_ready(
                "semantic_generation_unreadable",
                format!("semantic-eligible event count failed: {error}"),
            )
        })?;
        let readiness = vector_store
            .source_backed_generation_readiness_exact(index.generation_id(), semantic_documents)
            .map_err(|error| {
                semantic_not_ready(
                    "semantic_generation_unreadable",
                    format!("semantic source acknowledgement could not be verified: {error:#}"),
                )
            })?;
        match readiness {
            SourceBackedGenerationReadiness::NotReady => Err(semantic_not_ready(
                "semantic_generation_not_acknowledged",
                format!(
                    "flat-F32 projection is missing, stale, partial, or not pinned to Core generation {}",
                    index.generation_id()
                ),
            )),
            SourceBackedGenerationReadiness::ReadyEmpty => Ok(false),
            SourceBackedGenerationReadiness::Ready { .. } => Ok(true),
        }
    }

    /// Verifies exact generation readiness without immediately pinning flat
    /// vector segments in the caller's process. Daemon-backed queries can scan
    /// remotely via the daemon cache, while local fallback pins on demand.
    pub fn preflight_lazy(
        index: &VerifiedIndex,
        data_root: &Path,
        contract: &SemanticModelContract,
    ) -> Result<Self> {
        let nonempty = Self::preflight_readiness(index, data_root, contract)?;
        Ok(Self {
            core_generation_id: index.generation_id().to_owned(),
            pinned: None,
            lazy_target: nonempty.then(|| LazyPinTarget {
                retained: None,
                data_root: data_root.to_path_buf(),
                contract: contract.clone(),
            }),
            filter_projection: None,
        })
    }

    pub fn preflight(
        index: &VerifiedIndex,
        data_root: &Path,
        contract: &SemanticModelContract,
    ) -> Result<Self> {
        Self::preflight_store(
            index,
            data_root,
            contract,
            SemanticVectorStore::source_backed_generation_pin_exact,
        )
    }

    /// Eagerly pin a named retained receipt, including committed WAL changes.
    /// The caller owns the matching Core lease and must recheck publication
    /// authority before admitting the query.
    pub fn preflight_retained(
        index: &VerifiedIndex,
        data_root: &Path,
        contract: &SemanticModelContract,
    ) -> Result<Self> {
        Self::preflight_retained_with_budget(
            index,
            data_root,
            contract,
            &mut crate::RetainedLockBudget::default(),
        )
    }

    /// Share the lock wait allowance with a possible publication retry.
    pub fn preflight_retained_with_budget(
        index: &VerifiedIndex,
        data_root: &Path,
        contract: &SemanticModelContract,
        budget: &mut crate::RetainedLockBudget,
    ) -> Result<Self> {
        Self::preflight_store(index, data_root, contract, |store, core, eligible| {
            store.pin_retained_snapshot_with_budget(core, eligible, budget, None)
        })
    }

    /// Same proof and locking as a local retained pin. Reuse only unchanged
    /// validated Flat mappings held by the query service.
    pub fn preflight_retained_cached(
        index: &VerifiedIndex,
        data_root: &Path,
        contract: &SemanticModelContract,
        budget: &mut crate::RetainedLockBudget,
        cache: &mut crate::RetainedSnapshotCache,
    ) -> Result<Self> {
        Self::preflight_store(index, data_root, contract, |store, core, eligible| {
            store.pin_retained_snapshot_with_budget(core, eligible, budget, Some(cache))
        })
    }

    pub fn flat_generation_hash(&self) -> Option<&str> {
        self.pinned
            .as_ref()
            .map(PinnedFlatGeneration::generation_hash)
    }

    /// Pair an authenticated daemon admission with its local Core reader.
    /// Local fallback must recover that same Flat publication, never the
    /// active generation, even if the daemon disappeared during embedding.
    pub fn from_retained_admission(
        index: &VerifiedIndex,
        data_root: &Path,
        contract: &SemanticModelContract,
        retained_hash: String,
        spent: &crate::RetainedLockBudget,
    ) -> Self {
        let mut remaining = crate::RetainedLockBudget::default();
        remaining.account_spent_nanos(spent.spent_nanos());
        Self {
            core_generation_id: index.generation_id().to_owned(),
            pinned: None,
            lazy_target: Some(LazyPinTarget {
                data_root: data_root.to_path_buf(),
                contract: contract.clone(),
                retained: Some((retained_hash, remaining)),
            }),
            filter_projection: None,
        }
    }

    fn open_query_store(
        data_root: &Path,
        contract: &SemanticModelContract,
    ) -> Result<SemanticVectorStore> {
        let vector_root = source_backed_semantic_vector_path(data_root);
        SemanticVectorStore::open_read_only(&vector_root, contract)
            .map_err(|error| {
                semantic_not_ready("semantic_store_unavailable", format!("{error:#}"))
            })?
            .ok_or_else(|| {
                semantic_not_ready(
                    "semantic_store_missing",
                    "the fresh flat-F32 semantic projection does not exist",
                )
            })
    }

    /// Exact daemon-free preflight over a coordinated immutable snapshot.
    /// Unlike ordinary daemon/Reconcile reads this never opens SQLite's WAL.
    pub fn preflight_passive(
        index: &VerifiedIndex,
        data_root: &Path,
        contract: &SemanticModelContract,
    ) -> Result<Self> {
        let semantic_documents = index.semantic_eligible_event_count().map_err(|error| {
            semantic_not_ready(
                "semantic_generation_unreadable",
                format!("semantic-eligible event count failed: {error}"),
            )
        })?;
        let vector_root = source_backed_semantic_vector_path(data_root);
        let readiness = SemanticVectorStore::source_backed_generation_pin_passive(
            &vector_root,
            contract,
            index.generation_id(),
            semantic_documents,
        )
        .map_err(|error| semantic_not_ready("semantic_store_unavailable", format!("{error:#}")))?
        .ok_or_else(|| {
            semantic_not_ready(
                "semantic_store_missing",
                "the fresh flat-F32 semantic projection does not exist",
            )
        })?;
        semantic_query_pin_from_readiness(index.generation_id(), readiness)
    }

    fn preflight_store(
        index: &VerifiedIndex,
        data_root: &Path,
        contract: &SemanticModelContract,
        pin: impl FnOnce(&SemanticVectorStore, &str, u64) -> Result<SourceBackedGenerationPin>,
    ) -> Result<Self> {
        let vector_store = Self::open_query_store(data_root, contract)?;
        let semantic_documents = index.semantic_eligible_event_count().map_err(|error| {
            semantic_not_ready(
                "semantic_generation_unreadable",
                format!("semantic-eligible event count failed: {error}"),
            )
        })?;
        let readiness =
            pin(&vector_store, index.generation_id(), semantic_documents).map_err(|error| {
                semantic_not_ready(
                    "semantic_generation_unreadable",
                    format!("semantic source acknowledgement could not be verified: {error:#}"),
                )
            })?;
        semantic_query_pin_from_readiness(index.generation_id(), readiness)
    }

    pub fn requires_embedding(&self, index: &VerifiedIndex) -> Result<bool> {
        validate_semantic_query_generation(index.generation_id(), self)?;
        Ok(self.pinned.is_some() || self.lazy_target.is_some())
    }

    pub fn ensure_pinned(&mut self, index: &VerifiedIndex) -> Result<()> {
        validate_semantic_query_generation(index.generation_id(), self)?;
        if self.pinned.is_some() {
            return Ok(());
        }
        let Some(target) = self.lazy_target.as_mut() else {
            return Ok(());
        };
        let loaded = if let Some((expected, budget)) = &mut target.retained {
            let pin = Self::preflight_retained_with_budget(
                index,
                &target.data_root,
                &target.contract,
                budget,
            )?;
            if pin.flat_generation_hash() != Some(expected.as_str()) {
                return Err(semantic_not_ready(
                    "semantic_generation_receipt_mismatch",
                    "retained semantic publication changed during daemon scan",
                ));
            }
            pin
        } else {
            Self::preflight(index, &target.data_root, &target.contract)?
        };
        self.pinned = loaded.pinned;
        self.lazy_target = None;
        Ok(())
    }

    pub fn scan_hits_with_projection(
        &self,
        index: &VerifiedIndex,
        projection: &SemanticFilterProjection,
        embeddings: &[Vec<f32>],
        candidate_limit: usize,
    ) -> Result<(Vec<SemanticScanHit>, Value)> {
        validate_semantic_query_vector_count(embeddings.len())?;
        validate_semantic_query_generation(index.generation_id(), self)?;
        let Some(pinned) = self.pinned.as_ref() else {
            return Ok((
                Vec::new(),
                semantic_diagnostics(
                    index,
                    None,
                    None,
                    candidate_limit,
                    candidate_limit,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
            ));
        };
        scan_positive_hits_with_embedding(index, pinned, projection, candidate_limit, embeddings)
    }

    pub fn hydrate_scan_hits(
        &self,
        index: &VerifiedIndex,
        positive_hits: Vec<SemanticScanHit>,
        query_count: usize,
        candidate_limit: usize,
    ) -> Result<Vec<EventSearchCandidate>> {
        validate_semantic_query_generation(index.generation_id(), self)?;
        hydrate_positive_hits(index, None, positive_hits, query_count, candidate_limit)
    }

    pub fn search(
        &mut self,
        index: &VerifiedIndex,
        filter: &CompiledSearchFilter,
        embeddings: &[Vec<f32>],
        candidate_limit: usize,
    ) -> Result<(Vec<EventSearchCandidate>, Value)> {
        validate_semantic_query_vector_count(embeddings.len())?;
        validate_semantic_query_generation(index.generation_id(), self)?;
        self.ensure_pinned(index)?;
        let Some(pinned) = self.pinned.as_ref() else {
            return Ok((
                Vec::new(),
                semantic_diagnostics(
                    index,
                    None,
                    None,
                    candidate_limit,
                    candidate_limit,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
            ));
        };
        if self
            .filter_projection
            .as_ref()
            .is_none_or(|(cached_filter, _)| cached_filter != filter)
        {
            self.filter_projection =
                Some((filter.clone(), index.semantic_filter_projection(filter)?));
        }
        let projection = &self
            .filter_projection
            .as_ref()
            .ok_or_else(|| anyhow!("semantic filter projection is unavailable"))?
            .1;
        semantic_candidates_with_embedding(index, pinned, projection, candidate_limit, embeddings)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn from_readiness_for_test(
        core_generation_id: &str,
        readiness: SourceBackedGenerationPin,
    ) -> Result<Self> {
        semantic_query_pin_from_readiness(core_generation_id, readiness)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn filter_projection_identity_for_test(&self) -> Option<usize> {
        self.filter_projection
            .as_ref()
            .map(|(_, projection)| projection as *const SemanticFilterProjection as usize)
    }
}

fn validate_semantic_query_vector_count(count: usize) -> Result<()> {
    if count > MAX_SEMANTIC_QUERY_VECTORS {
        return Err(anyhow!(
            "source-backed semantic query vector count must be at most {MAX_SEMANTIC_QUERY_VECTORS}"
        ));
    }
    Ok(())
}

fn scan_positive_hits_with_embedding(
    index: &VerifiedIndex,
    pinned: &PinnedFlatGeneration,
    projection: &SemanticFilterProjection,
    candidate_limit: usize,
    embeddings: &[Vec<f32>],
) -> Result<(Vec<SemanticScanHit>, Value)> {
    if candidate_limit == 0 || candidate_limit > SEMANTIC_EXACT_TOP_K_MAX {
        return Err(anyhow!(
            "source-backed semantic candidate limit must be between 1 and {SEMANTIC_EXACT_TOP_K_MAX}"
        ));
    }
    if projection.generation_id() != index.generation_id() {
        return Err(semantic_not_ready(
            "semantic_generation_receipt_mismatch",
            format!(
                "semantic filter projection belongs to Core generation {}, not {}",
                projection.generation_id(),
                index.generation_id()
            ),
        ));
    }
    let active_events = pinned.stats().active_events;
    let metadata_matches = projection.len();
    let requested_k = candidate_limit.min(metadata_matches.max(1));
    let search = scan_exact_generation_projected(
        pinned,
        embeddings,
        requested_k,
        projection,
        Instant::now(),
    )?;
    let stats = search.stats.clone();
    let raw_candidates = search.hits.len();
    let mut non_positive = 0_usize;
    let mut positive_hits = Vec::with_capacity(raw_candidates);
    for hit in search.hits {
        if !hit.similarity.is_finite() || hit.similarity <= 0.0 {
            non_positive = non_positive.saturating_add(1);
            continue;
        }
        positive_hits.push(SemanticScanHit {
            event_id: hit.event_id,
            event_identity_digest: hit.event_identity_digest,
            similarity_bits: hit.similarity.to_bits(),
            query_ordinal: hit.query_ordinal,
            source_text_hash: hit.source_text_hash,
            start_char: hit.start_char,
            end_char: hit.end_char,
        });
    }
    positive_hits.truncate(candidate_limit);
    let diagnostics = semantic_diagnostics(
        index,
        Some(pinned),
        Some(&stats),
        requested_k,
        requested_k,
        1,
        raw_candidates,
        positive_hits.len(),
        active_events.saturating_sub(stats.events_scored),
        non_positive,
        stats.events_scored,
    );
    Ok((positive_hits, diagnostics))
}

fn hydrate_positive_hits(
    index: &VerifiedIndex,
    projection: Option<&SemanticFilterProjection>,
    positive_hits: Vec<SemanticScanHit>,
    query_count: usize,
    candidate_limit: usize,
) -> Result<Vec<EventSearchCandidate>> {
    let mut seen_event_ids = std::collections::HashSet::with_capacity(positive_hits.len());
    let mut previous_score: Option<f32> = None;
    for hit in &positive_hits {
        let score = f32::from_bits(hit.similarity_bits);
        if !score.is_finite() || score <= 0.0 {
            return Err(anyhow!(
                "semantic scan hit for event {} has invalid score {score}",
                hit.event_id
            ));
        }
        if previous_score.is_some_and(|previous| score > previous) {
            return Err(anyhow!(
                "semantic scan hit for event {} is not ordered by descending similarity",
                hit.event_id
            ));
        }
        previous_score = Some(score);
        if hit.start_char > hit.end_char {
            return Err(anyhow!(
                "semantic scan hit for event {} has inverted span {}..{}",
                hit.event_id,
                hit.start_char,
                hit.end_char
            ));
        }
        if hit.query_ordinal >= query_count {
            return Err(anyhow!(
                "semantic scan hit for event {} has query_ordinal {} out of bounds for {query_count} queries",
                hit.event_id,
                hit.query_ordinal
            ));
        }
        if !seen_event_ids.insert(hit.event_id) {
            return Err(anyhow!(
                "semantic scan hits contain duplicate event {}",
                hit.event_id
            ));
        }
    }
    let event_ids = positive_hits
        .iter()
        .map(|hit| hit.event_id)
        .collect::<Vec<_>>();
    let records = index
        .ranked_event_refs_by_ids_if_bounded(&event_ids, SEMANTIC_EXACT_TOP_K_MAX)?
        .ok_or_else(|| {
            semantic_not_ready(
                "semantic_projection_event_mismatch",
                format!(
                    "flat-F32 event batch does not map exactly to Core generation {}",
                    index.generation_id()
                ),
            )
        })?;
    let mut candidates = Vec::with_capacity(records.len());
    for (hit, record) in positive_hits.into_iter().zip(records) {
        if record.event_id != hit.event_id
            || record.event_identity_digest != hit.event_identity_digest
            || projection.is_some_and(|projection| !projection.contains(hit.event_id))
        {
            return Err(semantic_not_ready(
                "semantic_projection_event_mismatch",
                format!(
                    "flat-F32 event {} does not match its eligible Core record in generation {}",
                    hit.event_id,
                    index.generation_id()
                ),
            ));
        }
        candidates.push(EventSearchCandidate {
            event: record,
            score: f32::from_bits(hit.similarity_bits),
            semantic_evidence: Some(ctx_history_index::SemanticSearchEvidence {
                core_generation_id: index.generation_id().to_owned(),
                source_text_hash: hit.source_text_hash,
                query_ordinal: hit.query_ordinal,
                start_char: hit.start_char,
                end_char: hit.end_char,
            }),
        });
    }
    candidates.truncate(candidate_limit);
    Ok(candidates)
}

fn semantic_candidates_with_embedding(
    index: &VerifiedIndex,
    pinned: &PinnedFlatGeneration,
    projection: &SemanticFilterProjection,
    candidate_limit: usize,
    embeddings: &[Vec<f32>],
) -> Result<(Vec<EventSearchCandidate>, Value)> {
    let (positive_hits, diagnostics) =
        scan_positive_hits_with_embedding(index, pinned, projection, candidate_limit, embeddings)?;
    let candidates = hydrate_positive_hits(
        index,
        Some(projection),
        positive_hits,
        embeddings.len(),
        candidate_limit,
    )?;
    Ok((candidates, diagnostics))
}

#[allow(clippy::too_many_arguments)]
fn semantic_diagnostics(
    index: &VerifiedIndex,
    pinned: Option<&PinnedFlatGeneration>,
    stats: Option<&SemanticVectorSearchStats>,
    initial_k: usize,
    final_k: usize,
    iterations: usize,
    raw_candidates: usize,
    eligible_candidates: usize,
    filtered_candidates: usize,
    non_positive_candidates: usize,
    eligible_event_count: usize,
) -> Value {
    compact_json(json!({
        "vector_backend": "flat_f32",
        "core_generation_id": index.generation_id(),
        "flat_generation": pinned.map(PinnedFlatGeneration::generation),
        "flat_generation_hash": pinned.map(PinnedFlatGeneration::generation_hash),
        "vector_scan_ms": stats.map(|stats| stats.scan_ms),
        "query_vectors": stats.map(|stats| stats.query_vectors),
        "vector_passes": stats.map_or(0, |stats| stats.vector_passes),
        "chunks_scanned": stats.map(|stats| stats.chunks_scanned),
        "vector_bytes_read": stats.map(|stats| stats.vector_bytes_read),
        "events_scored": stats.map(|stats| stats.events_scored),
        "dot_products": stats.map(|stats| stats.dot_products),
        "initial_k": initial_k,
        "final_k": final_k,
        "iterations": iterations,
        "raw_candidates": raw_candidates,
        "eligible_candidates": eligible_candidates,
        "filtered_candidates": filtered_candidates,
        "non_positive_candidates": non_positive_candidates,
        "metadata_records_loaded": eligible_candidates,
        "core_records_decoded": 0,
        "exhausted": final_k >= eligible_event_count,
        "cap_reached": final_k >= SEMANTIC_EXACT_TOP_K_MAX
            && final_k < eligible_event_count,
    }))
}

fn semantic_not_ready(code: &'static str, detail: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(SemanticNotReady::new(code, detail))
}

fn semantic_query_pin_from_readiness(
    core_generation_id: &str,
    readiness: SourceBackedGenerationPin,
) -> Result<SemanticQueryPin> {
    let pinned = match readiness {
        SourceBackedGenerationPin::NotReady => {
            return Err(semantic_not_ready(
                "semantic_generation_not_acknowledged",
                format!(
                    "flat-F32 projection is missing, stale, partial, or not pinned to Core generation {core_generation_id}"
                ),
            ));
        }
        SourceBackedGenerationPin::ReadyEmpty => None,
        SourceBackedGenerationPin::Ready(pinned) => Some(pinned),
    };
    Ok(SemanticQueryPin {
        core_generation_id: core_generation_id.to_owned(),
        pinned,
        lazy_target: None,
        filter_projection: None,
    })
}

fn validate_semantic_query_generation(
    core_generation_id: &str,
    pin: &SemanticQueryPin,
) -> Result<()> {
    if pin.core_generation_id == core_generation_id {
        return Ok(());
    }
    Err(semantic_not_ready(
        "semantic_generation_receipt_mismatch",
        format!(
            "flat-F32 query pin belongs to Core generation {}, not {}",
            pin.core_generation_id, core_generation_id
        ),
    ))
}

#[cfg(test)]
mod tests;
