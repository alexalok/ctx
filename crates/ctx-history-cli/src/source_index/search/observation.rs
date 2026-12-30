use std::{
    path::Path,
    time::{Duration, Instant},
};

use ctx_history_read_application::{
    GenerationRead, GenerationReadRequest, RetainedPeerRead, SearchCollection,
    SearchFailurePhase as ApplicationFailurePhase, SearchRenderMetrics, SearchWorkReceipt,
};
use serde_json::Value;

use super::super::render::search_json_document_from_result;
use super::{
    application_search_failure, refresh_for_search, HistorySemanticPort, RefreshArg,
    RefreshOutcome, SearchRefreshContext, SourceSearchRequest, SourceSearchResult,
};
use crate::{SearchExecutionObservation, SearchFailurePhase, SearchRefreshStatus};

pub(super) fn initial_search_observation() -> SearchExecutionObservation {
    SearchExecutionObservation {
        failure_phase: Some(SearchFailurePhase::Preparation),
        ..SearchExecutionObservation::default()
    }
}

pub(super) fn search_refresh_status(status: &str) -> SearchRefreshStatus {
    match status {
        "existing_generation" => SearchRefreshStatus::ExistingGeneration,
        "daemon_background" => SearchRefreshStatus::DaemonBackground,
        "daemon_unavailable" => SearchRefreshStatus::DaemonUnavailable,
        "admission_rejected" => SearchRefreshStatus::Failed,
        _ => SearchRefreshStatus::Completed,
    }
}

pub(super) fn observed_refresh_for_search(
    request: &SourceSearchRequest,
    mode: RefreshArg,
    data_root: &Path,
    retained_peer: RetainedPeerRead,
    observation: &mut SearchExecutionObservation,
) -> SourceSearchResult<RefreshOutcome> {
    observation.failure_phase = Some(SearchFailurePhase::Refresh);
    let started = Instant::now();
    let result = refresh_for_search(request, mode, data_root, retained_peer);
    observation.refresh_duration = Some(started.elapsed());
    match result {
        Ok(refresh) => {
            observation.refresh_status = Some(search_refresh_status(refresh.status));
            observation.refresh_source_count = Some(refresh.source_count as u64);
            Ok(refresh)
        }
        Err(error) => {
            observation.refresh_status = Some(SearchRefreshStatus::Failed);
            Err(error)
        }
    }
}

pub(super) const fn observed_failure_phase(value: ApplicationFailurePhase) -> SearchFailurePhase {
    match value {
        ApplicationFailurePhase::GenerationOpen => SearchFailurePhase::GenerationOpen,
        ApplicationFailurePhase::QueryPreparation => SearchFailurePhase::QueryPreparation,
        ApplicationFailurePhase::SemanticRetrieval => SearchFailurePhase::SemanticRetrieval,
        ApplicationFailurePhase::IndexQueryDecode => SearchFailurePhase::IndexQueryDecode,
        ApplicationFailurePhase::ResultProjection => SearchFailurePhase::ResultProjection,
    }
}

fn observe_attempt_cost(
    observation: &mut SearchExecutionObservation,
    work: SearchWorkReceipt,
    duration: Option<Duration>,
) {
    fn add(total: &mut Option<u64>, count: Option<u64>) {
        if let Some(count) = count {
            *total = Some(total.unwrap_or_default().saturating_add(count));
        }
    }

    if let Some(duration) = duration {
        observation.query_duration = Some(
            observation
                .query_duration
                .unwrap_or_default()
                .saturating_add(duration),
        );
    }
    let total = &mut observation.work;
    add(&mut total.retrieval_rounds, work.retrieval_rounds);
    add(&mut total.query_executions, work.query_executions);
    add(&mut total.candidate_rows, work.candidate_rows);
    add(&mut total.records_decoded, work.records_decoded);
    add(
        &mut total.encoded_core_bytes_decoded,
        work.encoded_core_bytes_decoded,
    );
}

pub(super) fn observe_search_collection(
    observation: &mut SearchExecutionObservation,
    collection: &SearchCollection,
) {
    observation.backend_requested = Some(collection.requested_backend);
    observation.backend_effective = Some(collection.effective_backend);
    observation.final_candidate_pool = u64::try_from(collection.candidate_pool).ok();
    observation.candidate_pool_truncated = Some(collection.candidate_pool_truncated);
    observation.diversification = Some(collection.diversification);
    observation.stop_reason = collection.stop_reason;
    observation.failure_phase = None;
}

#[allow(clippy::too_many_arguments)]
pub(super) fn search_existing_generation_with_port<P: HistorySemanticPort>(
    plan: ctx_history_read_application::PlannedSearch,
    open: impl FnOnce(&GenerationReadRequest) -> anyhow::Result<GenerationRead>,
    data_root: &Path,
    refresh: SearchRefreshContext<'_>,
    compact_projection: bool,
    semantic_port: &P,
    active_session: Option<ctx_history_read_application::ActiveSessionExclusion>,
    observation: &mut SearchExecutionObservation,
) -> SourceSearchResult<(Value, ctx_history_read_application::SearchApplicationResult)> {
    let mut open = Some(open);
    let mut generation_port = |request: &GenerationReadRequest| {
        open.take().expect("generation port is invoked once")(request)
    };
    let result = ctx_history_read_application::execute_search_observed(
        ctx_history_read_application::SearchApplicationRequest {
            plan,
            generation_target: refresh.target,
            compact_projection,
            active_session,
        },
        &mut generation_port,
        semantic_port,
    )
    .map_err(|error| {
        observe_attempt_cost(observation, error.work(), error.query_duration());
        observation.failure_phase = Some(observed_failure_phase(error.failure_phase()));
        application_search_failure(error)
    })?;
    let query = result.query();
    observe_attempt_cost(
        observation,
        query.collection.work,
        Some(result.query_duration()),
    );
    observe_search_collection(observation, &query.collection);
    observation.failure_phase = Some(SearchFailurePhase::ResultProjection);
    let value = search_json_document_from_result(
        &result,
        data_root,
        refresh.mode,
        SearchRenderMetrics {
            refresh_status: refresh.status,
            refresh_source_count: refresh.source_count,
            query_duration: observation.query_duration.unwrap_or_default(),
        },
    )?;
    observation.failure_phase = None;
    Ok((value, result))
}

#[cfg(test)]
mod admission_rejected_tests {
    use super::*;

    #[test]
    fn retained_cli_attempt_cost_preserves_durations_and_optional_counters() {
        let mut observed = initial_search_observation();
        let first = SearchWorkReceipt {
            retrieval_rounds: Some(2),
            query_executions: Some(1),
            candidate_rows: Some(7),
            records_decoded: None,
            encoded_core_bytes_decoded: Some(14),
        };
        let second = SearchWorkReceipt {
            retrieval_rounds: Some(1),
            query_executions: None,
            candidate_rows: Some(3),
            records_decoded: None,
            encoded_core_bytes_decoded: Some(5),
        };
        observe_attempt_cost(&mut observed, first, Some(Duration::from_millis(27)));
        observe_attempt_cost(&mut observed, second, Some(Duration::from_millis(8)));
        assert_eq!(observed.query_duration, Some(Duration::from_millis(35)));
        assert_eq!(
            observed.work,
            SearchWorkReceipt {
                retrieval_rounds: Some(3),
                query_executions: Some(1),
                candidate_rows: Some(10),
                records_decoded: None,
                encoded_core_bytes_decoded: Some(19),
            }
        );
    }

    #[test]
    fn rejected_optional_admission_is_failed_refresh_not_completed_telemetry() {
        assert_eq!(
            search_refresh_status("admission_rejected"),
            SearchRefreshStatus::Failed
        );
        assert_eq!(
            search_refresh_status("daemon_background"),
            SearchRefreshStatus::DaemonBackground
        );
        assert_eq!(
            search_refresh_status("completed"),
            SearchRefreshStatus::Completed
        );
    }
}
