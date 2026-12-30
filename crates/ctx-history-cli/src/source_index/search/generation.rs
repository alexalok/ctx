use std::{collections::BTreeSet, path::Path};

use ctx_daemon_cli::PinnedSourceBackedGeneration;
use ctx_history_index::VerifiedIndex;
use ctx_history_read_application::{
    resolve_session_with_refs, ActiveSessionExclusion, CompactRefResolver, GenerationRead,
    GenerationReadRequest, GenerationReadTarget, PlannedSearch, RetainedPeerRead,
    SearchApplicationResult, SemanticFallbackDiagnostics,
};
use serde_json::Value;

use super::super::compact_presentation::generation_read;
use super::{
    search_existing_generation_with_port, HistorySemanticError, HistorySemanticPort, RefreshArg,
    RefreshOutcome, SearchRefreshContext, SourceSearchResult,
};
use crate::{config, SearchExecutionObservation, SearchFailurePhase};

pub(in crate::source_index) fn retained_search_allowed(
    config: &config::AppConfig,
    mode: RefreshArg,
    needs_semantic: bool,
) -> bool {
    config.daemon.enabled
        && !config.scheduled_indexing
        && needs_semantic
        && matches!(mode, RefreshArg::Off | RefreshArg::Background)
}

fn mark_retained_search(value: &mut Value, active_id: &str) {
    value["retrieval"]["active_generation_id"] = active_id.into();
    value["retrieval"]["semantic_snapshot"] = "retained".into();
}

// The selector can repin active during admission. Resolve every selector against
// that final read, including its compact-reference peer and archive identities.
fn retained_plan(
    plan: &PlannedSearch,
    active: &GenerationRead,
    served: &GenerationRead,
) -> SourceSearchResult<Option<PlannedSearch>> {
    if plan.request().session.is_none() && plan.request().exclude_sessions.is_empty() {
        return Ok(Some(plan.clone()));
    }
    let mut request = plan.request().clone();
    let refs = CompactRefResolver::new(active.index(), active.retained_peer());
    let mut present = true;
    let mut seen = BTreeSet::new();
    for selector in request
        .session
        .iter_mut()
        .chain(&mut request.exclude_sessions)
    {
        let id = resolve_session_with_refs(&refs, selector)?.session_id;
        if seen.insert(id.as_uuid()) {
            present &= served
                .index()
                .session_by_id(id.as_uuid())?
                .is_some_and(|session| session.session_id == id);
        }
        *selector = id.to_string();
    }
    if !present {
        return Ok(None);
    }
    let mut unique = BTreeSet::new();
    request
        .exclude_sessions
        .retain(|id| unique.insert(id.clone()));
    Ok(Some(ctx_history_read_application::plan_search(
        request,
        plan.policy(),
    )?))
}

pub(in crate::source_index) fn semantic_fallback_error(
    fallback: &SemanticFallbackDiagnostics,
) -> HistorySemanticError {
    match fallback.reason {
        Some(reason) => {
            HistorySemanticError::not_ready(reason, &fallback.detail, fallback.retryable)
        }
        None => HistorySemanticError::failed(&fallback.detail),
    }
}

/// Replay the typed failure through the normal active hybrid fallback without
/// issuing another query embedding or reusing lexical hits from the older Core.
struct FailedSemanticPort(HistorySemanticError);

impl HistorySemanticPort for FailedSemanticPort {
    type Query<'a> = <crate::semantic::SemanticQueryAdapter<'a> as HistorySemanticPort>::Query<'a>;

    fn begin_query<'a>(
        &'a self,
        _: &'a VerifiedIndex,
    ) -> Result<Self::Query<'a>, HistorySemanticError> {
        Err(self.0.clone())
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::source_index) fn search_cli_generation<
    P: HistorySemanticPort,
    R: HistorySemanticPort,
>(
    plan: PlannedSearch,
    data_root: &Path,
    mode: RefreshArg,
    refresh: RefreshOutcome,
    compact: bool,
    port: &P,
    selected: Option<(PinnedSourceBackedGeneration, R)>,
    active_session: Option<ActiveSessionExclusion>,
    observation: &mut SearchExecutionObservation,
) -> SourceSearchResult<(Value, SearchApplicationResult)> {
    let Some((pin, retained_port)) = selected else {
        return search_pinned_generation(
            plan,
            data_root,
            mode,
            refresh,
            compact,
            port,
            active_session,
            observation,
        );
    };
    let RefreshOutcome {
        pin: active_pin,
        status,
        source_count,
    } = refresh;
    observation.failure_phase = Some(SearchFailurePhase::GenerationOpen);
    let open = |pin: PinnedSourceBackedGeneration, target, retained_peer| {
        generation_read(
            pin.into_index(),
            &GenerationReadRequest {
                target,
                retained_peer,
            },
            Some(data_root),
        )
    };
    let active = open(
        active_pin,
        GenerationReadTarget::Active,
        ctx_history_read_application::retained_peer_read_for_search(plan.request(), compact),
    )?;
    let target = GenerationReadTarget::Exact(pin.generation_id().to_owned());
    let served = open(pin, target.clone(), RetainedPeerRead::Omit)?;
    observation.failure_phase = Some(SearchFailurePhase::QueryPreparation);
    let active_context = SearchRefreshContext {
        mode,
        status,
        source_count,
        target: GenerationReadTarget::Active,
    };
    let Some(retained_plan) = retained_plan(&plan, &active, &served)? else {
        return search_existing_generation_with_port(
            plan,
            |_| Ok(active),
            data_root,
            active_context,
            compact,
            port,
            active_session,
            observation,
        );
    };
    let before_retained = *observation;
    let (mut value, result) = search_existing_generation_with_port(
        retained_plan.bind_active_session(active.index(), active_session.as_ref()),
        |_| Ok(served),
        data_root,
        SearchRefreshContext {
            mode,
            status,
            source_count,
            target,
        },
        false,
        &retained_port,
        None,
        observation,
    )?;
    if let Some(fallback) = &result.query().collection.semantic_fallback {
        let error = semantic_fallback_error(fallback);
        // Keep the discarded attempt's cost. Only the active attempt can
        // supply terminal facts, even when the retry itself fails.
        *observation = SearchExecutionObservation {
            work: observation.work,
            query_duration: observation.query_duration,
            ..before_retained
        };
        return search_existing_generation_with_port(
            plan,
            |_| Ok(active),
            data_root,
            active_context,
            compact,
            &FailedSemanticPort(error),
            active_session,
            observation,
        );
    }
    mark_retained_search(&mut value, active.index().generation_id());
    Ok((value, result))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn search_pinned_generation<P: HistorySemanticPort>(
    plan: PlannedSearch,
    data_root: &Path,
    refresh_mode: RefreshArg,
    refresh: RefreshOutcome,
    compact_projection: bool,
    semantic_port: &P,
    active_session: Option<ActiveSessionExclusion>,
    observation: &mut SearchExecutionObservation,
) -> SourceSearchResult<(Value, SearchApplicationResult)> {
    let RefreshOutcome {
        pin,
        status,
        source_count,
    } = refresh;
    observation.failure_phase = Some(SearchFailurePhase::QueryPreparation);
    search_existing_generation_with_port(
        plan,
        |request| generation_read(pin.into_index(), request, Some(data_root)),
        data_root,
        SearchRefreshContext {
            target: GenerationReadTarget::Active,
            mode: refresh_mode,
            status,
            source_count,
        },
        compact_projection,
        semantic_port,
        active_session,
        observation,
    )
}
