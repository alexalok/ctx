//! Passive admission of one complete, older Core/Flat pair. No query text or model
//! work is allowed until both reader pins have survived the publication check.
use super::*;
use crate::{
    attribution_maintenance::active_persistent_daemon_owner,
    composition::observe_runtime_config,
    semantic_completion::{SelectedSemanticCompletion, SemanticCompletionDaemonConfig},
};
use ctx_daemon_runtime::{read_daemon_job_status, read_daemon_status, DaemonQueryEndpointIdentity};
use ctx_daemon_service::{
    classify_exact_daemon_semantic_completion, daemon_semantic_job_path,
    read_daemon_service_endpoint_identity, DaemonIpcService, DaemonSemanticCompletionObservation,
};
use ctx_history_index::{
    active_generation_id_from_pointer, load_generation_retention_lease,
    previous_generation_id_from_pointer, GenerationRetentionLease,
};
use ctx_history_refresh::source_backed_index_root;
use ctx_semantic_index::RetainedLockBudget;

type RetainedSearch<'a> = (PinnedSourceBackedGeneration, SemanticQueryAdapter<'a>);

/// The active generation still gets a chance to serve a query after this
/// rejection. Only surface it if that generation also lacks semantic coverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetainedSearchRejection {
    StaleHeartbeat { heartbeat_age_ms: u64 },
    LagExceeded { lag_ms: u64, max_lag_ms: u64 },
}

/// Make one attempt. A changed publication invalidates the caller's choice of
/// active index; other unavailable optional evidence leaves exact handling intact.
pub fn try_retained_search<'a>(
    data_root: &'a Path,
    active: &VerifiedIndex,
) -> Result<Option<RetainedSearch<'a>>> {
    try_retained_search_with(
        data_root,
        active,
        &mut RetainedLockBudget::default(),
        &mut None,
        || Ok(()),
    )
}

/// Retry a publication race once, preserving the caller's compact-ID policy.
/// Resolve session filters and plan the active fallback *after* this call,
/// using the possibly replaced active pin.
pub fn select_retained_search<'a>(
    data_root: &'a Path,
    active: &mut PinnedSourceBackedGeneration,
    retain_peer: bool,
) -> Result<Option<RetainedSearch<'a>>> {
    select_retained_search_observed(data_root, active, retain_peer, &mut None)
}

/// Capture a diagnostic from the final admission attempt only.
pub fn select_retained_search_observed<'a>(
    data_root: &'a Path,
    active: &mut PinnedSourceBackedGeneration,
    retain_peer: bool,
    rejection: &mut Option<RetainedSearchRejection>,
) -> Result<Option<RetainedSearch<'a>>> {
    *rejection = None;
    select_with(data_root, active, retain_peer, |root, active, budget| {
        // Observations from a discarded publication never escape a race.
        let mut reason = None;
        let selected = try_retained_search_with(root, active, budget, &mut reason, || Ok(()))?;
        *rejection = reason;
        Ok(selected)
    })
}

pub(super) fn select_with<'a>(
    data_root: &'a Path,
    active: &mut PinnedSourceBackedGeneration,
    retain_peer: bool,
    mut select: impl FnMut(
        &'a Path,
        &VerifiedIndex,
        &mut RetainedLockBudget,
    ) -> Result<Option<RetainedSearch<'a>>>,
) -> Result<Option<RetainedSearch<'a>>> {
    let mut budget = RetainedLockBudget::default();
    match select(data_root, active.verified_index(), &mut budget) {
        Err(error) if active_generation_changed_during_repin(&error) => {}
        result => return result,
    }
    match PinnedSourceBackedGeneration::open_active_read_only(data_root, retain_peer) {
        Ok(pin) => *active = pin,
        // A checksum failure can mean actual damage to the successor. Only
        // another publication race may fall back to the prior active pin.
        Err(error) if active_generation_changed_during_repin(&error) => return Ok(None),
        Err(error) => return Err(error),
    }
    match select(data_root, active.verified_index(), &mut budget) {
        Err(error) if active_generation_changed_during_repin(&error) => Ok(None),
        result => result,
    }
}

pub(super) fn try_retained_search_with<'a>(
    root: &'a Path,
    active: &VerifiedIndex,
    budget: &mut RetainedLockBudget,
    rejection: &mut Option<RetainedSearchRejection>,
    after_core_pin: impl FnOnce() -> Result<()>,
) -> Result<Option<RetainedSearch<'a>>> {
    let index_root = source_backed_index_root(root);
    let Some(lease) = load_generation_retention_lease(&index_root).ok().flatten() else {
        return Ok(None);
    };
    if lease.owner_kind() != "semantic_snapshot" {
        return Ok(None);
    }
    let active_id = active.generation_id();
    if active_generation_id_from_pointer(&index_root)?.as_deref() != Some(active_id) {
        return Err(IndexError::ConcurrentGenerationChange.into());
    }
    if lease.owner_id() != active_id || lease.generation_id() == active_id {
        return Ok(None);
    }
    let Some(authority) = catch_up_authority(root, &lease, rejection) else {
        return Ok(None);
    };
    if !unacknowledged(active, root, &authority.contract) {
        return Ok(None);
    }

    let core = PinnedSourceBackedGeneration::open_retained_read_only(root, &lease);
    if core.is_ok() {
        after_core_pin()?;
    }
    let pair = core.and_then(|pin| {
        // Compare pinned generations before any retained vector mapping, IPC or
        // embedding. Idle time and query filters do not affect this limit.
        // Preserve availability for undated histories where lag is unknown.
        if let (Some(latest), Some(snapshot)) = (
            active.latest_event_timestamp_unix_ms()?,
            pin.verified_index().latest_event_timestamp_unix_ms()?,
        ) {
            let max_lag_ms = authority.max_lag_ms;
            let lag_ms = latest.abs_diff(snapshot);
            if latest > snapshot && lag_ms > max_lag_ms {
                *rejection = Some(RetainedSearchRejection::LagExceeded { lag_ms, max_lag_ms });
                return Ok(None);
            }
        }
        let vectors = daemon_scan::retained::pin_retained(
            pin.verified_index(),
            root,
            &authority.contract,
            active_id,
            budget,
        )?;
        Ok(Some((pin, vectors)))
    });

    // A failed optional open can itself be the result of a handover. Check
    // publication even then, before returning to the ordinary exact path.
    let admissible = matches!(pair, Ok(Some(_)))
        && catch_up_authority(root, &lease, rejection).as_ref() == Some(&authority)
        && unacknowledged(active, root, &authority.contract);
    if active_generation_id_from_pointer(&index_root)?.as_deref() != Some(active_id)
        || load_generation_retention_lease(&index_root)
            .ok()
            .flatten()
            .as_ref()
            != Some(&lease)
    {
        return Err(IndexError::ConcurrentGenerationChange.into());
    }
    let (pin, vectors) = match pair {
        Ok(Some(pair)) => pair,
        Err(error) if active_generation_changed_during_repin(&error) => return Err(error),
        Ok(None) | Err(_) => return Ok(None),
    };
    if !admissible {
        return Ok(None);
    }
    let adapter = SemanticQueryAdapter {
        data_root: root,
        execution: SemanticQueryExecution::Retained(Box::new(RetainedExecution {
            contract: authority.contract,
            pin: Mutex::new(Some(vectors.0)),
            ticket: vectors.1,
        })),
    };
    Ok(Some((pin, adapter)))
}

fn unacknowledged(active: &VerifiedIndex, root: &Path, contract: &SemanticModelContract) -> bool {
    SemanticQueryPin::preflight_readiness(active, root, contract).is_err_and(|error| {
        error
            .downcast_ref::<SemanticNotReady>()
            .is_some_and(|reason| reason.code() == "semantic_generation_not_acknowledged")
    })
}

#[derive(PartialEq)]
struct Authority {
    owner: Value,
    endpoint: DaemonQueryEndpointIdentity,
    contract: SemanticModelContract,
    throttling: bool,
    max_lag_ms: u64,
}

fn catch_up_authority(
    root: &Path,
    lease: &GenerationRetentionLease,
    rejection: &mut Option<RetainedSearchRejection>,
) -> Option<Authority> {
    let config = observe_runtime_config(root).ok()?;
    if !config.daemon.watches_filesystem()
        || config.daemon.mode.runs_only_source_refresh()
        || !config.semantic_search_enabled()
    {
        return None;
    }
    let (pid, owner) = active_persistent_daemon_owner(root)?;
    let status = read_daemon_status(root)?;
    let started = owner["started_at_ms"].as_i64().filter(|ms| *ms > 0)?;
    if owner["owner_id"].as_str()?.is_empty()
        || status["schema_version"] != 1
        || status["status"] != "running"
        || !status["last_error"].is_null()
        || !status["config_reload"]["snapshot_error"].is_null()
        || status["pid"] != pid
        || status["started_at_ms"] != started
        || status["semantic_runtime_active"] != true
    {
        return None;
    }
    let now = ctx_history_core::utc_now().timestamp_millis();
    if !ctx_daemon_application::daemon_owner_has_fresh_heartbeat_or_is_starting(
        Some(&status),
        pid,
        started,
        now,
    ) {
        // Missing, malformed or future timestamps also fail closed, but they
        // are not evidence of an aging heartbeat.
        *rejection = status["heartbeat_at_ms"]
            .as_i64()
            .filter(|at| *at > 0 && *at < now)
            .map(|at| RetainedSearchRejection::StaleHeartbeat {
                heartbeat_age_ms: now.abs_diff(at),
            });
        return None;
    }
    let endpoint =
        read_daemon_service_endpoint_identity(root, DaemonIpcService::SemanticQuery).ok()??;
    if endpoint.owner_pid != pid {
        return None;
    }
    let job = read_daemon_job_status(&daemon_semantic_job_path(root))?;
    if job["schema_version"] != 1
        || !job["last_error"].is_null()
        || !job["failure_class"].is_null()
        || !job["snapshot_error"].is_null()
    {
        return None;
    }
    let generation = job["core_generation_id"].as_str()?;
    let selected =
        SelectedSemanticCompletion::new(generation, config.semantic_embedding_executor().clone())
            .ok()?;
    let throttling = config.semantic_builtin_throttling_configured();
    let target = selected.daemon_target(
        generation,
        SemanticCompletionDaemonConfig::new(true, "full", true, throttling),
    );
    match classify_exact_daemon_semantic_completion(&status, Some(&job), &target) {
        // A durable ready job can predate this daemon. It remains valid until
        // the first progress receipt for the successor replaces it.
        DaemonSemanticCompletionObservation::Ready
            if generation == lease.generation_id()
                && job
                    .get("source_generation_ready")
                    .is_none_or(|ready| ready == true)
                && job
                    .get("source_work_remaining")
                    .is_none_or(|remaining| remaining == false) => {}
        DaemonSemanticCompletionObservation::Pending(progress)
            if progress.reload_status.as_deref() == Some("applied")
                && progress.requested_config_matches
                && progress.applied_config_matches
                && progress.job_target_matches
                && progress.job_status.as_deref() == Some("budget_exhausted")
                && progress
                    .job_last_run_at_ms
                    .is_some_and(|run| run >= started)
                && progress.job_source_generation_ready == Some(false)
                && progress.job_source_work_remaining == Some(true)
                && pending_generation_matches(root, generation, lease, &selected.contract) => {}
        _ => return None,
    }
    Some(Authority {
        owner,
        endpoint,
        contract: selected.contract,
        throttling,
        max_lag_ms: config.semantic_snapshot_max_lag_ms,
    })
}

fn pending_generation_matches(
    root: &Path,
    generation: &str,
    lease: &GenerationRetentionLease,
    contract: &SemanticModelContract,
) -> bool {
    if generation == lease.generation_id() {
        return false;
    }
    // The additive lease certifies continuity up to the active generation.
    // Corroborate a superseded worker without relying on sortable IDs or
    // scanning any old generations.
    generation == lease.owner_id()
        || previous_generation_id_from_pointer(&source_backed_index_root(root))
            .ok()
            .flatten()
            .as_deref()
            == Some(generation)
        || SemanticVectorStore::open_read_only(&source_backed_semantic_vector_path(root), contract)
            .ok()
            .flatten()
            .is_some_and(|store| store.snapshot_work_in_progress(generation).unwrap_or(false))
}
