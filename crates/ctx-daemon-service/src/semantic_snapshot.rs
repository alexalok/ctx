//! The daemon maintenance thread is the only publisher. Each store operation
//! releases SQLite and Flat locks before we enter Core publication.
use std::path::Path;

use anyhow::Result;
use ctx_history_index::{
    active_generation_id_from_pointer, load_generation_retention_lease, promote_semantic_lease,
    retire_semantic_lease, GenerationRetentionLease,
};
use ctx_history_refresh::source_backed_index_root;
use ctx_semantic_index::{
    source_backed_semantic_vector_path, SemanticModelContract, SemanticVectorStore,
    SourceBackedGenerationReadiness,
};

use crate::{
    source_backed_refresh_coordinator::pin_published_generation, PinnedSourceBackedGeneration,
};

fn selected_lease(root: &Path) -> Result<Option<GenerationRetentionLease>> {
    Ok(load_generation_retention_lease(root)?
        .filter(|lease| lease.owner_kind() == "semantic_snapshot"))
}

pub(crate) fn retire_observed_lease(
    root: &Path,
    observed: &GenerationRetentionLease,
) -> Result<()> {
    if retire_semantic_lease(root, observed)? {
        return Ok(());
    }
    let Some(current) = selected_lease(root)? else {
        return Ok(());
    };
    // An intervening append can change the owner ID while retaining the
    // same slot. Retry that CAS once. A new pair or another lost race needs
    // fresh reconciliation before any receipts can be discarded.
    anyhow::ensure!(
        current.target() == observed.target()
            && (retire_semantic_lease(root, &current)? || selected_lease(root)?.is_none()),
        "semantic snapshot changed during retirement"
    );
    Ok(())
}

pub(crate) fn retire_pair(data_root: &Path) -> Result<()> {
    let root = source_backed_index_root(data_root);
    if let Some(lease) = selected_lease(&root)? {
        retire_observed_lease(&root, &lease)?;
    }
    SemanticVectorStore::clear_snapshot_slots_at(&source_backed_semantic_vector_path(data_root))
}

/// Resolve a crash on either side of the Core pointer switch. A receipt
/// without an authoritative lease can never elect itself.
pub(crate) fn recover_pair(data_root: &Path, store: &mut SemanticVectorStore) -> Result<()> {
    let root = source_backed_index_root(data_root);
    let lease = selected_lease(&root)?;
    let selected = lease.as_ref().map(GenerationRetentionLease::generation_id);
    if !store.snapshot_slots_settled(selected)? {
        store.settle_snapshots(selected)?;
        if let Some(lease) = &lease {
            if !store.snapshot_slots_settled(selected)? {
                retire_observed_lease(&root, lease)?;
            }
        }
    }
    Ok(())
}

/// Called only on an exact ready result, after recovery and reconciliation.
/// Ordinary completion has already committed a candidate. The ready shortcut
/// can also encounter a pre-upgrade acknowledgement with no candidate.
pub(crate) fn publish_complete_pair(
    data_root: &Path,
    target: &PinnedSourceBackedGeneration,
    store: &mut SemanticVectorStore,
) -> Result<bool> {
    let core = target.generation_id();
    let eligible = target.semantic_eligible_event_count()?;
    let root = source_backed_index_root(data_root);
    if !store.complete_snapshot_staged(core, eligible)?
        && !store.stage_complete_snapshot(core, eligible)?
    {
        if matches!(
            store.source_backed_generation_readiness_exact(core, eligible)?,
            SourceBackedGenerationReadiness::ReadyEmpty
        ) && active_generation_id_from_pointer(&root)?.as_deref() == Some(core)
        {
            retire_pair(data_root)?;
        }
        return Ok(false);
    }
    let promoted = promote_semantic_lease(&root, core)?;
    // Even a lost race must discard the unselected candidate and preserve A.
    recover_pair(data_root, store)?;
    Ok(promoted)
}

/// A pre-upgrade daemon may have written an exact acknowledgement and job
/// status but no pair. Seed it before the first scheduled Core publication.
/// If a handover was interrupted, recover only the lease-selected receipt.
/// The ordinary ready path can retry the new publication on its own turn.
pub(crate) fn startup_pair(data_root: &Path, contract: &SemanticModelContract) -> Result<()> {
    let path = source_backed_semantic_vector_path(data_root);
    if SemanticVectorStore::source_backed_reconciliation_contract_matches_at(&path, contract)?
        != Some(true)
    {
        return retire_pair(data_root);
    }
    let Some(target) = pin_published_generation(data_root)? else {
        return retire_pair(data_root);
    };
    maintain_pair(data_root, &target, contract, None)
}

/// A worker has already checked exact readiness. Reuse its pin and result
/// instead of reopening Core and revalidating all manifest metadata.
pub(crate) fn ready_pair(
    data_root: &Path,
    target: &PinnedSourceBackedGeneration,
    contract: &SemanticModelContract,
    nonempty: bool,
) -> Result<()> {
    maintain_pair(data_root, target, contract, Some(nonempty))
}

fn maintain_pair(
    data_root: &Path,
    target: &PinnedSourceBackedGeneration,
    contract: &SemanticModelContract,
    exact: Option<bool>,
) -> Result<()> {
    let path = source_backed_semantic_vector_path(data_root);
    let root = source_backed_index_root(data_root);
    let lease = load_generation_retention_lease(&root)?;
    if lease
        .as_ref()
        .is_some_and(|lease| lease.owner_kind() != "semantic_snapshot")
    {
        return SemanticVectorStore::clear_snapshot_slots_at(&path);
    }
    let Some(reader) = SemanticVectorStore::open_read_only(&path, contract)? else {
        return Ok(());
    };
    let selected = lease.as_ref().map(GenerationRetentionLease::generation_id);
    let settled = reader.snapshot_slots_settled(selected)?;
    let ready = match exact {
        Some(nonempty) => Some(nonempty),
        None if !settled => None,
        None => match reader.source_backed_generation_readiness_exact(
            target.generation_id(),
            target.semantic_eligible_event_count()?,
        )? {
            SourceBackedGenerationReadiness::Ready { .. } => Some(true),
            SourceBackedGenerationReadiness::ReadyEmpty => Some(false),
            SourceBackedGenerationReadiness::NotReady => None,
        },
    };
    if settled
        && lease
            .as_ref()
            .is_none_or(|lease| lease.owner_id() == target.generation_id())
        && ready.is_none_or(|nonempty| selected == nonempty.then_some(target.generation_id()))
    {
        return Ok(());
    }
    drop(reader);
    if let Some(mut store) =
        SemanticVectorStore::open_source_backed_reconciliation_if_contract_matches_at(
            &path, contract,
        )?
    {
        recover_pair(data_root, &mut store)?;
        // With no lease left, the discarded slots have no authority. Retry
        // from the independently verified exact acknowledgement before Core
        // refresh, since a durable ready job can suppress worker catch-up.
        if ready.is_some() || load_generation_retention_lease(&root)?.is_none() {
            publish_complete_pair(data_root, target, &mut store)?;
        }
    }
    Ok(())
}
