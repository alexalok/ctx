use super::*;

const SEMANTIC_OWNER: &str = "semantic_snapshot";

/// Publishes a verified semantic receipt's Core counterpart only while that
/// generation is still active. Ordinary consumers have priority over snapshots.
pub fn promote_semantic_lease(root: &Path, expected_active: &str) -> Result<bool> {
    if !is_generation_id(expected_active) {
        return Err(IndexError::InvalidGenerationId);
    }
    let Some(root) = canonical_existing_index_root(root)? else {
        return Ok(false);
    };
    let _publication_lock = lock_publication(&root)?;
    let Some(pointer) = load_active_generation_pointer(&root)? else {
        return Ok(false);
    };
    if pointer.active().generation_id() != expected_active {
        return Ok(false);
    }
    let lease = GenerationRetentionLease {
        version: GENERATION_RETENTION_LEASE_VERSION,
        owner_kind: SEMANTIC_OWNER.to_owned(),
        owner_id: expected_active.to_owned(),
        target: pointer.active().clone(),
    };
    let previous = load_generation_retention_lease(&root)?;
    if let Some(existing) = &previous {
        if existing.owner_kind() != SEMANTIC_OWNER {
            return Ok(false);
        }
        if existing == &lease {
            return Ok(true);
        }
    }
    publish_pointer_lease(&root, &pointer, &lease, previous.as_ref())?;
    Ok(true)
}

/// Called under the Core writer lock, immediately before replacing the active
/// pointer. A crash between writes leaves an owner that fails the reader's
/// active-ID check. Never bridge such a gap on the next publication.
pub fn advance_semantic_lease_locked(
    root: &Path,
    base: &str,
    next: &str,
    additive: bool,
) -> Result<()> {
    let Some(mut lease) = load_generation_retention_lease(root)? else {
        return Ok(());
    };
    if lease.owner_kind() != SEMANTIC_OWNER {
        return Ok(());
    }
    if !additive || lease.owner_id() != base {
        return remove_lease_file(root);
    }
    if base == next {
        return Ok(());
    }
    lease.owner_id = next.to_owned();
    lease.validate()?;
    publish_lease(root, &lease)
}

/// Retires only the exact semantic lease observed by the maintenance writer.
pub fn retire_semantic_lease(root: &Path, expected: &GenerationRetentionLease) -> Result<bool> {
    if expected.owner_kind() != SEMANTIC_OWNER {
        return Ok(false);
    }
    match release_generation_retention_lease(root, expected) {
        Err(IndexError::GenerationRetentionLeaseOwnerMismatch) => Ok(false),
        result => result,
    }
}

/// Atomically acquires the one durable lease while serialized with Core
/// publication and reclamation. Exact replay by the same owner is idempotent.
pub fn acquire_generation_retention_lease(
    root: impl AsRef<Path>,
    generation_id: &str,
    owner_kind: &str,
    owner_id: &str,
) -> Result<GenerationRetentionLease> {
    if !is_generation_id(generation_id) {
        return Err(IndexError::InvalidGenerationId);
    }
    // Only promotion can establish the initial proof for a semantic owner.
    if owner_kind == SEMANTIC_OWNER {
        return Err(IndexError::InvalidGenerationRetentionLeaseOwner);
    }
    let root = canonical_index_root(root.as_ref())?;
    let _publication_lock = lock_publication(&root)?;

    let previous = load_generation_retention_lease(&root)?;
    if let Some(existing) = &previous {
        if existing.generation_id() == generation_id
            && existing.owner_kind == owner_kind
            && existing.owner_id == owner_id
        {
            return Ok(existing.clone());
        }
        if existing.owner_kind() != SEMANTIC_OWNER {
            return Err(IndexError::GenerationRetentionLeaseConflict {
                retained_generation_id: existing.generation_id().to_owned(),
                owner_kind: existing.owner_kind.clone(),
            });
        }
    }

    let pointer =
        load_active_generation_pointer(&root)?.ok_or(IndexError::MissingActiveGenerationPointer)?;
    let target = std::iter::once(pointer.active())
        .chain(pointer.previous())
        .find(|slot| slot.generation_id() == generation_id)
        .cloned()
        .ok_or_else(|| IndexError::GenerationRetentionLeaseTargetNotRetained {
            requested_generation_id: generation_id.to_owned(),
        })?;
    let lease = GenerationRetentionLease {
        version: GENERATION_RETENTION_LEASE_VERSION,
        owner_kind: owner_kind.to_owned(),
        owner_id: owner_id.to_owned(),
        target,
    };
    publish_pointer_lease(&root, &pointer, &lease, previous.as_ref())?;
    Ok(lease)
}

// Promotion and ordinary acquisition both select a target already protected
// by the pointer pair. Validate it before displacing a semantic owner. A newly
// unrooted directory may share hard links with the active generation.
fn publish_pointer_lease(
    root: &Path,
    pointer: &crate::ActiveGenerationPointer,
    lease: &GenerationRetentionLease,
    previous: Option<&GenerationRetentionLease>,
) -> Result<()> {
    lease.validate()?;
    validate_target_directory(root, lease)?;
    publish_lease(root, lease)?;
    if previous.is_some_and(|old| {
        old.target() != pointer.active() && Some(old.target()) != pointer.previous()
    }) {
        reclaim_unretained_generation_state_with_writer_lock_held(root);
    }
    Ok(())
}
