use super::*;

// Both route lists and their members are canonical. Shared snapshots compare
// in constant time. Only changed route membership needs a sorted subset check.
pub(super) fn preserves_route_authority(
    base: &[SourceRouteSnapshot],
    next: &[SourceRouteSnapshot],
) -> bool {
    let mut routes = next.iter();
    base.iter().all(|old| {
        let Some(current) = routes.find(|route| route.route_identity() >= old.route_identity())
        else {
            return false;
        };
        if old.exact_snapshot_eq(current) {
            return true;
        }
        if current.route_identity() != old.route_identity()
            || current.missing_state() != old.missing_state()
            || current.sources().len() <= old.sources().len()
        {
            return false;
        }
        let mut members = current.sources().iter();
        old.sources().iter().all(|source| {
            members
                .find(|member| source_sort_key(member) >= source_sort_key(source))
                .is_some_and(|member| member.exact_descriptor_eq(source))
        })
    })
}

impl GenerationWriter {
    // Only changed sources need a proof. Unstaged sources are carried by the
    // pinned base. Append and retain admission already verify exact descriptors.
    pub(super) fn preserves_semantic_history(&self) -> bool {
        let Some(base) = self.base_manifest() else {
            return false;
        };
        if self.requires_full_rebuild
            || !self.deletions.is_empty()
            || !self.route_deletions.is_empty()
            || self
                .partial_source_route_deltas
                .values()
                .any(|delta| !delta.deletions.is_empty())
            || self
                .applied_provider_roots
                .as_ref()
                .is_some_and(|(automatic, digest, roots)| {
                    *automatic != base.automatic_provider_discovery()
                        || digest != base.provider_root_config_digest()
                        || roots != base.provider_roots()
                })
        {
            return false;
        }
        self.pending.values().all(|pending| match &pending.mode {
            PendingSourceMode::Append { .. } | PendingSourceMode::Retain { .. } => true,
            PendingSourceMode::Replace => match &pending.replacement {
                Some(proof) => proof.finished && proof.preserves_base,
                // Ordinary replacement can prove an addition only when this
                // lineage did not exist at all, even under another descriptor.
                None => base
                    .sources
                    .binary_search_by_key(&pending.source.identity().digest(), |source| {
                        source.observation().source().identity().digest()
                    })
                    .is_err(),
            },
        })
    }
}
