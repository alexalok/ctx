use std::{io::ErrorKind, path::Path};

use anyhow::Result;
use rusqlite::{params, Connection, OptionalExtension, Transaction};

use super::super::manifest::{
    semantic_policy_fingerprint, source_consumer_build_id, validate_generation_id,
};
use super::readiness::Publication;
use super::{
    maintenance_json_from_connection, FlatPublicationToken, SemanticVectorStore,
    SourceBackedGenerationPin, SourceBackedSemanticGeneration, SourceProjectionAcknowledgement,
    SOURCE_CONTRACT_VERSION,
};
use crate::vector_store::{
    control,
    flat_segments::{FlatResult, FlatSegmentStore, FlatStoreCoordinationGuard, FlatStoreError},
};
use crate::vector_store_schema::semantic_owned_sidecar_result;

const SNAPSHOT: &str = "semantic_snapshot_v1";
const CANDIDATE: &str = "semantic_candidate_v1";

impl SourceProjectionAcknowledgement {
    pub(super) fn token(&self) -> FlatPublicationToken {
        FlatPublicationToken {
            generation: self.flat_generation,
            generation_hash: Some(self.flat_generation_hash.clone()),
        }
    }
}

pub(super) fn clear_slots(transaction: &Transaction<'_>) -> Result<()> {
    transaction.execute(
        "DELETE FROM semantic_maintenance_state WHERE key IN (?1, ?2)",
        [SNAPSHOT, CANDIDATE],
    )?;
    Ok(())
}

pub(super) fn insert_candidate(
    transaction: &Transaction<'_>,
    receipt: &SourceProjectionAcknowledgement,
) -> Result<()> {
    // A crash after a lease switch may leave the selected pair in this slot.
    // Only settlement against the lease may discard a different candidate.
    transaction.execute(
        "INSERT INTO semantic_maintenance_state(key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO NOTHING",
        params![CANDIDATE, serde_json::to_string(receipt)?],
    )?;
    Ok(())
}

fn receipts(conn: &Connection) -> Result<Vec<SourceProjectionAcknowledgement>> {
    let mut receipts = Vec::with_capacity(2);
    for key in [CANDIDATE, SNAPSHOT] {
        if let Some(receipt) = maintenance_json_from_connection(conn, key)? {
            receipts.push(receipt);
        }
    }
    Ok(receipts)
}

impl FlatSegmentStore {
    // Standalone compactions and replacements can run on a handle opened
    // before another writer staged a receipt. Reload under the writer lock.
    pub(crate) fn refresh_standalone_protection(&self, root: &Path) -> FlatResult<()> {
        match control::open_read_only(root) {
            Ok(Some(conn)) => SemanticVectorStore::protect_snapshot_files(self, &conn),
            Ok(None) => self.protect_snapshots(Some(Vec::new())),
            Err(_) => self.protect_snapshots(None),
        }
    }
}

impl SemanticVectorStore {
    pub(crate) fn protect_snapshot_files(
        flat: &FlatSegmentStore,
        conn: &Connection,
    ) -> FlatResult<()> {
        flat.protect_snapshots(
            receipts(conn)
                .ok()
                .map(|slots| slots.iter().map(|receipt| receipt.token()).collect()),
        )
    }

    pub(in super::super) fn prepare_snapshot_retention(
        &self,
        generation: &SourceBackedSemanticGeneration,
    ) -> Result<()> {
        let slots = receipts(&self.conn);
        if self.full_rebuild_pending()?
            || slots.as_ref().is_ok_and(|slots| {
                slots.iter().any(|slot| {
                    slot.contract_version != SOURCE_CONTRACT_VERSION
                        || slot.contract_fingerprint != generation.contract_fingerprint
                        || slot.semantic_policy_fingerprint
                            != generation.semantic_policy_fingerprint
                })
            })
        {
            let transaction = self.conn.unchecked_transaction()?;
            clear_slots(&transaction)?;
            transaction.commit()?;
            self.flat.protect_snapshots(Some(Vec::new()))?;
        } else {
            self.flat.protect_snapshots(
                slots
                    .ok()
                    .map(|slots| slots.iter().map(|receipt| receipt.token()).collect()),
            )?;
        }
        Ok(())
    }

    /// Cheap maintenance hint only. Query admission still validates the named
    /// publication. Never use this check as a substitute for a retained pin.
    pub fn snapshot_slots_settled(&self, selected: Option<&str>) -> Result<bool> {
        // A writer that failed to load a named manifest cannot reclaim files.
        // Force validated settlement even if the receipt itself parses.
        if self.flat.snapshot_cleanup_deferred()? {
            return Ok(false);
        }
        if self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM semantic_maintenance_state WHERE key = ?1)",
            [CANDIDATE],
            |row| row.get::<_, bool>(0),
        )? {
            return Ok(false);
        }
        let raw = self
            .conn
            .query_row(
                "SELECT value FROM semantic_maintenance_state WHERE key = ?1",
                [SNAPSHOT],
                |row| row.get::<_, String>(0),
            )
            .optional()?;
        let Some(raw) = raw else {
            return Ok(selected.is_none());
        };
        let Ok(receipt) = serde_json::from_str::<SourceProjectionAcknowledgement>(&raw) else {
            return Ok(false);
        };
        Ok(selected == Some(receipt.core_generation_id.as_str())
            && receipt.projected_documents != 0
            && receipt.contract_version == SOURCE_CONTRACT_VERSION
            && receipt.contract_fingerprint == super::source_contract_fingerprint(self.contract())?
            && !self.full_rebuild_pending()?)
    }

    /// Check the candidate committed in the exact acknowledgement transaction.
    /// A different unresolved candidate belongs to recovery, never overwrite it.
    pub fn complete_snapshot_staged(&self, core: &str, eligible: u64) -> Result<bool> {
        let Some(receipt): Option<SourceProjectionAcknowledgement> =
            maintenance_json_from_connection(&self.conn, CANDIDATE)?
        else {
            return Ok(false);
        };
        anyhow::ensure!(
            receipt.core_generation_id == core
                && receipt.semantic_documents == eligible
                && receipt.projected_documents != 0
                && self.source_acknowledgement()?.as_ref() == Some(&receipt)
                && self.source_frontier()?.is_none()
                && !self.full_rebuild_pending()?,
            "unresolved semantic snapshot candidate"
        );
        Ok(true)
    }

    /// Disabling retention must not open or reset vectors under a new model.
    pub fn clear_snapshot_slots_at(path: &Path) -> Result<()> {
        let Some(reader) = control::open_read_only(path)? else {
            return Ok(());
        };
        if !reader.query_row(
            "SELECT EXISTS(SELECT 1 FROM semantic_maintenance_state WHERE key IN (?1, ?2))",
            [SNAPSHOT, CANDIDATE],
            |row| row.get::<_, bool>(0),
        )? {
            return Ok(());
        }
        drop(reader);
        let path = crate::private_fs::writable_private_root(path)?;
        let _writer = FlatStoreCoordinationGuard::lock_control_writer(&path)?;
        let mut conn = control::open_writable(&path)?;
        let transaction = conn.transaction()?;
        clear_slots(&transaction)?;
        transaction.commit()?;
        Ok(())
    }

    /// Opt in only for automatic maintenance after settling any prior handover.
    pub fn enable_snapshot_staging(&mut self) {
        self.snapshot_staging = true;
    }

    /// Stage exact coverage without changing which Core generation is served.
    pub fn stage_complete_snapshot(&mut self, core: &str, eligible: u64) -> Result<bool> {
        let _writer = self.flat.snapshot_writer()?;
        let Some(projection) =
            self.acknowledged_source_projection(core, Some(eligible), None, None, false)?
        else {
            return Ok(false);
        };
        if projection.projected_documents == 0 {
            return Ok(false);
        }
        let Some(mut receipt) = self.source_acknowledgement()? else {
            return Ok(false);
        };
        // Exact readiness may have proven a lossless compaction. Bind the
        // actual selected publication, never the pre-compaction filename.
        receipt.flat_generation = projection.flat_generation;
        receipt.flat_generation_hash = projection.flat_generation_hash;
        let transaction = self.conn.transaction()?;
        insert_candidate(&transaction, &receipt)?;
        let candidate: Option<SourceProjectionAcknowledgement> =
            maintenance_json_from_connection(&transaction, CANDIDATE)?;
        let staged = candidate.as_ref() == Some(&receipt);
        transaction.commit()?;
        Self::protect_snapshot_files(&self.flat, &self.conn)?;
        Ok(staged)
    }

    /// Keep only the receipt selected by the caller's authoritative Core lease.
    pub fn settle_snapshots(&mut self, retained_core: Option<&str>) -> Result<()> {
        let _writer = self.flat.snapshot_writer()?;
        let transaction = self.conn.unchecked_transaction()?;
        let mut keep = None;
        if let Some(core) = retained_core {
            validate_generation_id(core)?;
            if !self.full_rebuild_pending()? {
                for key in [CANDIDATE, SNAPSHOT] {
                    let raw = transaction
                        .query_row(
                            "SELECT value FROM semantic_maintenance_state WHERE key = ?1",
                            [key],
                            |row| row.get::<_, String>(0),
                        )
                        .optional()?;
                    let Some(receipt) = raw.and_then(|raw| {
                        serde_json::from_str::<SourceProjectionAcknowledgement>(&raw).ok()
                    }) else {
                        continue;
                    };
                    if receipt.projected_documents == 0 {
                        continue;
                    }
                    match self.validated_projection(
                        &receipt,
                        core,
                        None,
                        Publication::RetainedMetadata,
                    ) {
                        Ok(Some(_)) => {
                            keep = Some(receipt);
                            break;
                        }
                        Ok(None) => continue,
                        Err(error) => match error.downcast_ref::<FlatStoreError>() {
                            Some(
                                FlatStoreError::Corrupt(_)
                                | FlatStoreError::Incompatible(_)
                                | FlatStoreError::LegacySchema(_),
                            ) => continue,
                            Some(FlatStoreError::Io { source, .. })
                                if source.kind() == ErrorKind::NotFound =>
                            {
                                continue
                            }
                            // Preserve both slots on a transient I/O error.
                            _ => return Err(error),
                        },
                    }
                }
            }
        }
        clear_slots(&transaction)?;
        if let Some(receipt) = keep {
            transaction.execute(
                "INSERT INTO semantic_maintenance_state(key, value) VALUES (?1, ?2)",
                params![SNAPSHOT, serde_json::to_string(&receipt)?],
            )?;
        }
        transaction.commit()?;
        Self::protect_snapshot_files(&self.flat, &self.conn)?;
        // A transient failure reloading protection after validation must
        // defer recovery, never signal that the selected lease is obsolete.
        anyhow::ensure!(
            !self.flat.snapshot_cleanup_deferred()?,
            "could not reload semantic snapshot protection after settlement"
        );
        Ok(())
    }

    /// Corroborates an interrupted job which may already be older than the
    /// previous Core pointer. This is not authority to read that generation.
    pub fn snapshot_work_in_progress(&self, core: &str) -> Result<bool> {
        let Some(frontier) = self.source_frontier()? else {
            return Ok(false);
        };
        let fingerprint = super::source_contract_fingerprint(self.contract())?;
        Ok(frontier.core_generation_id == core
            && frontier.contract_version == SOURCE_CONTRACT_VERSION
            && frontier.contract_fingerprint == fingerprint
            && frontier.semantic_policy_fingerprint
                == semantic_policy_fingerprint(self.contract())?
            && frontier.consumer_build_id == source_consumer_build_id(&fingerprint, core)
            && frontier.last_failure.is_none())
    }

    /// Caller must pin the Core lease target and recheck lease authority
    /// before use. Either slot may own that target mid-handover.
    pub fn pin_retained_snapshot(
        &self,
        core: &str,
        eligible: u64,
    ) -> Result<SourceBackedGenerationPin> {
        self.pin_retained_snapshot_with_budget(
            core,
            eligible,
            &mut crate::RetainedLockBudget::default(),
            None,
        )
    }

    pub(crate) fn pin_retained_snapshot_with_budget(
        &self,
        core: &str,
        eligible: u64,
        budget: &mut crate::RetainedLockBudget,
        mut cache: Option<&mut crate::RetainedSnapshotCache>,
    ) -> Result<SourceBackedGenerationPin> {
        self.validate_passive_snapshot_coordination()?;
        let pin = semantic_owned_sidecar_result((|| {
            validate_generation_id(core)?;
            if self.full_rebuild_pending()? || self.flat.model_contract_reset_pending()? {
                return Ok(SourceBackedGenerationPin::NotReady);
            }
            for receipt in receipts(&self.conn)? {
                if receipt.projected_documents == 0 {
                    continue;
                }
                if let Some(projection) = self.validated_projection(
                    &receipt,
                    core,
                    Some(eligible),
                    Publication::RetainedPin(budget, cache.as_deref_mut()),
                )? {
                    if let Some(pin) = projection.flat {
                        return Ok(SourceBackedGenerationPin::Ready(pin));
                    }
                }
            }
            Ok(SourceBackedGenerationPin::NotReady)
        })())?;
        self.validate_passive_snapshot_coordination()?;
        Ok(pin)
    }
}
