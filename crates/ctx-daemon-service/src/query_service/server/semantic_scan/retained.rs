//! One reusable Flat mapping per daemon. Each admitted search separately owns
//! its Core reader and a cheap clone of the mapping until its single scan.
use super::*;
use crate::PinnedSourceBackedGeneration;
use ctx_history_index::{load_generation_retention_lease, GenerationRetentionLease};
use ctx_semantic_index::{RetainedLockBudget, RetainedSnapshotCache};
use std::{
    collections::HashMap,
    sync::OnceLock,
    time::{Duration, Instant},
};
use uuid::Uuid;

const MAX_ADMISSIONS: usize = 32;
// Up to 32 sequential embed_query IPCs (30s each), plus scheduling slack.
const ADMISSION_TIMEOUT: Duration = Duration::from_secs(17 * 60);

struct CachedMapping {
    lease: GenerationRetentionLease,
    mappings: RetainedSnapshotCache,
}

#[derive(Default)]
pub(super) struct RetainedCache {
    // Serialize retained cache fills separately from the active scan cache.
    // No writer lock is held while hashing payloads.
    current: Arc<Mutex<Option<CachedMapping>>>,
    pending: Arc<Mutex<HashMap<Uuid, Admission>>>,
    reaper: OnceLock<std::io::Result<()>>,
}

pub(super) struct Admission {
    pub(super) index: VerifiedIndex,
    pub(super) pin: SemanticQueryPin,
    pub(super) hit: bool,
    started: Instant,
}

impl RetainedCache {
    fn admit(
        &self,
        root: &Path,
        contract: &SemanticModelContract,
        request: &Value,
        budget: &mut RetainedLockBudget,
    ) -> Result<Option<(Uuid, String)>> {
        let index_root = source_backed_index_root(root);
        let mut current = self
            .current
            .lock()
            .map_err(|_| anyhow!("retained cache poisoned"))?;
        let selected = load_generation_retention_lease(&index_root)?;
        if current.as_ref().map(|cached| &cached.lease) != selected.as_ref() {
            *current = None;
        }
        let lease = selected
            .filter(|lease| {
                lease.owner_kind() == "semantic_snapshot"
                    && lease.owner_id() != lease.generation_id()
                    && request["active_generation_id"] == lease.owner_id()
                    && request["core_generation_id"] == lease.generation_id()
            })
            .ok_or_else(|| anyhow!("retained lease mismatch"))?;
        let still_selected =
            || -> Result<bool> {
                Ok(active_generation_id_from_pointer(&index_root)?.as_deref()
                    == Some(lease.owner_id())
                    && load_generation_retention_lease(&index_root)?.as_ref() == Some(&lease))
            };
        anyhow::ensure!(still_selected()?, "retained lease changed");
        let index =
            PinnedSourceBackedGeneration::open_retained_read_only(root, &lease)?.into_index();
        if self.ensure_cleanup(index_root.clone()).is_err() {
            return Ok(None);
        }
        let cached = current.get_or_insert_with(|| CachedMapping {
            lease: lease.clone(),
            mappings: RetainedSnapshotCache::default(),
        });
        let pin = SemanticQueryPin::preflight_retained_cached(
            &index,
            root,
            &semantic_index_contract(contract)?,
            budget,
            &mut cached.mappings,
        )?;
        let hash = pin
            .flat_generation_hash()
            .ok_or_else(|| anyhow!("empty retained pin"))?
            .to_owned();
        anyhow::ensure!(still_selected()?, "retained lease changed");
        let hit = cached.mappings.was_hit();
        drop(current);
        let mut pending = self
            .pending
            .lock()
            .map_err(|_| anyhow!("retained readers poisoned"))?;
        if pending.len() >= MAX_ADMISSIONS {
            return Ok(None);
        }
        let token = Uuid::new_v4();
        pending.insert(
            token,
            Admission {
                index,
                pin,
                hit,
                started: Instant::now(),
            },
        );
        Ok(Some((token, hash)))
    }

    // Normal scans consume their token. Reap abandoned readers after a
    // client crash and release retired mappings even without another query.
    fn ensure_cleanup(&self, index_root: std::path::PathBuf) -> Result<()> {
        self.reaper
            .get_or_init(|| {
                let pending = Arc::downgrade(&self.pending);
                let current = Arc::downgrade(&self.current);
                std::thread::Builder::new()
                    .name("ctx-retained-cleanup".into())
                    .spawn(move || loop {
                        std::thread::sleep(Duration::from_secs(30));
                        let (Some(pending), Some(current)) = (pending.upgrade(), current.upgrade())
                        else {
                            break;
                        };
                        pending
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .retain(|_, admission| admission.started.elapsed() < ADMISSION_TIMEOUT);
                        let mut entry = current
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if entry.as_ref().is_some_and(|cached| {
                            load_generation_retention_lease(&index_root)
                                .ok()
                                .flatten()
                                .as_ref()
                                != Some(&cached.lease)
                        }) {
                            *entry = None;
                        }
                    })
                    .map(|_| ())
            })
            .as_ref()
            .map_err(|err| anyhow!("start retained cleanup: {err}"))?;
        Ok(())
    }

    /// Never reselect an admitted query after promotion. No lookup by bare
    /// generation is allowed, and cancellation or scoring consumes the grant.
    pub(super) fn take(&self, request: &Value) -> Result<Admission> {
        let token = request["retained_token"]
            .as_str()
            .and_then(|s| Uuid::parse_str(s).ok())
            .ok_or_else(|| anyhow!("invalid retained token"))?;
        self.pending
            .lock()
            .map_err(|_| anyhow!("retained readers poisoned"))?
            .remove(&token)
            .filter(|a| {
                a.started.elapsed() < ADMISSION_TIMEOUT
                    && request["core_generation_id"] == a.index.generation_id()
                    && request["flat_generation_hash"].as_str() == a.pin.flat_generation_hash()
            })
            .ok_or_else(|| anyhow!("unknown or expired retained reader"))
    }

    pub(super) fn handle(
        &self,
        root: &Path,
        contract: &SemanticModelContract,
        schema_version: u64,
        request: &Value,
    ) -> Result<Value> {
        let mut budget = RetainedLockBudget::default();
        let mut response = json!({
            "ok": true,
            "schema_version": schema_version,
            "model_key": contract.model_key(),
            "model_contract_fingerprint": contract.fingerprint(),
            "executor_route_identity": contract.executor_route_identity(),
            "core_generation_id": request["core_generation_id"],
        });
        if request["op"] == "release_retained" {
            self.take(request)?;
        } else {
            budget.account_spent_nanos(request["lock_wait_ns"].as_u64().unwrap_or_default());
            match self.admit(root, contract, request, &mut budget) {
                Ok(Some((token, hash))) => {
                    response["retained_token"] = json!(token);
                    response["flat_generation_hash"] = json!(hash);
                }
                Ok(None) => {
                    response["ok"] = json!(false);
                    response["fallback_local"] = json!(true);
                }
                Err(error) => {
                    response["ok"] = json!(false);
                    response["error"] = json!(error.to_string());
                }
            }
            response["lock_wait_ns"] = json!(budget.spent_nanos());
        }
        Ok(response)
    }
}
