use std::{
    path::{Path, PathBuf},
    process,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use ctx_history_core::utc_now;

use crate::{
    daemon_wakeup::WakeupReceiptOwner,
    paths_status::{read_daemon_status, write_daemon_status},
    query_service::{
        daemon_query_service_transport_supported, read_daemon_service_endpoint_identity,
        DaemonIpcService, DaemonLifecycleState,
    },
};

// A single HTTP embedding batch can take 24s. Leave room for the next
// batch within the existing 30s freshness window.
const MIN_INTERVAL: Duration = Duration::from_secs(4);

/// Only synchronous indexing checkpoints on the scheduler publish these
/// updates. A stalled scheduler cannot refresh its own status via IPC.
#[derive(Clone, Default)]
pub(crate) struct IndexingHeartbeat(Option<Arc<Owner>>);

struct Owner {
    root: PathBuf,
    identity: WakeupReceiptOwner,
    lifecycle: Arc<DaemonLifecycleState>,
    last_attempt: Mutex<Instant>,
}

impl IndexingHeartbeat {
    pub(crate) fn new(root: &Path, lifecycle: Arc<DaemonLifecycleState>) -> Self {
        let Some(identity) = WakeupReceiptOwner::read(root) else {
            return Self::default();
        };
        Self(Some(Arc::new(Owner {
            root: root.to_owned(),
            identity,
            lifecycle,
            last_attempt: Mutex::new(Instant::now()),
        })))
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        root: &Path,
        lifecycle: Arc<DaemonLifecycleState>,
    ) -> anyhow::Result<Self> {
        #[cfg(any(unix, windows))]
        {
            use crate::query_service::{write_daemon_service_endpoint, DaemonQueryEndpoint};
            let token = "a".repeat(32);
            #[cfg(unix)]
            let endpoint = DaemonQueryEndpoint::Unix {
                path: root.join("test.sock"),
                token,
            };
            #[cfg(windows)]
            let endpoint = DaemonQueryEndpoint::WindowsNamedPipe {
                pipe_name: ctx_daemon_runtime::daemon_query_pipe_name(),
                token,
            };
            for service in [
                DaemonIpcService::SourceRefresh,
                DaemonIpcService::SemanticQuery,
            ] {
                write_daemon_service_endpoint(root, service, &endpoint)?;
            }
        }
        Ok(Self::new(root, lifecycle))
    }

    #[cfg(test)]
    pub(crate) fn make_due(&self) {
        *self.0.as_ref().unwrap().last_attempt.lock().unwrap() = Instant::now() - MIN_INTERVAL;
    }

    pub(crate) fn progress(&self) {
        let Some(owner) = &self.0 else { return };
        let mut last = owner
            .last_attempt
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if last.elapsed() < MIN_INTERVAL || owner.lifecycle.readiness() != "ready" {
            return;
        }
        *last = Instant::now();

        // Keep the scheduler's exact config and runtime receipt. Never recreate
        // a missing receipt or revive a different or terminal owner.
        let Some(mut status) = read_daemon_status(&owner.root) else {
            return;
        };
        if status["schema_version"] != 1
            || status["status"] != "running"
            || status["pid"] != process::id()
            || status["started_at_ms"] != owner.identity.started_at_ms
            || !status["finished_at_ms"].is_null()
        {
            return;
        }
        // Listener exit withdraws the endpoint immediately, but the scheduler
        // cannot observe its failed join handle until this cycle returns.
        let owns_endpoint = |service| {
            matches!(read_daemon_service_endpoint_identity(&owner.root, service),
                Ok(Some(endpoint)) if endpoint.owner_pid == process::id())
        };
        if daemon_query_service_transport_supported()
            && (!owns_endpoint(DaemonIpcService::SourceRefresh)
                || (status["semantic_runtime_active"] == true
                    && !owns_endpoint(DaemonIpcService::SemanticQuery)))
        {
            return;
        }
        if WakeupReceiptOwner::read(&owner.root).as_ref() != Some(&owner.identity)
            || owner.lifecycle.is_stopping()
        {
            return;
        }
        status["heartbeat_at_ms"] = utc_now().timestamp_millis().into();
        // Extra progress writes are best effort. The mandatory lifecycle
        // write after the cycle still surfaces errors outside the index job.
        let _ = write_daemon_status(&owner.root, &status);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths_status::DaemonLock;
    use serde_json::{json, Value};

    fn running(start: i64) -> Value {
        json!({
            "schema_version": 1,
            "pid": process::id(),
            "status": "running",
            "started_at_ms": start,
            "heartbeat_at_ms": 1,
            "semantic_runtime_active": true,
            "config_reload": {
                "status": "applied",
                "applied": { "semantic_builtin_throttling_effective": null },
                "snapshot_error": "preserve diagnostics"
            }
        })
    }

    #[test]
    fn progress_only_advances_heartbeat_while_ready_and_due() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let lock = DaemonLock::acquire_for_finite_worker(root)?.unwrap();
        let start = lock.started_at_ms().unwrap();
        let lifecycle = Arc::new(DaemonLifecycleState::starting());
        let heartbeat = IndexingHeartbeat::for_test(root, lifecycle.clone())?;
        let initial = running(start);
        write_daemon_status(root, &initial)?;
        heartbeat.make_due();
        heartbeat.progress();
        assert_eq!(read_daemon_status(root).unwrap(), initial);

        assert!(lifecycle.mark_ready());
        heartbeat.progress();
        let mut updated = read_daemon_status(root).unwrap();
        assert!(updated["heartbeat_at_ms"].as_i64().unwrap() >= start);
        updated["heartbeat_at_ms"] = json!(1);
        assert_eq!(updated, initial);

        write_daemon_status(root, &initial)?;
        heartbeat.clone().progress();
        assert_eq!(read_daemon_status(root).unwrap(), initial);
        heartbeat.make_due();
        lifecycle.mark_stopping();
        heartbeat.progress();
        assert_eq!(read_daemon_status(root).unwrap(), initial);
        Ok(())
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn progress_stops_when_an_active_listener_withdraws_its_endpoint() -> anyhow::Result<()> {
        use crate::query_service::daemon_service_endpoint_path;

        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let lock = DaemonLock::acquire_for_finite_worker(root)?.unwrap();
        let initial = running(lock.started_at_ms().unwrap());
        write_daemon_status(root, &initial)?;
        let lifecycle = Arc::new(DaemonLifecycleState::starting());
        assert!(lifecycle.mark_ready());
        for service in [
            DaemonIpcService::SourceRefresh,
            DaemonIpcService::SemanticQuery,
        ] {
            let heartbeat = IndexingHeartbeat::for_test(root, lifecycle.clone())?;
            std::fs::remove_file(daemon_service_endpoint_path(root, service))?;
            heartbeat.make_due();
            heartbeat.progress();
            assert_eq!(read_daemon_status(root).unwrap(), initial);
        }
        Ok(())
    }

    #[test]
    fn progress_cannot_revive_terminal_missing_or_foreign_status() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let lock = DaemonLock::acquire_for_finite_worker(root)?.unwrap();
        let start = lock.started_at_ms().unwrap();
        let lifecycle = Arc::new(DaemonLifecycleState::starting());
        assert!(lifecycle.mark_ready());
        let heartbeat = IndexingHeartbeat::for_test(root, lifecycle)?;
        heartbeat.make_due();
        heartbeat.progress();
        assert!(read_daemon_status(root).is_none());
        for (field, value) in [
            ("status", json!("failed")),
            ("status", json!("stopped")),
            ("finished_at_ms", json!(start)),
            ("started_at_ms", json!(start - 1)),
            ("pid", json!(0)),
        ] {
            let mut receipt = running(start);
            receipt[field] = value;
            write_daemon_status(root, &receipt)?;
            heartbeat.make_due();
            heartbeat.progress();
            assert_eq!(read_daemon_status(root).unwrap(), receipt);
        }

        write_daemon_status(root, &running(start))?;
        drop(lock);
        heartbeat.make_due();
        heartbeat.progress();
        assert_eq!(read_daemon_status(root).unwrap(), running(start));
        Ok(())
    }
}
