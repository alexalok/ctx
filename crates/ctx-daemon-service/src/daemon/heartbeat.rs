use std::{
    path::{Path, PathBuf},
    process,
    sync::{mpsc, Arc, Mutex},
    thread,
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

// A Core commit or source read can be silent for more than 30s. Only the
// scheduler can renew this window. A hung operation still ages out after
// at most this window plus the reader's 30s freshness allowance.
const CORE_PROGRESS_WINDOW: Duration = Duration::from_secs(60);

struct Timing {
    last_attempt: Instant,
    last_progress: Instant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Beat {
    Progress,
    CoreTimer,
}

/// Shared only between the scheduler and its scoped Core timer. IPC activity
/// provides no evidence that the scheduler is advancing.
#[derive(Clone, Default)]
pub(crate) struct IndexingHeartbeat(Option<Arc<Owner>>);

struct Owner {
    root: PathBuf,
    identity: WakeupReceiptOwner,
    lifecycle: Arc<DaemonLifecycleState>,
    timing: Mutex<Timing>,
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
            timing: Mutex::new(Timing {
                last_attempt: Instant::now(),
                last_progress: Instant::now(),
            }),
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
        self.0.as_ref().unwrap().timing.lock().unwrap().last_attempt =
            Instant::now() - MIN_INTERVAL;
    }

    /// The scheduler remains the sole lifecycle writer. Disconnecting the
    /// channel wakes the timer on both return and unwind, and the scope joins
    /// it before any subsequent config reload or terminal status publication.
    pub(crate) fn during_core_refresh<T>(&self, refresh: impl FnOnce() -> T) -> T {
        self.during_core_refresh_with_interval(MIN_INTERVAL, refresh)
    }

    fn during_core_refresh_with_interval<T>(
        &self,
        interval: Duration,
        refresh: impl FnOnce() -> T,
    ) -> T {
        let Some(owner) = &self.0 else {
            return refresh();
        };
        self.progress();
        thread::scope(|scope| {
            let (_stop, timer) = mpsc::channel::<()>();
            // A resource-constrained process can still use ordinary synchronous
            // checkpoints if the optional timer thread cannot be created.
            let _timer = thread::Builder::new()
                .name("ctx-core-heartbeat".into())
                .spawn_scoped(scope, move || {
                    while let Err(mpsc::RecvTimeoutError::Timeout) = timer.recv_timeout(interval) {
                        if owner.lifecycle.is_stopping() {
                            break;
                        }
                        self.beat(Beat::CoreTimer);
                    }
                });
            refresh()
        })
    }

    pub(crate) fn progress(&self) {
        self.beat(Beat::Progress);
    }

    fn beat(&self, beat: Beat) {
        let Some(owner) = &self.0 else { return };
        let mut timing = owner
            .timing
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if beat == Beat::Progress {
            // Even a rate-limited checkpoint proves forward progress.
            timing.last_progress = Instant::now();
        }
        if timing.last_attempt.elapsed() < MIN_INTERVAL
            || timing.last_progress.elapsed() >= CORE_PROGRESS_WINDOW
            || owner.lifecycle.readiness() != "ready"
        {
            return;
        }
        timing.last_attempt = Instant::now();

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
            || timing.last_progress.elapsed() >= CORE_PROGRESS_WINDOW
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
    fn core_timer_ticks_without_callbacks_and_joins_before_return() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let lock = DaemonLock::acquire_for_finite_worker(root)?.unwrap();
        let start = lock.started_at_ms().unwrap();
        let lifecycle = Arc::new(DaemonLifecycleState::starting());
        assert!(lifecycle.mark_ready());
        let heartbeat = IndexingHeartbeat::for_test(root, lifecycle)?;
        let interval = Duration::from_millis(5);
        let result =
            heartbeat.during_core_refresh_with_interval(interval, || -> anyhow::Result<_> {
                // Begin the quiet period *after* the scheduler's entry checkpoint.
                write_daemon_status(root, &running(start))?;
                heartbeat.make_due();
                let deadline = Instant::now() + Duration::from_secs(5);
                loop {
                    let status = read_daemon_status(root).unwrap();
                    if status["heartbeat_at_ms"].as_i64().unwrap() >= start {
                        return Ok(status);
                    }
                    assert!(Instant::now() < deadline, "Core timer never published");
                    thread::sleep(interval);
                }
            })?;
        let mut expected = running(start);
        expected["heartbeat_at_ms"] = result["heartbeat_at_ms"].clone();
        assert_eq!(result, expected);

        // The scheduler can immediately publish a new lifecycle receipt.
        write_daemon_status(root, &running(start))?;
        heartbeat.make_due();
        thread::sleep(interval * 4);
        assert_eq!(read_daemon_status(root).unwrap(), running(start));
        Ok(())
    }

    #[test]
    fn core_timer_cannot_renew_its_own_progress_window() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let lock = DaemonLock::acquire_for_finite_worker(root)?.unwrap();
        let start = lock.started_at_ms().unwrap();
        let lifecycle = Arc::new(DaemonLifecycleState::starting());
        assert!(lifecycle.mark_ready());
        let heartbeat = IndexingHeartbeat::for_test(root, lifecycle.clone())?;
        let timing = &heartbeat.0.as_ref().unwrap().timing;
        let last_progress = Instant::now() - Duration::from_secs(41);
        timing.lock().unwrap().last_progress = last_progress;
        write_daemon_status(root, &running(start))?;
        heartbeat.make_due();
        heartbeat.beat(Beat::CoreTimer);
        assert!(
            read_daemon_status(root).unwrap()["heartbeat_at_ms"]
                .as_i64()
                .unwrap()
                >= start
        );
        assert_eq!(timing.lock().unwrap().last_progress, last_progress);

        timing.lock().unwrap().last_progress = Instant::now() - CORE_PROGRESS_WINDOW;
        write_daemon_status(root, &running(start))?;
        for _ in 0..2 {
            heartbeat.make_due();
            heartbeat.beat(Beat::CoreTimer);
            assert_eq!(read_daemon_status(root).unwrap(), running(start));
        }
        // Only real scheduler progress can resume the timer, even if this
        // particular checkpoint was too close to a previous write.
        timing.lock().unwrap().last_attempt = Instant::now();
        heartbeat.progress();
        assert_eq!(read_daemon_status(root).unwrap(), running(start));
        heartbeat.make_due();
        heartbeat.beat(Beat::CoreTimer);
        assert!(
            read_daemon_status(root).unwrap()["heartbeat_at_ms"]
                .as_i64()
                .unwrap()
                >= start
        );

        lifecycle.mark_stopping();
        write_daemon_status(root, &running(start))?;
        heartbeat.make_due();
        heartbeat.beat(Beat::CoreTimer);
        assert_eq!(read_daemon_status(root).unwrap(), running(start));
        Ok(())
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
