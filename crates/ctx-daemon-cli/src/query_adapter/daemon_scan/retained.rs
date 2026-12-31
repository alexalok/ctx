use super::*;
use ctx_semantic_index::RetainedLockBudget;
use std::{
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
};

pub(in crate::query_adapter) struct RetainedTicket {
    root: PathBuf,
    release: Value,
    consumed: AtomicBool,
}

impl Drop for RetainedTicket {
    fn drop(&mut self) {
        if !self.consumed.load(Ordering::Relaxed) {
            // Includes publication races before admission and failed embeddings.
            let _ = daemon_query_request(
                &self.root,
                self.release.take(),
                StdDuration::from_millis(250),
                4096,
            );
        }
    }
}

pub(in crate::query_adapter) fn pin_retained(
    index: &VerifiedIndex,
    root: &Path,
    contract: &SemanticModelContract,
    active: &str,
    budget: &mut RetainedLockBudget,
) -> Result<(SemanticQueryPin, Option<RetainedTicket>)> {
    pin_retained_with(index, root, contract, active, budget, |request| {
        if cfg!(unix) {
            daemon_query_request(root, request, StdDuration::from_secs(30), 4096)
        } else {
            Ok(None)
        }
    })
}

pub(super) fn pin_retained_with(
    index: &VerifiedIndex,
    root: &Path,
    contract: &SemanticModelContract,
    active: &str,
    budget: &mut RetainedLockBudget,
    send: impl FnOnce(Value) -> Result<Option<Value>>,
) -> Result<(SemanticQueryPin, Option<RetainedTicket>)> {
    let mut request = json!({
        "schema_version": DAEMON_SEMANTIC_QUERY_SCHEMA_VERSION,
        "op": "pin_retained",
        "model_key": contract.model_key(),
        "model_contract_fingerprint": contract.fingerprint(),
        "executor_route_identity": contract.executor_route_identity(),
        "core_generation_id": index.generation_id(),
        "active_generation_id": active,
        "lock_wait_ns": budget.spent_nanos(),
    });
    let response = send(request.clone()).unwrap_or_else(|error| {
        if ctx_daemon_runtime::IpcServiceUnavailable::request_may_have_been_submitted(&error) {
            // A lost reply can hide a full wait in the daemon. Only immediate
            // lock attempts are safe on fallback or publication retry.
            budget.account_spent_nanos(1_000_000_000);
        }
        None
    });
    // Older daemons reject the unknown operation. Preserve the existing
    // eager local pin before sending any text to the embedding service.
    let Some(response) =
        response.filter(|reply| reply["ok"] != false || reply.get("lock_wait_ns").is_some())
    else {
        return Ok((
            SemanticQueryPin::preflight_retained_with_budget(index, root, contract, budget)?,
            None,
        ));
    };
    validate_daemon_response_contract(&response, contract)?;
    budget.account_spent_nanos(
        response["lock_wait_ns"]
            .as_u64()
            .ok_or_else(|| anyhow!("invalid retained wait"))?,
    );
    if response["fallback_local"] == true {
        return Ok((
            SemanticQueryPin::preflight_retained_with_budget(index, root, contract, budget)?,
            None,
        ));
    }
    anyhow::ensure!(
        response["ok"] == true && response["core_generation_id"] == index.generation_id(),
        "daemon rejected retained snapshot"
    );
    let hash = response["flat_generation_hash"]
        .as_str()
        .filter(|hash| hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| anyhow!("missing retained generation digest"))?;
    let token = response["retained_token"]
        .as_str()
        .and_then(|s| uuid::Uuid::parse_str(s).ok())
        .ok_or_else(|| anyhow!("missing retained reader token"))?;
    request["op"] = json!("release_retained");
    request["retained_token"] = json!(token);
    request["flat_generation_hash"] = json!(hash);
    Ok((
        SemanticQueryPin::from_retained_admission(index, root, contract, hash.to_owned(), budget),
        Some(RetainedTicket {
            root: root.to_owned(),
            release: request,
            consumed: AtomicBool::new(false),
        }),
    ))
}

impl RetainedTicket {
    pub(in crate::query_adapter) fn scan(&self, mut request: Value) -> Result<Option<Value>> {
        request["op"] = json!("scan_retained");
        request["retained_token"] = self.release["retained_token"].clone();
        request["flat_generation_hash"] = self.release["flat_generation_hash"].clone();
        let response = send_scan(&self.root, request)?;
        Ok(response.filter(|response| {
            let diagnostics = &response["diagnostics"];
            let matches = response["ok"] == true
                && response["retained_token"] == self.release["retained_token"]
                && diagnostics["core_generation_id"] == self.release["core_generation_id"]
                && diagnostics["flat_generation_hash"] == self.release["flat_generation_hash"];
            if matches {
                self.consumed.store(true, Ordering::Relaxed);
            }
            matches
        }))
    }
}
