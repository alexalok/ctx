use super::super::search::{
    render_semantic_fallback_warning, semantic_error_into_anyhow, HistorySemanticError,
    SemanticFallbackDiagnostics, SemanticReason,
};

#[test]
fn semantic_fallback_warning_is_structured_and_actionable_without_backend_codes() {
    let fallback = SemanticFallbackDiagnostics {
        code: Some("semantic_disabled"),
        reason: Some(ctx_history_read_application::SemanticReason::PolicyDisabled),
        detail: "backend_error at /private/model/cache".to_owned(),
        retryable: false,
    };
    for width in [40, 80, 120] {
        let context = crate::ui::RenderContext::for_test(
            crate::ui::TestContext::tty(crate::ui::StreamKind::Stderr, width)
                .color(crate::ui::ColorMode::Always),
        );
        let rendered = render_semantic_fallback_warning(&context, &fallback, None);
        let plain = rendered.render_plain();
        let styled = rendered.render(&context);
        assert!(plain.contains("Semantic search is unavailable"));
        assert!(plain.contains("Keyword search was used"));
        assert!(plain.contains("ctx semantic enable"));
        assert!(!plain.contains("semantic_disabled"));
        assert!(!plain.contains("backend_error"));
        assert!(!plain.contains("/private/model/cache"));
        assert!(styled.contains("\u{1b}["));
        assert!(plain.lines().all(|line| line.chars().count() <= width));
    }
}

#[test]
fn semantic_only_mapping_preserves_code_reason_and_retryability() {
    let error = semantic_error_into_anyhow(HistorySemanticError::not_ready(
        SemanticReason::ExecutorUnavailable,
        "passive cached backend is unavailable",
        true,
    ));
    let typed = error
        .downcast_ref::<crate::semantic::SemanticNotReady>()
        .expect("semantic-only mapping must retain the typed CLI error");
    assert_eq!(typed.code(), "semantic_executor_unavailable");
    assert_eq!(typed.detail(), "passive cached backend is unavailable");
    assert!(typed.retryable());
}

#[test]
fn retained_cli_preserves_typed_and_untyped_fallback_errors() {
    for error in [
        HistorySemanticError::not_ready(
            SemanticReason::ProjectionEventMismatch,
            "invalid passage",
            false,
        ),
        HistorySemanticError::not_ready(
            SemanticReason::Adapter("executor_busy"),
            "retry later",
            true,
        ),
        HistorySemanticError::failed("model invocation failed"),
    ] {
        let fallback = SemanticFallbackDiagnostics {
            code: error.reason().and_then(SemanticReason::adapter_code),
            reason: error.reason(),
            detail: error.detail().to_owned(),
            retryable: error.retryable(),
        };
        assert_eq!(
            super::super::search::semantic_fallback_error(&fallback),
            error
        );
    }
}

#[test]
fn retained_rejection_diagnoses_only_generation_lag_and_preserves_error_code() {
    use super::super::search::SourceSearchFailure;
    use ctx_daemon_cli::RetainedSearchRejection;
    let context = crate::ui::RenderContext::for_test(crate::ui::TestContext::tty(
        crate::ui::StreamKind::Stderr,
        100,
    ));
    for (rejection, expected_text) in [
        (
            RetainedSearchRejection::StaleHeartbeat {
                heartbeat_age_ms: 40_659,
            },
            "40659",
        ),
        (
            RetainedSearchRejection::LagExceeded {
                lag_ms: 3_600_001,
                max_lag_ms: 3_600_000,
            },
            "3600001",
        ),
    ] {
        for (reason, expected) in [
            (SemanticReason::GenerationNotAcknowledged, true),
            (SemanticReason::ExecutorUnavailable, false),
        ] {
            let fallback = SemanticFallbackDiagnostics {
                code: reason.adapter_code(),
                reason: Some(reason),
                detail: "incomplete".to_owned(),
                retryable: true,
            };
            let rendered = render_semantic_fallback_warning(&context, &fallback, Some(rejection))
                .render_plain();
            assert_eq!(rendered.contains(expected_text), expected);
            let error = SourceSearchFailure::Semantic(HistorySemanticError::not_ready(
                reason,
                "incomplete",
                true,
            ))
            .with_retained_rejection(Some(rejection))
            .into_anyhow();
            let typed = error
                .downcast_ref::<crate::semantic::SemanticNotReady>()
                .unwrap();
            assert_eq!(typed.code(), reason.adapter_code().unwrap());
            assert_eq!(typed.detail().contains(expected_text), expected);
            assert!(typed.retryable());
        }
    }
}
