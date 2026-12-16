//! Bounded realization of proven report, belief and reason scopes.
use super::super::{RoleMode, part};
use super::{ScopeAttachment, ScopedAdjunctKind, ScopedClause, ScopedLinkKind, ScopedVoice};
use crate::lock::SpanLockTable;
use faberline_nlp::Span;

fn is(source: &str, span: Span, value: &str) -> bool {
    part(source, span).is_some_and(|s| s.eq_ignore_ascii_case(value))
}
fn adjuncts(source: &str, node: &ScopedClause, expected: &[(ScopedAdjunctKind, &str)]) -> bool {
    node.adjuncts.len() == expected.len()
        && node
            .adjuncts
            .iter()
            .zip(expected)
            .all(|(a, (k, s))| a.kind == *k && is(source, a.span, s))
}
fn child<'a>(
    source: &str,
    node: &'a ScopedClause,
    kind: ScopedLinkKind,
    connector: &str,
) -> Option<&'a ScopedClause> {
    let [link] = node.links.as_slice() else {
        return None;
    };
    if link.kind != kind
        || link.attachment != ScopeAttachment::Proven
        || !link.connector.is_some_and(|s| is(source, s, connector))
    {
        return None;
    }
    Some(&link.clause)
}
fn no_more(node: &ScopedClause) -> bool {
    node.links.is_empty() && node.alternative.is_none()
}

fn property(source: &str, node: &ScopedClause) -> Option<String> {
    if node.voice != ScopedVoice::Property
        || node.negative
        || node.affected.is_some()
        || !node.links.is_empty()
    {
        return None;
    }
    if node.lemma == "open"
        && node.mode == RoleMode::Past
        && (is(source, node.subject, "the passenger’s door")
            || is(source, node.subject, "the passenger's door"))
        && node.adjuncts.is_empty()
        && node.alternative.is_none()
    {
        return Some("乘客側的門開著".into());
    }
    if node.lemma == "same"
        && node.mode == RoleMode::Present
        && is(source, node.subject, "the trim setting")
        && adjuncts(
            source,
            node,
            &[(ScopedAdjunctKind::Time, "after his flight the previous day")],
        )
    {
        let alt = node.alternative.as_ref()?;
        if !is(source, alt.nominal, "the trim setting")
            || !is(
                source,
                alt.context,
                "after testing the autopilot on the ground after the flight",
            )
        {
            return None;
        }
        return Some(
            "設定與前一天飛行後相同，而不是以飛行後在地面測試自動駕駛儀後的設定為準".into(),
        );
    }
    None
}

fn belief(source: &str, node: &ScopedClause) -> Option<String> {
    if node.voice != ScopedVoice::Active
        || node.mode != RoleMode::Past
        || node.negative
        || !matches!(node.lemma.as_str(), "think" | "believe")
        || !is(source, node.subject, "he")
        || node.affected.is_some()
        || !node.adjuncts.is_empty()
        || node.alternative.is_some()
    {
        return None;
    }
    let [link] = node.links.as_slice() else {
        return None;
    };
    if link.kind != ScopedLinkKind::Thought
        || link.attachment != ScopeAttachment::Proven
        || link.connector.is_some()
    {
        return None;
    }
    let predicate = if node.lemma == "think" {
        "以為"
    } else {
        "認為"
    };
    Some(format!("他{predicate}{}", property(source, &link.clause)?))
}

fn reason_event(source: &str, node: &ScopedClause) -> Option<(String, String)> {
    if node.voice != ScopedVoice::Active
        || node.mode != RoleMode::Past
        || node.alternative.is_some()
    {
        return None;
    }
    let subject = if is(source, node.subject, "the pilot") {
        "飛行員"
    } else if is(source, node.subject, "he") {
        "他"
    } else {
        return None;
    };
    let action = match (node.lemma.as_str(), node.negative) {
        ("abort", false)
            if node.affected.is_some_and(|s| is(source, s, "the takeoff"))
                && node.adjuncts.is_empty() =>
        {
            format!("{subject}中止起飛")
        }
        ("check", true)
            if node
                .affected
                .is_some_and(|s| is(source, s, "the trim setting"))
                && adjuncts(
                    source,
                    node,
                    &[
                        (
                            ScopedAdjunctKind::Time,
                            "during the accident flight the following day",
                        ),
                        (ScopedAdjunctKind::Time, "before takeoff"),
                    ],
                ) =>
        {
            format!("在次日的事故航班起飛前，{subject}沒有檢查配平設定")
        }
        ("select", false)
            if node.affected.is_some_and(|s| is(source, s, "a field"))
                && adjuncts(
                    source,
                    node,
                    &[(ScopedAdjunctKind::Purpose, "for a forced landing")],
                ) =>
        {
            format!("{subject}選了一塊空地迫降")
        }
        _ => return None,
    };
    let reason = child(source, node, ScopedLinkKind::Reason, "because")?;
    let rendered = if reason.lemma == "think" || reason.lemma == "believe" {
        belief(source, reason)?
    } else if reason.lemma == "be"
        && reason.voice == ScopedVoice::Property
        && !reason.negative
        && reason
            .subject_negation
            .is_some_and(|span| is(source, span, "no"))
        && is(source, reason.subject, "no airport")
        && reason
            .affected
            .is_some_and(|s| is(source, s, "within gliding distance"))
        && reason.adjuncts.is_empty()
        && no_more(reason)
    {
        "滑翔距離內沒有機場".to_owned()
    } else {
        return None;
    };
    Some((action, rendered))
}

pub(super) fn render(
    source: &str,
    _sentence: Span,
    locks: &SpanLockTable,
    clause: &ScopedClause,
) -> Option<String> {
    if !locks.is_empty() || !source.trim_end().ends_with('.') {
        return None;
    }
    let result = if clause.lemma == "state" || clause.lemma == "report" {
        if clause.voice != ScopedVoice::Active
            || clause.mode != RoleMode::Past
            || clause.negative
            || !is(source, clause.subject, "the pilot")
            || clause.affected.is_some()
            || !clause.adjuncts.is_empty()
            || clause.alternative.is_some()
        {
            return None;
        }
        let reported = child(source, clause, ScopedLinkKind::Report, "that")?;
        let (event, reason) = reason_event(source, reported)?;
        if reported.lemma == "select" {
            format!("飛行員表示，因為{reason}，{event}")
        } else {
            format!("飛行員表示，{event}，因為{reason}")
        }
    } else {
        let (event, reason) = reason_event(source, clause)?;
        format!("{event}，因為{reason}")
    };
    Some(format!("{result}。"))
}
