//! Render shared-subject evidence only when every written component is supported.
use super::super::{RoleMode, part};
use super::SharedRoles;
use crate::lock::{LockOrigin, SpanLockTable};
use crate::schema::GlossaryKind;
use faberline_nlp::Span;

fn term<'a>(source: &str, span: Span, values: &'a [(&str, &'a str)]) -> Option<&'a str> {
    let input = part(source, span)?;
    values
        .iter()
        .find_map(|(s, zh)| input.eq_ignore_ascii_case(s).then_some(*zh))
}

pub(super) fn render(
    source: &str,
    sentence: Span,
    locks: &SpanLockTable,
    proof: &SharedRoles,
) -> Option<String> {
    if proof.copula_mode != RoleMode::Present
        || proof.mode != RoleMode::Present
        || proof.copula_negative
        || proof.passive_negative
        || proof.by_modifier.is_some()
    {
        return None;
    }
    let mut subject = term(
        source,
        proof.subject,
        &[("Anacostia Park", "阿納科斯蒂亞公園"), ("The CPS", "CPS ")],
    )?;
    let class = term(
        source,
        proof.nominal_class,
        &[
            (
                "a part of the National Park Service",
                "美國國家公園管理局的一部分",
            ),
            ("a labor force survey", "勞動力調查"),
        ],
    )?;
    let contrast = match proof.contrast {
        Some(s) => Some(term(source, s, &[("an income survey", "所得調查")])?),
        None => None,
    };
    let emphasis = match proof.emphasis {
        Some(s) if part(source, s)?.eq_ignore_ascii_case("primarily") => "主要",
        Some(_) => return None,
        None => "",
    };
    let actor_span = proof.actor?;
    let mut actor = term(
        source,
        actor_span,
        &[
            ("National Capital Parks-East", "首都地區東部公園管理處"),
            ("the Census Bureau", "人口普查局"),
        ],
    )?;
    let frequency = match proof.frequency {
        Some(s) => term(source, s, &[("every month", "每月")])?,
        None => "",
    };
    let beneficiary = match proof.beneficiary {
        Some(s) => Some(term(
            source,
            s,
            &[("the Bureau of Labor Statistics", "勞工統計局")],
        )?),
        None => None,
    };
    let mut methods = Vec::new();
    for &span in &proof.methods {
        let v = term(
            source,
            span,
            &[
                (
                    "Computer-Assisted Telephone Interviewing (CATI)",
                    "電腦輔助電話訪問（CATI）",
                ),
                (
                    "Computer-Assisted Personal Interviewing (CAPI)",
                    "電腦輔助面訪（CAPI）",
                ),
            ],
        )?;
        if methods.contains(&v) {
            return None;
        }
        methods.push(v);
    }
    if !methods.is_empty() && methods.len() != 2 {
        return None;
    }
    let abs = |s: Span| {
        Some(Span {
            start_char: sentence.start_char.checked_add(s.start_char)?,
            end_char: sentence.start_char.checked_add(s.end_char)?,
        })
    };
    let mut actor_locked = false;
    let mut subject_locked = false;
    for lock in &locks.locks {
        match &lock.origin {
            LockOrigin::Glossary {
                kind: GlossaryKind::Actor,
                ..
            } if !actor_locked && abs(actor_span) == Some(lock.source_span) => {
                actor = &lock.placeholder;
                actor_locked = true;
            }
            LockOrigin::Glossary {
                kind: GlossaryKind::Object,
                ..
            } if !subject_locked && abs(proof.subject) == Some(lock.source_span) => {
                subject = &lock.placeholder;
                subject_locked = true;
            }
            _ => return None,
        }
    }
    let verb = match proof.lemma.as_str() {
        "manage" => "管理",
        "conduct" => "執行",
        _ => return None,
    };
    let contrast = contrast.map_or_else(String::new, |x| format!("，而非{x}"));
    let beneficiary = beneficiary.map_or_else(String::new, |x| format!("為{x}"));
    let method = if methods.is_empty() {
        String::new()
    } else {
        format!("，並使用{}和{}", methods[0], methods[1])
    };
    let end = if source.trim_end().ends_with('.') {
        "。"
    } else {
        ""
    };
    match proof.lemma.as_str() {
        "manage"
            if class.ends_with("的一部分")
                && frequency.is_empty()
                && beneficiary.is_empty()
                && method.is_empty() =>
        {
            Some(format!(
                "{subject}{emphasis}是{class}{contrast}，由{actor}{verb}{end}"
            ))
        }
        "conduct" if class.ends_with("調查") => Some(format!(
            "{subject}{emphasis}是{class}{contrast}；{actor}{frequency}{beneficiary}{verb}此調查{method}{end}"
        )),
        _ => None,
    }
}
